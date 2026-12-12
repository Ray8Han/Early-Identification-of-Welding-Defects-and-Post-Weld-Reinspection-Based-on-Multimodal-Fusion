"""F integration contracts using synthetic welds and a test audio encoder."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from welding import run, v1, v2, vision

torch.set_num_threads(1)


class FakeAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, 128)

    def forward(self, stream):
        x, times, valid = stream
        x = x.masked_fill(~valid[..., None, None, None], 0)
        return self.projection(x.mean((2,3,4)).unsqueeze(-1)), times, valid


def sample(index, *, photos=2, missing=None):
    rng = np.random.default_rng(index)
    row = {"weld_id": f"s/w{index}", "label": index%2, "stage_valid": {}}
    for stage, n in (("early",2),("full",4)):
        row[stage] = {}
        for name, shape in (("sensor",(2,4)),("audio",(1,64,4)),("video",(512,))):
            count = 0 if name==missing else n
            row[stage][name] = (rng.normal(size=(count,*shape)).astype("float32"),
                                np.arange(1,count+1,dtype=np.float32)*.4)
        row["stage_valid"][stage] = missing is None
    row["photos"] = rng.normal(size=(photos,512)).astype("float32")
    row["stage_valid"]["post_weld"] = missing is None and photos>0
    return row


@pytest.fixture
def model():
    return v2.WeldModel(audio_encoder=FakeAudio(),dropout=0.)


@pytest.fixture
def cfg():
    return {"split_seed":42,"t_early_s":1.,
            "training":{"epochs":2,"device":"cpu"},"v1":{"n_estimators":4}}


def test_v1_train_only_roundtrip_and_missing(monkeypatch,cfg,tmp_path):
    def feature(row,modality,*args):
        return None if row.get("missing")==modality else np.array([row["y_binary"]],np.float32)
    monkeypatch.setattr(v1,"_feature",feature)
    records=[dict(weld_id=str(i),y_binary=i%2,project_split="train") for i in range(8)]
    models=v1.fit_branches(records,cfg,None)
    assert len(models)==7
    import joblib
    joblib.dump(models,tmp_path/"branches.joblib")
    models=joblib.load(tmp_path/"branches.joblib")
    scores=v1.fuse_scores(v1.score_branches(models,records,cfg,None))
    assert scores.available.all() and len(scores)==24
    assert scores.loc[scores.weld_id.eq("1"),"score"].min()>scores.loc[scores.weld_id.eq("0"),"score"].max()
    with pytest.raises(ValueError,match="train"):
        v1.fit_branches([{**records[0],"project_split":"val"}],cfg,None)
    with pytest.raises(ValueError):
        v1.fit_branches(records[::2],cfg,None)
    rows=v1.score_branches(models,[{**records[0],"missing":"photo"}],cfg,None)
    assert not v1.fuse_scores(rows).set_index("observation").loc["post_weld","available"]


def test_v1_hand_calculation_and_pairing():
    rows=[]
    for weld,values in (("s/a",[.2,.4,.6]),("s/b",[.6,.8,1.])):
        for stage in ("early","full"):
            for name,score in zip(v1.PROCESS_MODALITIES,values):
                rows.append(dict(weld_id=weld,model_version="v1",observation=stage,
                                 modality=name,score=score,available=True,
                                 cutoff_s=1. if stage=="early" else None))
        rows.append(dict(weld_id=weld,model_version="v1",observation="post_weld",
                         modality="photo",score=.8,available=True,cutoff_s=None))
    table=pd.DataFrame(rows)
    result=v1.fuse_scores(table).set_index(["weld_id","observation"])
    assert result.loc[("s/a","full"),"score"]==pytest.approx(.4)
    assert result.loc[("s/a","post_weld"),"score"]==pytest.approx(.6)
    assert result.loc[("s/b","full"),"score"]==pytest.approx(.8)
    missing=table.loc[~(table.weld_id.eq("s/a") & table.modality.eq("audio"))]
    assert not v1.fuse_scores(missing).query("weld_id=='s/a'").available.any()
    with pytest.raises(ValueError):
        v1.fuse_scores(pd.concat([table,table.iloc[[0]]]))
    table.loc[0,"cutoff_s"]=2.
    with pytest.raises(ValueError):
        v1.fuse_scores(table)


def test_all_branch_gradients_and_missing(model):
    batch=v2.collate_welds([sample(0),sample(1,photos=0),sample(2,missing="sensor")])
    outputs=model(batch)
    assert outputs["early"][1].tolist()==[True,True,False]
    assert outputs["post_weld"][1].tolist()==[True,False,False]
    loss=v2.joint_loss(outputs,batch["labels"])
    assert torch.isfinite(loss)
    loss.backward()
    for part in (*model.encoders.values(),model.fusion,model.review_head):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                   for p in part.parameters())


def test_future_and_photo_isolation(model):
    a=[sample(0),sample(1)]
    b=copy.deepcopy(a)
    for row in b:
        for name,(x,t) in row["full"].items():
            row["full"][name]=x*1000,t
        row["photos"]*=1000
    model.eval()
    with torch.inference_mode():
        x=model(v2.collate_welds(a))["early"][0]
        y=model(v2.collate_welds(b))["early"][0]
    torch.testing.assert_close(x,y)


def test_padding_nan_and_invalid_batch(model):
    batch=v2.collate_welds([sample(0),sample(1,photos=0,missing="video")])
    for stage in ("early","full"):
        for x,t,mask in batch[stage].values():
            x[~mask]=float("nan");t[~mask]=float("nan")
    outputs=model(batch)
    assert all(torch.isfinite(logits).all() for logits,_ in outputs.values())
    empty=v2.collate_welds([sample(0,photos=0,missing="sensor")])
    outputs=model(empty)
    assert not any(valid.any() for _,valid in outputs.values())
    with pytest.raises(ValueError):
        v2.joint_loss(outputs,empty["labels"])


def test_loss_per_weld_ignores_invalid_nan():
    y=torch.tensor([0.,1.])
    out={
        "early":(torch.tensor([0.,0.],requires_grad=True),torch.tensor([True,True])),
        "full":(torch.tensor([2.,float("nan")],requires_grad=True),torch.tensor([True,False])),
        "post_weld":(torch.zeros(2,requires_grad=True),torch.tensor([False,False])),
    }
    actual=v2.joint_loss(out,y)
    expected=((torch.nn.functional.softplus(torch.tensor(0.))+
               torch.nn.functional.softplus(torch.tensor(2.)))/2+np.log(2))/2
    torch.testing.assert_close(actual,expected)
    actual.backward()
    assert out["full"][0].grad[1]==0


def test_checkpoint_reload_and_publish(model,cfg,tmp_path):
    train=[v2.collate_welds([sample(0),sample(1)])]
    val=[v2.collate_welds([sample(2),sample(3,photos=0)])]
    path=run.train_v2(model,train,val,cfg,tmp_path/"v2")
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["cfg"]==cfg and state["epoch"] in (1,2)
    model.load_state_dict(state["model_state_dict"])
    scores=run.predict_v2(model,val,cfg)
    new=v2.WeldModel(audio_encoder=FakeAudio(),dropout=0.)
    new.load_state_dict(state["model_state_dict"])
    pd.testing.assert_frame_equal(scores,run.predict_v2(new,val,cfg))
    assert len(scores)==6 and scores.available.sum()==5
    assert scores.loc[~scores.available,"score"].isna().all()
    run._publish(scores,tmp_path/"scores.parquet")
    run._publish(scores.assign(model_version="v1"),tmp_path/"scores.parquet")
    run._publish(scores,tmp_path/"scores.parquet")
    assert len(pd.read_parquet(tmp_path/"scores.parquet"))==12


def test_empty_train_and_one_class_val(model,cfg,tmp_path):
    empty=[v2.collate_welds([sample(0,missing="audio")])]
    valid=[v2.collate_welds([sample(0),sample(1)])]
    with pytest.raises(ValueError,match="train"):
        run.train_v2(model,empty,valid,cfg,tmp_path/"empty")
    with pytest.raises(ValueError,match="val"):
        run.train_v2(model,valid,[v2.collate_welds([sample(2)])],cfg,tmp_path/"single")


def test_upstream_pending_is_explicit(monkeypatch):
    def pending(*args):
        raise NotImplementedError
    monkeypatch.setattr(v1.audio,"read_audio",pending)
    with pytest.raises(NotImplementedError,match="audio"):
        v1._feature({"weld_id":"a"},"audio",1.,None)


def test_make_sample_cutoffs(monkeypatch,cfg):
    calls=[]
    def reader(row,end):
        calls.append(end)
        return np.arange(5)*.2,np.zeros((5,2),np.float32)
    monkeypatch.setattr(v2.sensor,"read_sensor",reader)
    monkeypatch.setattr(v2.sensor,"sensor_segments",lambda *a:(np.zeros((2,2,4),np.float32),np.array([.4,1.2],np.float32)))
    monkeypatch.setattr(v2.audio,"read_audio",lambda *a:(np.zeros(16000,np.float32),16000))
    monkeypatch.setattr(v2.audio,"audio_segments",lambda *a:(np.zeros((2,1,64,4),np.float32),np.array([.4,1.2],np.float32)))
    monkeypatch.setattr(v2.vision,"read_video_features",lambda *a:(np.zeros((2,512),np.float32),np.array([.4,1.2],np.float32)))
    monkeypatch.setattr(v2.review,"read_photo_features",lambda *a:np.empty((0,512),np.float32))
    row=v2.make_sample({"weld_id":"w","y_binary":1},cfg,None)
    assert calls==[1.,None]
    assert all(len(x)==1 for x,t in row["early"].values())
    assert all(len(x)==2 for x,t in row["full"].values())
    assert not row["stage_valid"]["post_weld"]


def test_cli_train_and_test_two_versions(monkeypatch,tmp_path):
    cfg={
        "data_root":str(tmp_path/"raw"),"artifact_root":str(tmp_path/"artifacts"),
        "run_id":"r1","split_id":"s1","cache_version":"c1","split_seed":42,"t_early_s":1.,
        "sensor":{},"audio":{},
        "vision":{"fps":4.,"weights":vision.WEIGHTS,"preprocess_version":vision.PREPROCESS},
        "v1":{"n_estimators":4},"training":{"epochs":1,"device":"cpu"},
    }
    rows=[]
    for i,split in enumerate(["train","val","test"]):
        for label in (0,1):
            rows.append(dict(weld_id=f"s{i}/w{label}",session_id=f"s{i}-{label}",
                             category="Good" if label==0 else "Porosity",y_binary=label,
                             project_split=split,split_seed=42,sensor_path=None,audio_path=None,
                             video_path=None,image_paths=[],quality_issues=[]))
    root=tmp_path/"artifacts"
    split_dir=root/"splits"/"s1";split_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(split_dir/"manifest.parquet",index=False)
    vision.initialize_cache(root/"cache"/"vision"/"c1",data_snapshot="s1",alignment_version="checked")
    config=tmp_path/"experiment.json";config.write_text(json.dumps(cfg),encoding="utf-8")
    monkeypatch.setattr(v1,"_feature",lambda row,*a:np.array([row["y_binary"]],np.float32))
    original=v2.WeldModel
    monkeypatch.setattr(v2,"WeldModel",lambda:original(audio_encoder=FakeAudio(),dropout=0.))
    def loader(records,cfg,cache,**kw):
        items=[]
        for i,row in enumerate(records):
            item=sample(i);item["weld_id"]=row["weld_id"];item["label"]=row["y_binary"]
            items.append(item)
        return [v2.collate_welds(items)]
    monkeypatch.setattr(run,"_loader",loader)
    import sys
    for command,extra in [
        ("train-v1",[]),("train-v2",[]),
        ("predict",["--version","v1","--split","test"]),
        ("predict",["--version","v2","--split","test"]),
    ]:
        monkeypatch.setattr(sys,"argv",["welding.run",command,"--config",str(config),*extra])
        run.main()
    for split in ("val","test"):
        result=pd.read_parquet(root/"runs"/"r1"/split/"predictions.parquet")
        assert set(result.model_version)=={"v1","v2"} and len(result)==12
        assert result.available.all()
        assert not result.duplicated(["model_version","weld_id","observation"]).any()
    cfg["t_early_s"]=2.
    config.write_text(json.dumps(cfg),encoding="utf-8")
    with pytest.raises(ValueError,match="run_id"):
        run._load_experiment(config)
