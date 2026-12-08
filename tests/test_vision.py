import av
import numpy as np
import pytest
import torch
from fractions import Fraction
from PIL import Image
from torch import nn
from welding.vision import (
    WEIGHTS, PREPROCESS, VideoEncoder, cache_path, encode_images,
    initialize_cache, mean_features, prepare_video_cache, prepare_photo_cache,
    read_video_features,
)

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor=nn.Parameter(torch.zeros(1))
        self.visual_preprocess=lambda im:torch.tensor(np.asarray(im).copy()).permute(2,0,1).float()
        self.visual_weights=WEIGHTS
        self.visual_preprocess_version=PREPROCESS
    def forward(self,x):
        return x.mean((1,2,3))[:,None].expand(-1,512)+self.anchor

def write_video(path,future=100):
    with av.open(str(path),"w") as c:
        s=c.add_stream("ffv1",rate=4);s.width=s.height=32;s.pix_fmt="bgr0"
        for i in range(8):
            f=av.VideoFrame.from_ndarray(np.full((32,32,3),20 if i<3 else future,np.uint8),format="rgb24")
            f.pts,f.time_base=i,Fraction(1,4)
            for packet in s.encode(f):c.mux(packet)
        for packet in s.encode():c.mux(packet)

@pytest.fixture
def prepared(tmp_path):
    source=tmp_path/"video.avi";write_video(source)
    cache=tmp_path/"v1"
    initialize_cache(cache,data_snapshot="test",alignment_version="manual")
    record=dict(weld_id="session/weld",video_path=source,video_start_s=0.,video_end_s=1.75)
    model=TinyBackbone();prepare_video_cache(record,cache,model)
    return record,cache,model

def test_single_rgb_and_mean():
    model=TinyBackbone()
    v=encode_images([Image.new("RGB",(32,32),(10,20,30))],model)
    assert v.shape==(1,512) and v.dtype==np.float32 and np.all(v==20)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    np.testing.assert_array_equal(mean_features(v),v[0])
    assert encode_images([],model).shape==(0,512)
    with pytest.raises(ValueError):mean_features(np.empty((0,512)))

def test_roundtrip_and_cutoff(prepared):
    r,c,_=prepared
    v,t=read_video_features(r,.5,c)
    assert v.shape==(3,512)
    np.testing.assert_array_equal(t,[0,.25,.5])
    np.testing.assert_array_equal(v,read_video_features(r,.5,c)[0])
    assert read_video_features(r,2.,c)[0].shape==(0,512)
    assert read_video_features(dict(r,video_start_s=None),.5,c)[0].shape==(0,512)
    assert read_video_features(dict(r,weld_id="absent"),.5,c)[0].shape==(0,512)
    assert read_video_features(r,None,c)[0].shape==(8,512)

def test_empty_prefix(prepared):
    r,c,m=prepared;r=dict(r,video_start_s=.125)
    prepare_video_cache(r,c,m)
    v,t=read_video_features(r,.01,c)
    assert v.shape==(0,512) and t.shape==(0,)

def test_actual_future_pixels_cannot_change_prefix(prepared):
    r,c,m=prepared
    before,t=read_video_features(r,.5,c)
    write_video(r["video_path"],future=240);prepare_video_cache(r,c,m)
    after,t2=read_video_features(r,.5,c)
    np.testing.assert_array_equal(before,after);np.testing.assert_array_equal(t,t2)
    assert read_video_features(r,None,c)[0][-1,0]==240

def test_padding_gradient_and_empty_batch():
    m=VideoEncoder();v=torch.randn(2,3,512)
    mask=torch.tensor([[True,False,False],[True,True,False]])
    v[~mask]=float("nan");t=torch.zeros(2,3)
    tokens,ot,om=m((v,t,mask))
    assert tokens.shape==(2,3,128) and torch.isfinite(tokens).all()
    assert torch.count_nonzero(tokens[~mask])==0 and ot is t and om is mask
    tokens.sum().backward();assert m.projection.weight.grad.abs().sum()>0
    assert m((torch.zeros(2,0,512),torch.zeros(2,0),torch.zeros(2,0,dtype=torch.bool)))[0].shape==(2,0,128)

def test_photo_cache_and_invalid_keys(tmp_path):
    c=tmp_path/"cache";initialize_cache(c,data_snapshot="test",alignment_version="test")
    p=tmp_path/"a.jpg";Image.new("RGB",(32,32),(1,2,3)).save(p)
    r=dict(weld_id="session/weld",image_paths=[p,tmp_path/"missing.jpg"])
    meta=prepare_photo_cache(r,c,TinyBackbone(),tmp_path)
    with np.load(cache_path(c,"photo",r["weld_id"]),allow_pickle=False) as z:
        assert z["values"].shape==(1,512) and list(z["image_paths"])==["a.jpg"]
    assert len(meta["issues"])==1
    for key in ("../bad","/absolute","C:/bad",r"a\b"):
        with pytest.raises(ValueError):cache_path(tmp_path,"video",key)
    with pytest.raises(ValueError):initialize_cache(c,fps=8,data_snapshot="test",alignment_version="test")

def test_corruption_and_stale_source(prepared):
    r,c,_=prepared;cache_path(c,"video",r["weld_id"]).write_bytes(b"invalid")
    assert read_video_features(r,.5,c)[0].shape==(0,512)

def test_float32_rounding_does_not_admit_future_frame(prepared):
    r,c,_=prepared;p=cache_path(c,"video",r["weld_id"])
    with np.load(p,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    arrays["exact_times_s"][2]=.500000001
    np.savez_compressed(p,**arrays)
    assert read_video_features(r,.5,c)[0].shape==(2,512)


def test_relocated_source_is_accepted_only_when_content_matches(prepared,tmp_path):
    import shutil,os
    r,c,_=prepared
    moved=tmp_path/"copy"/r["video_path"].name;moved.parent.mkdir()
    shutil.copyfile(r["video_path"],moved);os.utime(moved,(123456789,123456789))
    assert read_video_features(dict(r,video_path=moved),.5,c)[0].shape==(3,512)
    raw=bytearray(moved.read_bytes());raw[-10]^=1;moved.write_bytes(raw)
    assert read_video_features(dict(r,video_path=moved),.5,c)[0].shape==(0,512)

def test_shared_photo_reader_and_resume(tmp_path):
    from welding.vision import read_photo_cache,cache_is_current
    c=tmp_path/"cache";initialize_cache(c,data_snapshot="test",alignment_version="test")
    p=tmp_path/"one.jpg";Image.new("RGB",(32,32),(100,120,140)).save(p)
    missing=tmp_path/"missing.jpg";r=dict(weld_id="s/w",image_paths=[p,missing])
    prepare_photo_cache(r,c,TinyBackbone(),tmp_path)
    v,paths=read_photo_cache(r,c)
    assert v.shape==(1,512) and list(paths)==["one.jpg"]
    assert cache_is_current(r,c,"photo",tmp_path)
    Image.new("RGB",(32,32)).save(missing)
    assert not cache_is_current(r,c,"photo",tmp_path)

def test_corrupt_scalar_timestamp_returns_empty(prepared):
    r,c,_=prepared;p=cache_path(c,"video",r["weld_id"])
    with np.load(p,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    arrays["end_times_s"]=np.asarray(1.);np.savez_compressed(p,**arrays)
    assert read_video_features(r,.5,c)[0].shape==(0,512)





def test_explicit_pending_alignment_is_rejected(prepared):
    r,c,_=prepared
    assert read_video_features(dict(r,video_alignment_status="pending_visual_review"),.5,c)[0].shape==(0,512)

def test_optional_source_id_does_not_break_A_records(prepared):
    r,c,m=prepared
    prepare_video_cache(dict(r,video_source_id="session/weld/video.avi"),c,m)
    assert read_video_features(r,.5,c)[0].shape==(3,512)


def test_repaired_photo_invalidates_partial_cache(tmp_path):
    from welding.vision import read_photo_cache
    c=tmp_path/"cache";initialize_cache(c,data_snapshot="test",alignment_version="test")
    good=tmp_path/"good.jpg";Image.new("RGB",(32,32)).save(good)
    bad=tmp_path/"bad.jpg";bad.write_bytes(b"not a jpeg")
    r=dict(weld_id="s/w",image_paths=[good,bad])
    prepare_photo_cache(r,c,TinyBackbone(),tmp_path)
    assert read_photo_cache(r,c)[0].shape==(1,512)
    Image.new("RGB",(32,32)).save(bad)
    assert read_photo_cache(r,c)[0].shape==(0,512)


def test_frozen_photo_features_can_be_reused_across_alignment_versions(tmp_path):
    from welding.vision import reuse_photo_cache, read_photo_cache
    old,new=tmp_path/"old",tmp_path/"new"
    initialize_cache(old,data_snapshot="test",alignment_version="old")
    initialize_cache(new,data_snapshot="test",alignment_version="new")
    image=tmp_path/"one.jpg";Image.new("RGB",(32,32),(30,50,70)).save(image)
    r=dict(weld_id="s/w",image_paths=[image])
    prepare_photo_cache(r,old,TinyBackbone(),tmp_path)
    meta=reuse_photo_cache(r,old,new,tmp_path)
    assert meta["reused_from"]["config"]["alignment_version"]=="old"
    assert meta["config"]["alignment_version"]=="new"
    np.testing.assert_array_equal(read_photo_cache(r,old)[0],read_photo_cache(r,new)[0])

def test_photo_reuse_refuses_different_visual_preprocessing(tmp_path):
    import json
    from welding.vision import reuse_photo_cache
    old,new=tmp_path/"old",tmp_path/"new"
    initialize_cache(old,data_snapshot="test",alignment_version="old")
    initialize_cache(new,data_snapshot="test",alignment_version="new")
    image=tmp_path/"one.jpg";Image.new("RGB",(32,32)).save(image)
    r=dict(weld_id="s/w",image_paths=[image])
    prepare_photo_cache(r,old,TinyBackbone(),tmp_path)
    cfg=json.loads((new/"config.json").read_text());cfg["preprocess_version"]="different"
    (new/"config.json").write_text(json.dumps(cfg))
    assert reuse_photo_cache(r,old,new,tmp_path) is None
    assert not cache_path(new,"photo",r["weld_id"]).exists()


def test_image_encoding_microbatches_preserve_generator_order():
    class RecordingBackbone(TinyBackbone):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, values):
            self.batch_sizes.append(len(values))
            assert torch.is_inference_mode_enabled()
            assert not self.training
            return super().forward(values)

    model = RecordingBackbone()
    images = [np.full((16, 16, 3), i, dtype=np.uint8) for i in range(5)]
    actual = encode_images((image for image in images), model, batch_size=2)
    assert model.batch_sizes == [2, 2, 1]
    assert actual.shape == (5, 512) and actual.dtype == np.float32
    np.testing.assert_array_equal(actual[:, 0], np.arange(5))
    np.testing.assert_array_equal(actual, encode_images(images, model, batch_size=8))
    with pytest.raises(ValueError, match="batch_size"):
        encode_images(images, model, batch_size=0)


def test_frozen_image_backbone_never_updates_batchnorm_statistics():
    class NormalizedBackbone(TinyBackbone):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm2d(3)
            self.head = nn.Linear(3, 512)

        def forward(self, values):
            return self.head(self.norm(values).mean((2, 3)))

    model = NormalizedBackbone().train()
    mean_before = model.norm.running_mean.clone()
    variance_before = model.norm.running_var.clone()
    images = [np.full((16, 16, 3), value, np.uint8) for value in (10, 40, 90)]
    first = encode_images(images, model, batch_size=1)
    second = encode_images(images, model, batch_size=3)
    np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(model.norm.running_mean, mean_before)
    torch.testing.assert_close(model.norm.running_var, variance_before)
    assert not model.training and not model.norm.training
    assert all(not parameter.requires_grad and parameter.grad is None
               for parameter in model.parameters())


def test_video_projection_prefix_is_independent_of_future_tokens():
    model = VideoEncoder().eval()
    prefix = torch.randn(2, 3, 512)
    times = torch.arange(3, dtype=torch.float32).repeat(2, 1) / 4
    mask = torch.tensor([[True, True, False], [True, False, False]])
    early, returned_times, returned_mask = model((prefix, times, mask))
    full = torch.cat([prefix, torch.randn(2, 4, 512) * 1000], dim=1)
    full_times = torch.arange(7, dtype=torch.float32).repeat(2, 1) / 4
    full_mask = torch.cat([mask, torch.ones(2, 4, dtype=torch.bool)], dim=1)
    full_tokens, _, _ = model((full, full_times, full_mask))
    torch.testing.assert_close(early, full_tokens[:, :3])
    assert returned_times is times and returned_mask is mask


def test_video_projection_rejects_mixed_stream_devices():
    model = VideoEncoder()
    values = torch.zeros(2, 3, 512)
    times = torch.empty(2, 3, device="meta")
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="same device"):
        model((values, times, mask))


def test_coverage_boundary_allows_only_arithmetic_roundoff(prepared):
    r, c, model = prepared
    r = dict(r, video_start_s=.2, video_end_s=.7)
    prepare_video_cache(r, c, model)
    full, full_times = read_video_features(r, None, c)
    values, times = read_video_features(r, .5, c)
    assert full.shape == (2, 512)
    np.testing.assert_array_equal(values, full)
    np.testing.assert_array_equal(times, full_times)
    assert np.all(times <= .5)
    assert read_video_features(r, .500000001, c)[0].shape == (0, 512)


def test_same_stat_changed_video_invalidates_cache(prepared):
    import os
    from welding.vision import cache_is_current

    r, c, _ = prepared
    source = r["video_path"]
    stat = source.stat()
    raw = bytearray(source.read_bytes())
    raw[-10] ^= 1
    source.write_bytes(raw)
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.stat().st_size == stat.st_size
    assert source.stat().st_mtime_ns == stat.st_mtime_ns
    assert read_video_features(r, .5, c)[0].shape == (0, 512)
    assert not cache_is_current(r, c, "video")


def test_same_stat_changed_photo_invalidates_cache_and_reuse(tmp_path):
    import os
    from welding.vision import read_photo_cache, cache_is_current, reuse_photo_cache

    old, new = tmp_path / "old", tmp_path / "new"
    initialize_cache(old, data_snapshot="test", alignment_version="old")
    initialize_cache(new, data_snapshot="test", alignment_version="new")
    source = tmp_path / "photo.bmp"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(source)
    r = dict(weld_id="s/w", image_paths=[source])
    prepare_photo_cache(r, old, TinyBackbone(), tmp_path)
    stat = source.stat()
    Image.new("RGB", (32, 32), (40, 50, 60)).save(source)
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.stat().st_size == stat.st_size
    assert source.stat().st_mtime_ns == stat.st_mtime_ns
    assert read_photo_cache(r, old)[0].shape == (0, 512)
    assert not cache_is_current(r, old, "photo", tmp_path)
    assert reuse_photo_cache(r, old, new, tmp_path) is None
    assert not cache_path(new, "photo", r["weld_id"]).exists()


def test_changed_video_source_id_invalidates_resume(prepared):
    from welding.vision import cache_is_current

    record, cache, model = prepared
    record = dict(record, video_source_id="original")
    prepare_video_cache(record, cache, model)
    assert cache_is_current(record, cache, "video")
    changed = dict(record, video_source_id="replacement")
    assert not cache_is_current(changed, cache, "video")
    assert read_video_features(changed, .5, cache)[0].shape == (0, 512)
    prepare_video_cache(changed, cache, model)
    assert cache_is_current(changed, cache, "video")
    assert read_video_features(changed, .5, cache)[0].shape == (3, 512)


def test_same_stat_repaired_photo_invalidates_failed_cache(tmp_path):
    import os
    from welding.vision import cache_is_current, read_photo_cache

    cache = tmp_path / "cache"
    initialize_cache(cache, data_snapshot="test", alignment_version="test")
    photo = tmp_path / "photo.bmp"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(photo)
    valid_bytes = photo.read_bytes()
    photo.write_bytes(b"x" * len(valid_bytes))
    original_stat = photo.stat()
    record = dict(weld_id="s/w", image_paths=[photo])
    model = TinyBackbone()
    prepare_photo_cache(record, cache, model, tmp_path)
    assert cache_is_current(record, cache, "photo", tmp_path)

    photo.write_bytes(valid_bytes)
    os.utime(photo, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert photo.stat().st_size == original_stat.st_size
    assert photo.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert not cache_is_current(record, cache, "photo", tmp_path)
    assert read_photo_cache(record, cache)[0].shape == (0, 512)
    prepare_photo_cache(record, cache, model, tmp_path)
    assert cache_is_current(record, cache, "photo", tmp_path)
    assert read_photo_cache(record, cache)[0].shape == (1, 512)
