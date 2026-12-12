"""Prepare auditable offline alignment and resumable visual caches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import time

import av
import numpy as np
import pandas as pd
import soundfile as sf

from . import data, sensor, vision
from .audio_experiment import estimate_audio_bounds


def estimate_video_bounds(path):
    times, levels = [], []
    first = last = coverage = None
    next_t = 0.
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            if frame.pts is None:
                raise ValueError("missing_pts")
            stamp = float(frame.pts * frame.time_base)
            if first is None:
                first = stamp
            if last is not None and stamp <= last:
                raise ValueError("nonmonotonic_pts")
            last = stamp
            coverage = stamp + float((frame.duration or 0) * frame.time_base)
            if stamp >= next_t:
                levels.append(float(frame.reformat(width=96,height=60,format="gray").to_ndarray().mean()))
                times.append(stamp)
                next_t = stamp + .09
    t, y = np.asarray(times), np.asarray(levels)
    if len(y) < 20:
        raise ValueError("short_video")
    baseline = float(np.median(y[t <= first+1.]))
    mad = float(np.median(np.abs(y[t <= first+1.]-baseline)))
    threshold = baseline + max(5., 8.*mad)
    hits = np.flatnonzero(y >= threshold)
    if len(hits)<10 or hits[0]<2 or hits[-1]>=len(t)-2:
        raise ValueError("unbounded_or_weak_video_arc")
    start,end = float(t[hits[0]]),float(t[hits[-1]])
    if not 1. <= end-start <= 120.:
        raise ValueError("invalid_video_duration")
    return dict(video_start_s=start,video_end_s=end,video_baseline=baseline,
                video_luma_threshold=threshold,video_active_samples=len(hits),
                video_coverage_end_s=coverage,video_available=True,video_verified=True,
                video_status="ok",video_issue=None,
                video_alignment_status="offline_estimated_luma_v1")


def align_record(record):
    result = sensor.verify_sensor_record(record)
    result.update(audio_alignment_method="electrical_reference_local_rms_8db_v1",
                  video_alignment_method="actual_pts_luma_10hz_baseline_plus_5")
    for modality in ("audio","video"):
        try:
            path = record.get(modality+"_path")
            if not path:
                raise ValueError("missing_file")
            if modality=="audio":
                if not result["sensor_available"]:
                    raise ValueError("missing_electrical_reference")
                start,end,gain = estimate_audio_bounds(path,result["sensor_start_s"],
                                                       result["sensor_end_s"]-result["sensor_start_s"])
                info = sf.info(path)
                if end>info.duration or start<0:
                    raise ValueError("audio_full_process_not_covered")
                result.update(audio_start_s=start,audio_end_s=end,onset_gain_db=gain,
                              audio_sample_rate=info.samplerate,audio_available=True,
                              audio_verified=True,audio_status="ok",audio_issue=None)
            else:
                bounds=estimate_video_bounds(path)
                if result["sensor_available"]:
                    duration=result["sensor_end_s"]-result["sensor_start_s"]
                    if abs(bounds["video_end_s"]-bounds["video_start_s"]-duration)>max(2.,duration*.15):
                        raise ValueError("video_sensor_duration_mismatch")
                result.update(bounds)
        except (OSError,RuntimeError,ValueError,av.FFmpegError) as exc:
            result.update({modality+"_start_s":None,modality+"_end_s":None,
                           modality+"_available":False,modality+"_verified":False,
                           modality+"_status":"alignment_failed",modality+"_issue":str(exc)})
    return result


def prepare_manifest(cfg,workers=4):
    root=Path(cfg["data_root"])
    artifact=Path(cfg["artifact_root"])
    output=artifact/"splits"/cfg["split_id"]
    work=artifact/"preparation"/cfg["split_id"]
    work.mkdir(parents=True,exist_ok=True)
    base=work/"base.parquet"
    if base.exists():
        manifest=pd.read_parquet(base)
    else:
        print("Scanning official manifest and photos",flush=True)
        manifest=data.assign_session_split(data.build_manifest(root),cfg["split_seed"])
        manifest.to_parquet(base,index=False)
    records=[r for split in ("train","val","test") for r in data.records_for(manifest,split,root)]
    def checked(record):
        path=work/"alignment"/(record["weld_id"]+".json")
        if path.exists():
            return record["weld_id"],json.loads(path.read_text(encoding="utf-8"))
        values=align_record(record)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(values),encoding="utf-8")
        return record["weld_id"],values
    results={}
    start=time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for n,(identity,values) in enumerate(pool.map(checked,records),1):
            results[identity]=values
            if n%50==0:
                print(f"alignment {n}/{len(records)} elapsed={time.monotonic()-start:.0f}s",flush=True)
    columns=pd.DataFrame.from_dict(results,orient="index")
    columns.index.name="weld_id"
    manifest=manifest.set_index("weld_id")
    for col in columns:
        manifest[col]=columns[col]
    manifest=manifest.reset_index()
    for index,row in manifest.iterrows():
        issues=data._as_list(row["quality_issues"],"quality_issues")
        for modality in ("sensor","audio","video"):
            if not row[modality+"_available"]:
                issues.append(dict(modality=modality,reason="alignment_failed",
                                   path=row[modality+"_path"] or "",
                                   detail=str(row.get(modality+"_issue") or row[modality+"_status"])))
        manifest.at[index,"quality_issues"]=issues
    data.save_manifest(manifest,output)
    manifest[["weld_id","project_split","y_binary"]+list(columns.columns)].to_csv(
        output/"alignment_report.csv",index=False,encoding="utf-8-sig")
    print(manifest.groupby("project_split")[["sensor_available","audio_available",
                                           "video_available","photo_available"]].sum().to_string(),flush=True)
    print(f"Frozen manifest: {output}",flush=True)


def prepare_cache(cfg,device="cuda:0"):
    import torch
    torch.set_num_threads(2)
    root=Path(cfg["data_root"])
    artifact=Path(cfg["artifact_root"])
    cache=artifact/"cache"/"vision"/cfg["cache_version"]
    vision.initialize_cache(cache,fps=cfg["vision"]["fps"],data_snapshot=cfg["split_id"],
                            alignment_version="offline_luma_rms_v1")
    backbone=vision.load_backbone(device=device,weights_dir=artifact/"weights")
    manifest=pd.read_parquet(artifact/"splits"/cfg["split_id"]/"manifest.parquet")
    records=[r for split in ("train","val","test") for r in data.records_for(manifest,split,root)]
    def extract(record):
        failures=[]
        for modality in ("photo","video"):
            if modality=="video" and not record["video_available"]:
                continue
            if vision.cache_is_current(record,cache,modality,root):
                continue
            try:
                if modality=="video":
                    vision.prepare_video_cache(record,cache,backbone,batch_size=16)
                else:
                    vision.prepare_photo_cache(record,cache,backbone,root)
            except (OSError,RuntimeError,ValueError,av.FFmpegError) as exc:
                failures.append(dict(weld_id=record["weld_id"],modality=modality,reason=str(exc)))
        return failures
    issues=[]
    start=time.monotonic()
    # The frozen eval backbone is read-only; each worker owns its decoder and output.
    with ThreadPoolExecutor(cfg["vision"].get("cache_workers",1)) as pool:
        for n,failures in enumerate(pool.map(extract,records),1):
            issues.extend(failures)
            if n%20==0:
                print(f"cache {n}/{len(records)} elapsed={time.monotonic()-start:.0f}s failures={len(issues)}",flush=True)
                pd.DataFrame(issues,columns=["weld_id","modality","reason"]).to_csv(cache/"extraction_issues.csv",index=False)
    pd.DataFrame(issues,columns=["weld_id","modality","reason"]).to_csv(cache/"extraction_issues.csv",index=False)
    print(f"Visual cache complete: {cache}; failures={len(issues)}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["manifest","cache"])
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8-sig"))
    logging.basicConfig(level=logging.ERROR)
    if args.stage=="manifest":
        prepare_manifest(cfg,args.workers)
    else:
        prepare_cache(cfg,args.device)


if __name__=="__main__":
    main()
