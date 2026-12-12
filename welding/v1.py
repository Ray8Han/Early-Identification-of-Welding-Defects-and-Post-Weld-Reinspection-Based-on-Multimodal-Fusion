"""F：V1 独立分支拟合与焊缝级决策融合。"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import audio, review, sensor, vision

PROCESS_MODALITIES = ("sensor", "audio", "video")
STAGES = ("early", "full", "post_weld")
SCORE_COLUMNS = ["weld_id", "model_version", "observation", "cutoff_s", "score", "available"]
LOG = logging.getLogger(__name__)


def _check_records(records, *, training=False):
    ids = [row["weld_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("records 中 weld_id 重复")
    for row in records:
        if not isinstance(row["weld_id"], str) or not row["weld_id"]:
            raise ValueError("weld_id 必须是非空字符串")
        if training and row.get("project_split") != "train":
            raise ValueError("fit_branches 只接受 project_split=train 的记录")
        if training and row.get("y_binary") not in (0, 1):
            raise ValueError("训练标签必须为 0/1")


def _cutoff(cfg):
    value = float(cfg["t_early_s"])
    if not np.isfinite(value) or value <= 0:
        raise ValueError("t_early_s 必须是有限正数")
    return value


def _feature(record, modality, cutoff_s, cache):
    try:
        if modality == "sensor":
            times, values = sensor.read_sensor(record, cutoff_s)
            result = sensor.sensor_features(times, values) if len(values) >= 2 else None
        elif modality == "audio":
            wave, sr = audio.read_audio(record, cutoff_s)
            result = audio.audio_features(wave, sr) if sr > 0 and len(wave) >= round(sr * .025) else None
        elif modality == "video":
            values, _ = vision.read_video_features(record, cutoff_s, cache)
            result = vision.mean_features(values) if len(values) else None
        else:
            values = review.read_photo_features(record, cache)
            result = vision.mean_features(values) if len(values) else None
    except NotImplementedError as exc:
        raise NotImplementedError(f"{modality} 上游接口尚未实现，无法生成真实训练特征") from exc
    if result is None:
        return None
    result = np.asarray(result, dtype=np.float32)
    if result.ndim != 1:
        raise ValueError(f"{modality} 特征必须是一维向量")
    if not np.isfinite(result).all():
        LOG.warning("特征不可用 weld_id=%s modality=%s", record["weld_id"], modality)
        return None
    return result


def fit_branches(train_records, cfg, cache) -> dict:
    """仅在 train 拟合六个过程分类器和一个照片分类器，预处理随 Pipeline 保存。"""
    records = list(train_records)
    _check_records(records, training=True)
    early = _cutoff(cfg)
    models = {}
    for modality in (*PROCESS_MODALITIES, "photo"):
        observations = ("post_weld",) if modality == "photo" else ("early", "full")
        for observation in observations:
            cutoff = early if observation == "early" else None
            features, labels = [], []
            for record in records:
                feature = _feature(record, modality, cutoff, cache)
                if feature is not None:
                    features.append(feature)
                    labels.append(record["y_binary"])
            if set(labels) != {0, 1}:
                raise ValueError(f"{modality}/{observation} 的有效训练样本须同时包含正常和异常")
            if modality == "sensor":
                classifier = RandomForestClassifier(
                    n_estimators=cfg.get("v1", {}).get("n_estimators", 200),
                    random_state=cfg["split_seed"], n_jobs=-1,
                )
            else:
                classifier = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=1000, random_state=cfg["split_seed"]),
                )
            classifier.fit(np.stack(features), np.asarray(labels))
            models[(modality, observation)] = classifier
    return models


def score_branches(models, records, cfg, cache):
    """生成逐分支长表，缺失特征用 available=False 和 NaN 分数记录。"""
    records = list(records)
    _check_records(records)
    early = _cutoff(cfg)
    rows = []
    for record in records:
        for modality in (*PROCESS_MODALITIES, "photo"):
            observations = ("post_weld",) if modality == "photo" else ("early", "full")
            for observation in observations:
                cutoff = early if observation == "early" else None
                feature = _feature(record, modality, cutoff, cache)
                model = models[(modality, observation)]
                score = np.nan
                if feature is not None:
                    positive = np.flatnonzero(model.classes_ == 1)
                    if len(positive) != 1:
                        raise ValueError("分支模型必须包含标签 1")
                    score = float(model.predict_proba(feature[None])[0, positive[0]])
                    if not np.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError("分类器返回无效分数")
                rows.append(dict(weld_id=record["weld_id"], model_version="v1",
                                 modality=modality, observation=observation, cutoff_s=cutoff,
                                 score=score, available=feature is not None))
    return pd.DataFrame(rows, columns=[*SCORE_COLUMNS, "modality"])


def fuse_scores(branch_scores):
    """按版本和焊缝严格配对，三路有效才融合过程，完整过程与照片各占一半。"""
    required = {*SCORE_COLUMNS, "modality"}
    if not required.issubset(branch_scores.columns):
        raise ValueError(f"分支表缺列 {required - set(branch_scores.columns)}")
    keys = ["model_version", "weld_id", "observation", "modality"]
    if branch_scores[keys].isna().any().any() or branch_scores.duplicated(keys).any():
        raise ValueError("分支表存在空主键或重复主键")
    rows = []
    for (version, weld), group in branch_scores.groupby(["model_version", "weld_id"], sort=True):
        indexed = {}
        for row in group.to_dict("records"):
            key = row["modality"], row["observation"]
            if key not in {(m, s) for m in PROCESS_MODALITIES for s in ("early", "full")} | {("photo", "post_weld")}:
                raise ValueError(f"未知模态阶段 {key}")
            if not isinstance(row["available"], (bool, np.bool_)):
                raise ValueError("available 必须为布尔值")
            if row["available"] and (not np.isfinite(row["score"]) or not 0 <= row["score"] <= 1):
                raise ValueError("可用分支分数必须在 [0,1]")
            indexed[key] = row
        early_rows = group.loc[group.observation.eq("early")]
        cutoffs = early_rows.cutoff_s.dropna().unique()
        if not early_rows.empty and (len(cutoffs) != 1 or early_rows.cutoff_s.isna().any()
                                     or not np.isfinite(cutoffs[0]) or cutoffs[0] <= 0):
            raise ValueError("同一焊缝的早期分支必须使用相同的正截止秒数")
        process = {}
        for stage in ("early", "full"):
            components = [indexed.get((m, stage)) for m in PROCESS_MODALITIES]
            available = all(c is not None and c["available"] for c in components)
            score = float(np.mean([c["score"] for c in components])) if available else np.nan
            process[stage] = (score, available)
            rows.append(dict(weld_id=weld, model_version=version, observation=stage,
                             cutoff_s=float(cutoffs[0]) if stage == "early" and len(cutoffs) else None,
                             score=score, available=available))
        photo = indexed.get(("photo", "post_weld"))
        available = bool(process["full"][1] and photo is not None and photo["available"])
        score = (process["full"][0] + photo["score"]) / 2 if available else np.nan
        rows.append(dict(weld_id=weld, model_version=version, observation="post_weld",
                         cutoff_s=None, score=score, available=available))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)
