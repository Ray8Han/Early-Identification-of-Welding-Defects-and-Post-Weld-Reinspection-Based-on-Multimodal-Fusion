"""F：训练、检查点与预测。命令入口为 python -m welding.run --help。"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from . import data, v1, v2


def seed_everything(seed):
    """入口在创建网络和 DataLoader 之前设置随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _atomic_save(path, writer):
    """每个文件独立原子替换，中断时保留已发布文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tmp-", suffix=path.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _collect(model, loader, cfg):
    device = torch.device(cfg.get("training", {}).get("device", "cpu"))
    model.to(device).eval()
    rows, labels = [], {}
    with torch.inference_mode():
        for batch in loader:
            outputs = model(_to_device(batch, device))
            for i, weld_id in enumerate(batch["weld_ids"]):
                if weld_id in labels:
                    raise ValueError(f"预测 loader 重复焊缝: {weld_id}")
                labels[weld_id] = float(batch["labels"][i])
                for stage in v2.STAGES:
                    logits, valid = outputs[stage]
                    available = bool(valid[i].item())
                    score = float(logits[i].sigmoid().item()) if available else np.nan
                    if available and not np.isfinite(score):
                        raise ValueError(f"非有限预测: {weld_id}/{stage}")
                    rows.append(dict(weld_id=weld_id, model_version="v2", observation=stage,
                                     cutoff_s=cfg["t_early_s"] if stage == "early" else None,
                                     score=score, available=available))
    return pd.DataFrame(rows, columns=v1.SCORE_COLUMNS), labels


def predict_v2(model, loader, cfg):
    """返回统一的三阶段长表，保持不可用样本行和空分数。"""
    return _collect(model, loader, cfg)[0]


def train_v2(model, train_loader, val_loader, cfg, output_dir: Path) -> Path:
    """仅更新 train，按验证 early AP 保存 best.pt，记录每轮损失和 AP。"""
    output_dir = Path(output_dir)
    training = cfg.get("training", {})
    seed_everything(int(cfg["split_seed"]))
    epochs = int(training.get("epochs", 30))
    if epochs < 1:
        raise ValueError("epochs 必须为正数")
    device = torch.device(training.get("device", "cpu"))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training.get("lr", 3e-4)))
    amp = bool(training.get("bf16", False))
    if amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 训练需要支持 BF16 的 CUDA 设备")
    clip = float(training.get("grad_clip", 1.0))
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("grad_clip 必须为有限正数")
    clean_cfg = json.loads(json.dumps(cfg, default=str))
    _atomic_save(output_dir / "config.json",
                 lambda p: p.write_text(json.dumps(clean_cfg, indent=2, ensure_ascii=False), encoding="utf-8"))
    best, history = -math.inf, []
    for epoch in range(epochs):
        model.train()
        total_loss, count, skipped = 0.0, 0, 0
        for original in train_loader:
            batch = _to_device(original, device)
            if not any(mask.any().item() for mask in batch["stage_valid"].values()):
                skipped += 1
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                outputs = model(batch)
                if not any(mask.any().item() for _, mask in outputs.values()):
                    skipped += 1
                    continue
                loss = v2.joint_loss(outputs, batch["labels"])
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            optimizer.step()
            n = int(torch.stack([valid for _, valid in outputs.values()]).any(0).sum().item())
            total_loss += loss.item() * n
            count += n
        if not count:
            raise ValueError("train 没有有效样本，请检查三路输入和时间边界")
        scores, labels = _collect(model, val_loader, cfg)
        early = scores.loc[scores.observation.eq("early") & scores.available].copy()
        y = early.weld_id.map(labels).to_numpy()
        if len(np.unique(y)) != 2:
            raise ValueError("val 的有效 early 样本必须同时包含正常和异常，无法选择检查点")
        ap = float(average_precision_score(y, early.score))
        history.append(dict(epoch=epoch + 1, train_loss=total_loss / count,
                            val_early_ap=ap, valid_train=count, skipped_batches=skipped))
        _atomic_save(output_dir / "history.csv", lambda p: pd.DataFrame(history).to_csv(p, index=False))
        logging.info("epoch=%s train_loss=%.5f val_early_ap=%.5f", epoch + 1, total_loss/count, ap)
        if ap > best:
            best = ap
            checkpoint = dict(
                model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                cfg=clean_cfg, epoch=epoch + 1, val_early_ap=ap,
                torch_version=str(torch.__version__), numpy_version=str(np.__version__),
            )
            _atomic_save(output_dir / "best.pt", lambda p: torch.save(checkpoint, p))
    return output_dir / "best.pt"


class WeldDataset(Dataset):
    """按需读取冻结清单，视觉特征由 D/E 离线准备。"""
    def __init__(self, records, cfg, cache):
        self.records, self.cfg, self.cache = records, cfg, cache

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        directory = self.cfg.get("training", {}).get("input_cache_dir")
        if directory is None:
            return v2.make_sample(record, self.cfg, self.cache)
        # Cache is scoped to an immutable data/visual snapshot and feature settings.
        identity = dict(record=record, sensor=self.cfg["sensor"], audio=self.cfg["audio"],
                        cutoff=self.cfg["t_early_s"], visual_cache=str(self.cache))
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
        path = Path(directory) / (key + ".joblib")
        if not path.exists():
            sample = v2.make_sample(record, self.cfg, self.cache)
            _atomic_save(path, lambda temporary: joblib.dump(sample, temporary))
        return joblib.load(path)


def _loader(records, cfg, cache, *, shuffle=False):
    settings = cfg.get("training", {})
    generator = torch.Generator().manual_seed(cfg["split_seed"])
    return DataLoader(WeldDataset(records, cfg, cache),
                      batch_size=int(settings.get("batch_size", 8)),
                      num_workers=int(settings.get("num_workers", 0)),
                      shuffle=shuffle, generator=generator, collate_fn=v2.collate_welds)


def _directory(root, section, name):
    if not isinstance(name, str) or not name or any(c not in
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError(f"{section} 版本 ID 仅允许字母、数字、_、-")
    return root / section / name


def _load_experiment(config_path):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    required = {"data_root", "artifact_root", "split_id", "run_id", "cache_version",
                "split_seed", "t_early_s", "sensor", "audio", "vision"}
    if required.difference(cfg):
        raise ValueError(f"实验配置缺少 {sorted(required.difference(cfg))}，示例见 docs/F-handoff.md")
    v1._cutoff(cfg)
    for key in ("data_root", "artifact_root"):
        path = Path(cfg[key]).expanduser()
        cfg[key] = str((config_path.parent / path).resolve() if not path.is_absolute() else path.resolve())
    artifact = Path(cfg["artifact_root"])
    split_dir = _directory(artifact, "splits", cfg["split_id"])
    run_dir = _directory(artifact, "runs", cfg["run_id"])
    cache = _directory(artifact / "cache", "vision", cfg["cache_version"])
    # cfg[vision] 和已发布缓存必须采用同一组视觉配置。
    visual = json.loads((cache / "config.json").read_text(encoding="utf-8-sig"))
    for key in ("fps", "weights", "preprocess_version"):
        if visual[key] != cfg["vision"][key]:
            raise ValueError(f"视觉配置与缓存不符: {key}")
    cfg["visual_cache_config"] = visual
    manifest = pd.read_parquet(split_dir / "manifest.parquet")
    if manifest.weld_id.duplicated().any() or manifest.groupby("session_id").project_split.nunique().gt(1).any():
        raise ValueError("冻结清单存在重复 ID 或会话交叉")
    if manifest.project_split.isna().any() or not manifest.project_split.isin(["train", "val", "test"]).all():
        raise ValueError("清单 project_split 无效")
    if not manifest.split_seed.eq(cfg["split_seed"]).fillna(False).all():
        raise ValueError("清单 split_seed 与实验配置不符")
    path = run_dir / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != cfg:
        raise ValueError("run_id 已对应另一份配置，请使用新 run_id")
    return cfg, manifest, cache, run_dir


def _publish(frame, path):
    """共用运行目录中按模型版本更新预测表，V1/V2 可顺序追加。"""
    path = Path(path)
    versions = frame.model_version.unique()
    if path.exists():
        old = pd.read_parquet(path)
        frame = pd.concat([old.loc[~old.model_version.isin(versions)], frame], ignore_index=True)
    keys = ["model_version", "weld_id", "observation"]
    if "modality" in frame:
        keys.append("modality")
    if frame.duplicated(keys).any():
        raise ValueError("待保存表主键重复")
    _atomic_save(path, lambda p: frame.to_parquet(p, index=False))


def main():
    parser = argparse.ArgumentParser(description="F 的两版焊接融合训练与预测")
    parser.add_argument("command", choices=["train-v1", "train-v2", "predict"])
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="predict 时加载的模型")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="predict 时使用的划分")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg, manifest, cache, run_dir = _load_experiment(args.config)
    seed_everything(cfg["split_seed"])
    _atomic_save(run_dir / "config.json",
                 lambda p: p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"))
    root = Path(cfg["data_root"])
    split = args.split if args.command == "predict" else "val"
    records = data.records_for(manifest, split, root)
    version = args.version if args.command == "predict" else args.command.removeprefix("train-")
    model_dir = run_dir / "models" / version
    if version == "v1":
        if args.command == "train-v1":
            train = data.records_for(manifest, "train", root)
            models = v1.fit_branches(train, cfg, cache)
            _atomic_save(model_dir / "branches.joblib", lambda p: joblib.dump(models, p))
        else:
            # 只加载本项目成员可信的 joblib 产物。
            models = joblib.load(model_dir / "branches.joblib")
        branches = v1.score_branches(models, records, cfg, cache)
        scores = v1.fuse_scores(branches)
        _publish(branches, run_dir / split / "branch_scores.parquet")
    else:
        model = v2.WeldModel()
        if args.command == "train-v2":
            train = data.records_for(manifest, "train", root)
            train_v2(model, _loader(train, cfg, cache, shuffle=True),
                     _loader(records, cfg, cache), cfg, model_dir)
        checkpoint = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["cfg"] != cfg:
            raise ValueError("检查点配置与本次实验不符")
        model.load_state_dict(checkpoint["model_state_dict"])
        scores = predict_v2(model, _loader(records, cfg, cache), cfg)
    _publish(scores, run_dir / split / "predictions.parquet")
    logging.info("已保存 %s/%s/predictions.parquet", run_dir, split)


if __name__ == "__main__":
    main()
