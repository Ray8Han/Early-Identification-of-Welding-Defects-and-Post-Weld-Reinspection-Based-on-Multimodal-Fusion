"""F：按焊缝联合训练的三模态过程网络与照片复检接口。"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import audio, review, sensor, vision

MODALITIES = ("sensor", "audio", "video")
STAGES = ("early", "full", "post_weld")


def make_sample(record, cfg, cache) -> dict:
    """调用 B–E 的公开读取器，分别创建 early/full，所有时间均为起弧后的秒数。"""
    cutoff = float(cfg["t_early_s"])
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("t_early_s 必须为有限正数")
    sample = {"weld_id": record["weld_id"], "label": record["y_binary"]}
    for stage, end in (("early", cutoff), ("full", None)):
        times, wave = sensor.read_sensor(record, end)
        sensor_stream = sensor.sensor_segments(times, wave, cfg)
        try:
            sound, sr = audio.read_audio(record, end)
            audio_stream = audio.audio_segments(sound, sr, cfg)
        except NotImplementedError as exc:
            raise NotImplementedError("C 的音频读取或切片接口尚未实现") from exc
        video_stream = vision.read_video_features(record, end, cache)
        streams = dict(zip(MODALITIES, (sensor_stream, audio_stream, video_stream)))
        # 上游负责截取原始数据，此处再次按片段结束时间过滤。
        if end is not None:
            streams = {m: (x[t <= np.float32(end)], t[t <= np.float32(end)])
                       for m, (x, t) in streams.items()}
        sample[stage] = streams
    sample["photos"] = review.read_photo_features(record, cache)
    sample["stage_valid"] = {
        stage: all(len(sample[stage][m][0]) > 0 for m in MODALITIES)
        for stage in ("early", "full")
    }
    sample["stage_valid"]["post_weld"] = sample["stage_valid"]["full"] and len(sample["photos"]) > 0
    return sample


def _pad_stream(streams):
    """独立补齐一个模态，保留空序列且拒绝不一致的特征尺寸。"""
    arrays = [np.asarray(x, dtype=np.float32) for x, _ in streams]
    shape = arrays[0].shape[1:]
    if not shape or any(x.shape[1:] != shape for x in arrays):
        raise ValueError("同一模态的片段形状必须一致")
    count = max(len(x) for x in arrays)
    values = torch.zeros((len(arrays), count, *shape), dtype=torch.float32)
    times = torch.zeros((len(arrays), count), dtype=torch.float32)
    valid = torch.zeros_like(times, dtype=torch.bool)
    for i, (array, (_, end_times)) in enumerate(zip(arrays, streams)):
        t = np.asarray(end_times, dtype=np.float32)
        if (t.shape != (len(array),) or not np.isfinite(array).all() or not np.isfinite(t).all()
                or (t < 0).any() or (np.diff(t) <= 0).any()):
            raise ValueError("片段与时间必须配对、有限，时间非负且递增")
        n = len(array)
        values[i, :n] = torch.from_numpy(array.copy())
        times[i, :n] = torch.from_numpy(t.copy())
        valid[i, :n] = True
    return values, times, valid


def collate_welds(samples) -> dict:
    """逐模态补齐时间维，三阶段保持相同的焊缝顺序。"""
    if not samples:
        raise ValueError("不能组装空批次")
    ids = [s["weld_id"] for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("批内焊缝 ID 重复")
    labels = torch.tensor([s["label"] for s in samples], dtype=torch.float32)
    if not torch.isin(labels, labels.new_tensor([0, 1])).all():
        raise ValueError("标签必须为 0/1")
    batch = {"weld_ids": ids, "labels": labels, "stage_valid": {}}
    for stage in ("early", "full"):
        batch[stage] = {m: _pad_stream([s[stage][m] for s in samples]) for m in MODALITIES}
        actual = torch.stack([batch[stage][m][2].any(1) for m in MODALITIES]).all(0)
        requested = torch.tensor([s["stage_valid"][stage] for s in samples], dtype=torch.bool)
        batch["stage_valid"][stage] = actual & requested
    photos = [np.asarray(s["photos"], dtype=np.float32) for s in samples]
    if any(p.ndim != 2 or p.shape[1] != 512 or not np.isfinite(p).all() for p in photos):
        raise ValueError("照片特征必须为有限的 [K,512]")
    count = max(len(p) for p in photos)
    batch["photos"] = torch.zeros(len(samples), count, 512)
    batch["photo_mask"] = torch.zeros(len(samples), count, dtype=torch.bool)
    for i, photo in enumerate(photos):
        batch["photos"][i, :len(photo)] = torch.from_numpy(photo.copy())
        batch["photo_mask"][i, :len(photo)] = True
    requested = torch.tensor([s["stage_valid"]["post_weld"] for s in samples], dtype=torch.bool)
    batch["stage_valid"]["post_weld"] = batch["stage_valid"]["full"] & batch["photo_mask"].any(1) & requested
    return batch


class ProcessFusion(nn.Module):
    """三路 128 维 token 的时间编码、模态嵌入与两层全局注意力。"""
    def __init__(self, dropout=0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 128))
        self.modality_embedding = nn.Embedding(3, 128)
        self.register_buffer("frequencies", torch.exp(torch.arange(0, 128, 2) * (-math.log(10000.0)/128)))
        layer = nn.TransformerEncoderLayer(128, 4, dim_feedforward=256,
                                            dropout=dropout, activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(128)
        self.classifier = nn.Linear(128, 1)

    def forward(self, encoded_streams):
        """返回 h_proc[B,128]、logits[B]，True 掩码表示有效观测。"""
        pieces, masks = [], []
        for i, name in enumerate(MODALITIES):
            x, times, valid = encoded_streams[name]
            if (x.ndim != 3 or x.shape[-1] != 128 or times.shape != x.shape[:2]
                    or valid.shape != times.shape or valid.dtype != torch.bool):
                raise ValueError("融合输入应为 [B,N,128]、[B,N]、bool[B,N]")
            if not torch.isfinite(x[valid]).all() or not torch.isfinite(times[valid]).all():
                raise ValueError("有效 token 和时间必须有限")
            clean_time = times.masked_fill(~valid, 0)
            phase = clean_time.unsqueeze(-1) * self.frequencies
            position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)
            token = x.masked_fill(~valid.unsqueeze(-1), 0) + position + self.modality_embedding.weight[i]
            pieces.append(token.masked_fill(~valid.unsqueeze(-1), 0))
            masks.append(valid)
        cls = self.cls_token.expand(pieces[0].shape[0], -1, -1)
        sequence = torch.cat([cls, *pieces], dim=1)
        cls_valid = torch.ones(cls.shape[:2], dtype=torch.bool, device=cls.device)
        valid = torch.cat([cls_valid, *masks], dim=1)
        h = self.norm(self.transformer(sequence, src_key_padding_mask=~valid)[:, 0])
        return h, self.classifier(h).squeeze(-1)


class WeldModel(nn.Module):
    """共享 early/full 网络，只有 full 表示进入复检。允许注入已实现的上游编码器。"""
    def __init__(self, *, sensor_encoder=None, audio_encoder=None, video_encoder=None,
                 review_head=None, dropout=0.1):
        super().__init__()
        self.encoders = nn.ModuleDict({
            "sensor": sensor.SensorEncoder() if sensor_encoder is None else sensor_encoder,
            "audio": audio.AudioEncoder() if audio_encoder is None else audio_encoder,
            "video": vision.VideoEncoder() if video_encoder is None else video_encoder,
        })
        self.fusion = ProcessFusion(dropout=dropout)
        self.review_head = review.ReviewHead(dropout=dropout) if review_head is None else review_head

    def forward(self, batch) -> dict:
        """每阶段返回 (logits[B], valid[B])；无照片行不参与复检计算。"""
        outputs, representations = {}, {}
        for stage in ("early", "full"):
            streams = {}
            actual = []
            for name in MODALITIES:
                x, times, valid = batch[stage][name]
                actual.append(valid.any(1))
                if valid.any():
                    try:
                        streams[name] = self.encoders[name]((x, times, valid))
                    except NotImplementedError as exc:
                        raise NotImplementedError(f"{name} 编码器尚未实现") from exc
                else:
                    streams[name] = (x.new_zeros((*valid.shape, 128)), times, valid)
            h, logits = self.fusion(streams)
            representations[stage] = h
            outputs[stage] = logits, batch["stage_valid"][stage] & torch.stack(actual).all(0)
        full_valid = outputs["full"][1]
        photo_mask = batch["photo_mask"] & full_valid.unsqueeze(1)
        logits, photo_valid = self.review_head(representations["full"], batch["photos"], photo_mask)
        outputs["post_weld"] = logits, full_valid & photo_valid & batch["stage_valid"]["post_weld"]
        return outputs


def joint_loss(outputs, labels):
    """对有效阶段逐焊缝平均，忽略无效 logits，整批无有效项时显式报错。"""
    total = torch.zeros_like(labels)
    count = torch.zeros_like(labels)
    for stage in STAGES:
        logits, valid = outputs[stage]
        if logits.shape != labels.shape or valid.shape != labels.shape or valid.dtype != torch.bool:
            raise ValueError("各阶段 logits、valid 和标签形状应为 [B]")
        if valid.any():
            loss = F.binary_cross_entropy_with_logits(logits[valid], labels[valid], reduction="none")
            total = total.index_add(0, valid.nonzero().flatten(), loss)
            count = count + valid.to(count.dtype)
    keep = count > 0
    if not keep.any():
        raise ValueError("整批无有效阶段，训练入口应跳过该批次")
    return (total[keep] / count[keep]).mean()
