"""E · 焊后照片、V2 复检与焊缝案例展示。

提供三个公开接口（`read_photo_features`、`ReviewHead`、`render_case`）以及
复检缓存批处理与判定变化分类辅助函数。所有运行期读取函数保持只读，不写缓存。
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
import math
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from welding.vision import cache_is_current, cache_path, prepare_photo_cache, read_photo_cache

LOG = logging.getLogger(__name__)
PHOTO_FEATURE_DIM = 512
STAGES = ("early", "full", "post_weld")
STAGE_LABELS = {
    "early": "早期观察",
    "full": "完整过程",
    "post_weld": "焊后复检",
}
PROCESS_COLUMNS = (
    "weld_type",
    "steel_type",
    "thickness_mm",
    "samples",
    "current_a",
    "voltage_v",
    "gas_bar",
    "robot_speed_cpm",
)
REVIEW_CHANGE_LABELS = {
    "corrected_fn": "纠正漏判",
    "eliminated_fp": "消除误报",
    "introduced_fn": "新增漏判",
    "introduced_fp": "新增误报",
    "unchanged": "判定相同",
    "post_weld_unavailable": "复检不可用",
    "full_unavailable": "完整过程不可用",
    "unknown_label": "标签未知",
}
_LABEL_TO_CHANGE_CODE = {label: code for code, label in REVIEW_CHANGE_LABELS.items()}


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    if isinstance(value, str):
        return value.strip() == ""
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if np.isscalar(result) else False


def _as_optional_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _as_optional_int(value: Any) -> int | None:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("0", "false", "normal", "good"):
            return 0
        if text in ("1", "true", "defective", "abnormal"):
            return 1
    number = float(value)
    if not math.isfinite(number):
        return None
    return int(round(number))


def _as_optional_bool(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
    return bool(value)


def _as_optional_binary(value: Any) -> int | None:
    parsed = _as_optional_int(value)
    if parsed is None:
        return None
    if parsed not in (0, 1):
        raise ValueError(f"Expected binary 0/1 value, got {value!r}")
    return parsed


def _as_list_safe(value: Any) -> list:
    if value is None or value is pd.NA:
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON list, got {type(parsed).__name__}")
        return parsed
    if np.isscalar(value) and pd.isna(value):
        return []
    raise ValueError(f"Expected list-like value, got {type(value).__name__}")


def _validate_weld_id(weld_id: str) -> str:
    if not isinstance(weld_id, str) or not weld_id.strip():
        raise ValueError(f"Invalid weld_id: {weld_id!r}")
    text = weld_id.strip()
    if "\\" in text or ":" in text:
        raise ValueError(f"Unsafe weld_id: {weld_id!r}")
    key = PurePosixPath(text)
    if key.is_absolute() or not key.parts or any(part in ("..", ".") for part in key.parts):
        raise ValueError(f"Unsafe weld_id: {weld_id!r}")
    return key.as_posix()


def classify_review_change(
    y_binary: Any,
    full_decision: Any,
    post_decision: Any,
    *,
    full_available: bool = True,
    post_available: bool = True,
) -> tuple[str, str]:
    """Classify post-weld reinspection change relative to full-process decision."""
    post_bin = _as_optional_binary(post_decision) if post_available else None
    if not post_available or post_bin is None:
        code = "post_weld_unavailable"
        return code, REVIEW_CHANGE_LABELS[code]

    full_bin = _as_optional_binary(full_decision) if full_available else None
    if not full_available or full_bin is None:
        code = "full_unavailable"
        return code, REVIEW_CHANGE_LABELS[code]

    label = _as_optional_binary(y_binary)
    if label is None:
        code = "unknown_label"
        return code, REVIEW_CHANGE_LABELS[code]

    if full_bin == post_bin:
        code = "unchanged"
    elif label == 1 and full_bin == 0 and post_bin == 1:
        code = "corrected_fn"
    elif label == 0 and full_bin == 1 and post_bin == 0:
        code = "eliminated_fp"
    elif label == 1 and full_bin == 1 and post_bin == 0:
        code = "introduced_fn"
    else:
        code = "introduced_fp"
    return code, REVIEW_CHANGE_LABELS[code]


def read_photo_features(record: dict[str, Any], cache: Path | str | None) -> np.ndarray:
    """调用共用视觉提取器取得有效照片特征 [K,512]，允许 K 为零（只读）。"""
    weld_id = record.get("weld_id")
    try:
        image_paths = _as_list_safe(record.get("image_paths"))
    except ValueError as exc:
        LOG.warning("photo unavailable weld_id=%s reason=%s", weld_id, exc)
        return np.empty((0, PHOTO_FEATURE_DIM), dtype=np.float32)

    if not image_paths:
        return np.empty((0, PHOTO_FEATURE_DIM), dtype=np.float32)

    if cache is None:
        LOG.warning("photo unavailable weld_id=%s reason=missing_cache", weld_id)
        return np.empty((0, PHOTO_FEATURE_DIM), dtype=np.float32)

    normalized = record if isinstance(record.get("image_paths"), list) else {**record, "image_paths": image_paths}
    values, _ = read_photo_cache(normalized, cache)
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != PHOTO_FEATURE_DIM or not np.isfinite(array).all():
        LOG.warning("photo unavailable weld_id=%s reason=invalid_feature_array", weld_id)
        return np.empty((0, PHOTO_FEATURE_DIM), dtype=np.float32)
    return np.ascontiguousarray(array, dtype=np.float32)


def prepare_photo_features(
    records: list[dict[str, Any]],
    cache: Path | str,
    backbone: nn.Module,
    data_root: Path | str,
    *,
    skip_current: bool = True,
) -> list[dict[str, Any]]:
    """Offline batch helper to populate photo caches via D's shared encoder."""
    summary: list[dict[str, Any]] = []
    for record in records:
        weld_id = str(record["weld_id"])
        if skip_current and cache_is_current(record, cache, "photo", data_root):
            summary.append({"weld_id": weld_id, "status": "reused"})
            continue
        metadata = prepare_photo_cache(record, cache, backbone, data_root)
        summary.append(
            {
                "weld_id": weld_id,
                "status": "written",
                "n_photos": len(metadata.get("sources", [])),
                "n_issues": len(metadata.get("issues", [])),
            }
        )
    return summary


class ReviewHead(nn.Module):
    """以完整过程特征查询照片，返回复检 logits [B] 与有效标记 [B]。"""

    def __init__(
        self,
        d_model: int = 128,
        photo_dim: int = PHOTO_FEATURE_DIM,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model <= 0 or photo_dim <= 0 or num_heads <= 0:
            raise ValueError("d_model, photo_dim, and num_heads must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.d_model = d_model
        self.photo_dim = photo_dim
        self.num_heads = num_heads
        self.photo_projection = nn.Linear(photo_dim, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)

    def _validate_inputs(
        self,
        h_full: torch.Tensor,
        photos: torch.Tensor,
        photo_mask: torch.Tensor,
    ) -> None:
        if not (torch.is_tensor(h_full) and torch.is_tensor(photos) and torch.is_tensor(photo_mask)):
            raise ValueError("h_full, photos, and photo_mask must be torch Tensors")
        if h_full.ndim != 2 or h_full.shape[1] != self.d_model or not h_full.is_floating_point():
            raise ValueError(f"Expected floating h_full [B,{self.d_model}], got {tuple(h_full.shape)}")
        if (
            photos.ndim != 3
            or photos.shape[0] != h_full.shape[0]
            or photos.shape[2] != self.photo_dim
            or not photos.is_floating_point()
        ):
            raise ValueError(f"Expected floating photos [B,K,{self.photo_dim}], got {tuple(photos.shape)}")
        if photo_mask.ndim != 2 or photo_mask.shape != photos.shape[:2] or photo_mask.dtype != torch.bool:
            raise ValueError(f"Expected bool photo_mask [B,K]={tuple(photos.shape[:2])}, got {tuple(photo_mask.shape)}")
        if not (h_full.device == photos.device == photo_mask.device):
            raise ValueError("h_full, photos, and photo_mask must be on the same device")

    def _attend(
        self,
        h_full: torch.Tensor,
        photos: torch.Tensor,
        photo_mask: torch.Tensor,
        *,
        need_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        self._validate_inputs(h_full, photos, photo_mask)
        batch_size, max_photos = photo_mask.shape
        valid = photo_mask.any(dim=1)
        if not valid.any():
            logits = h_full.new_zeros((batch_size,))
            weights = h_full.new_zeros((batch_size, max_photos)) if need_weights else None
            return logits, valid, weights

        h_valid = h_full[valid]
        p_valid = photos[valid]
        m_valid = photo_mask[valid]

        # Mask padded/corrupt photo slots before projection so NaNs cannot leak forward or backward.
        p_clean = torch.where(m_valid.unsqueeze(-1), p_valid, torch.zeros_like(p_valid))
        proj = self.photo_projection(p_clean.to(dtype=self.photo_projection.weight.dtype))
        photo_tokens = torch.where(m_valid.unsqueeze(-1), proj, torch.zeros_like(proj))

        query = h_valid.to(dtype=photo_tokens.dtype).unsqueeze(1)
        attn_out, attn_weights = self.cross_attn(
            query,
            photo_tokens,
            photo_tokens,
            key_padding_mask=~m_valid,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        fused = self.norm(query.squeeze(1) + attn_out.squeeze(1))
        valid_logits = self.classifier(fused).squeeze(-1)

        logits = torch.zeros((batch_size,), dtype=valid_logits.dtype, device=h_full.device).masked_scatter(
            valid, valid_logits
        )
        weights = None
        if need_weights and attn_weights is not None:
            valid_weights = attn_weights.squeeze(1)
            weights = torch.zeros(
                (batch_size, max_photos), dtype=valid_weights.dtype, device=h_full.device
            ).masked_scatter(valid.unsqueeze(-1).expand(-1, max_photos), valid_weights)
            weights = torch.where(photo_mask, weights, torch.zeros_like(weights))
        return logits, valid, weights

    def forward(
        self,
        h_full: torch.Tensor,
        photos: torch.Tensor,
        photo_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """以完整过程特征查询照片，返回复检 logits [B] 与有效标记 [B]。"""
        logits, valid, _ = self._attend(h_full, photos, photo_mask, need_weights=False)
        return logits, valid

    def attention_weights(
        self,
        h_full: torch.Tensor,
        photos: torch.Tensor,
        photo_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits [B], valid [B], attention_weights [B,K]) for case inspection."""
        logits, valid, weights = self._attend(h_full, photos, photo_mask, need_weights=True)
        assert weights is not None
        return logits, valid, weights


def _load_table(source: pd.DataFrame | Path | str) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(
            path,
            dtype={
                "weld_id": "string",
                "session_id": "string",
                "cohort_id": "string",
                "model_version": "string",
                "observation": "string",
            },
            encoding="utf-8-sig",
        )
    raise ValueError(f"Unsupported table format for {path}")


def _normalize_stage_row(row: dict[str, Any]) -> dict[str, Any]:
    rule_raw = row.get("rule", row.get("threshold_rule"))
    rule = None if _is_missing(rule_raw) else str(rule_raw).strip()
    score = _as_optional_float(row.get("score"))
    available_raw = _as_optional_bool(row.get("available"))
    available = available_raw if available_raw is not None else (score is not None and rule != "unavailable")
    if rule == "unavailable":
        available = False
    decision = _as_optional_binary(row.get("decision")) if available else None
    threshold = _as_optional_float(row.get("threshold"))
    cutoff_s = _as_optional_float(row.get("cutoff_s"))
    return {
        "present": True,
        "available": bool(available),
        "score": score if available else None,
        "cutoff_s": cutoff_s,
        "rule": rule or ("unavailable" if not available else "threshold"),
        "threshold": threshold,
        "decision": decision,
    }


def _empty_stage() -> dict[str, Any]:
    return {
        "present": False,
        "available": False,
        "score": None,
        "cutoff_s": None,
        "rule": "unavailable",
        "threshold": None,
        "decision": None,
    }


def _resolve_change_from_rows(
    y_binary: int | None,
    full_stage: dict[str, Any],
    post_stage: dict[str, Any],
    post_row: dict[str, Any] | None,
    *,
    has_photos: bool,
) -> tuple[str, str]:
    if not has_photos or not post_stage["present"] or not post_stage["available"]:
        return "post_weld_unavailable", REVIEW_CHANGE_LABELS["post_weld_unavailable"]

    computed = classify_review_change(
        y_binary,
        full_stage["decision"],
        post_stage["decision"],
        full_available=full_stage["available"],
        post_available=post_stage["available"],
    )
    if post_row is not None and not _is_missing(post_row.get("review_change")):
        raw = str(post_row["review_change"]).strip()
        provided_code = _LABEL_TO_CHANGE_CODE.get(raw, raw)
        if provided_code in REVIEW_CHANGE_LABELS:
            if computed[0] in ("unknown_label",) or provided_code == computed[0]:
                return provided_code, REVIEW_CHANGE_LABELS[provided_code]
            raise ValueError(
                f"Inconsistent review_change {raw!r} vs paired decisions ({computed[0]!r})"
            )
    return computed


def _encode_thumbnail(path: Path, max_width: int = 480) -> str | None:
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width:
                ratio = max_width / float(rgb.width)
                rgb = rgb.resize((max_width, max(1, int(round(rgb.height * ratio)))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except (OSError, ValueError) as exc:
        LOG.warning("Failed to encode thumbnail %s: %s", path, exc)
        return None


def _inspect_visual_cache(
    weld_id: str,
    manifest_row: dict[str, Any],
    cache: Path | str | None,
    data_root: Path | str | None,
    early_cutoffs: list[float],
) -> dict[str, Any]:
    raw_paths = _as_list_safe(manifest_row.get("image_paths"))
    resolved_paths: list[Path] = []
    if data_root is not None:
        root = Path(data_root).resolve()
        resolved_paths = [(root / str(p)).resolve() for p in raw_paths]
    else:
        resolved_paths = [Path(str(p)) for p in raw_paths]

    photo_info: dict[str, Any] = {
        "manifest_photo_count": _as_optional_int(manifest_row.get("photo_count")),
        "manifest_paths": [str(p) for p in raw_paths],
        "cache_present": False,
        "cache_verified": False,
        "cached_count": 0,
        "cached_paths": [],
        "issues": [],
        "thumbnails": [],
    }
    video_info: dict[str, Any] = {
        "cache_present": False,
        "total_frames": 0,
        "duration_s": None,
        "early_frame_counts": {},
    }

    if cache is not None:
        cache_dir = Path(cache)
        photo_npz = cache_path(cache_dir, "photo", weld_id)
        if photo_npz.is_file():
            photo_info["cache_present"] = True
            try:
                with np.load(photo_npz, allow_pickle=False) as data:
                    values = np.asarray(data["values"], dtype=np.float32)
                    cached_paths = [str(p) for p in data["image_paths"].tolist()]
                    meta = json.loads(str(data["metadata"].item()))
                photo_info["cached_count"] = int(values.shape[0])
                photo_info["cached_paths"] = cached_paths
                photo_info["issues"] = list(meta.get("issues", []))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                photo_info["issues"].append({"reason": f"cache_read_failed: {exc}"})

        if data_root is not None and resolved_paths:
            verified = read_photo_features({"weld_id": weld_id, "image_paths": resolved_paths}, cache_dir)
            photo_info["cache_verified"] = len(verified) > 0

        video_npz = cache_path(cache_dir, "video", weld_id)
        if video_npz.is_file():
            video_info["cache_present"] = True
            try:
                with np.load(video_npz, allow_pickle=False) as data:
                    end_times = np.asarray(data["end_times_s"], dtype=np.float64)
                video_info["total_frames"] = int(end_times.size)
                video_info["duration_s"] = float(end_times[-1]) if end_times.size else 0.0
                for cutoff in sorted(set(early_cutoffs)):
                    video_info["early_frame_counts"][f"{cutoff:g}"] = int(np.sum(end_times <= cutoff))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                video_info["cache_present"] = False

    display_entries: list[tuple[str, Path]] = [
        (str(raw), path) for raw, path in zip(raw_paths, resolved_paths) if path.is_file()
    ]
    if not display_entries and data_root is not None and photo_info["cached_paths"]:
        root = Path(data_root).resolve()
        display_entries = [
            (rel, (root / rel).resolve())
            for rel in photo_info["cached_paths"]
            if (root / rel).resolve().is_file()
        ]
    for rel, path in display_entries:
        photo_info["thumbnails"].append({"path": rel, "data_uri": _encode_thumbnail(path)})

    if not photo_info["thumbnails"]:
        fallback_paths = photo_info["cached_paths"] or photo_info["manifest_paths"]
        for rel in fallback_paths:
            photo_info["thumbnails"].append({"path": rel, "data_uri": None})

    return {"photo": photo_info, "video": video_info}


def _fmt_score(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _fmt_decision(decision: int | None, available: bool) -> str:
    if not available or decision is None:
        return "不可用"
    return "异常 (1)" if decision == 1 else "正常 (0)"


def _render_html(payload: dict[str, Any]) -> str:
    esc = html.escape
    meta = payload["weld"]
    photo = payload["visual_cache"]["photo"]
    video = payload["visual_cache"]["video"]

    proc_items = []
    for col in PROCESS_COLUMNS:
        val = meta.get(col)
        if val is not None:
            proc_items.append(f"<span class='chip'><b>{esc(col)}</b>: {esc(str(val))}</span>")

    cohort_sections = []
    for cohort in payload["cohorts"]:
        model_cards = []
        for model in cohort["models"]:
            change_code = model["review_change"]
            change_label = model["review_change_label"]
            banner = ""
            if change_code == "post_weld_unavailable":
                banner = (
                    "<div class='banner-warn'>"
                    "复检不可用：当前焊缝无有效焊后照片或复检阶段不可用，已保留完整过程判定。"
                    "</div>"
                )
            rows_html = []
            for stage_key in STAGES:
                st = model["stages"][stage_key]
                score_pct = 0.0 if st["score"] is None else max(0.0, min(100.0, st["score"] * 100.0))
                thresh_pct = None if st["threshold"] is None else max(0.0, min(100.0, st["threshold"] * 100.0))
                cutoff_text = "-" if st["cutoff_s"] is None else f"{st['cutoff_s']:g} s"
                thresh_text = "-" if st["threshold"] is None else f"{st['threshold']:.4f}"
                marker = (
                    f"<span class='thresh-line' style='left:{thresh_pct:.1f}%'></span>"
                    if thresh_pct is not None and st["available"]
                    else ""
                )
                bar = (
                    f"<div class='bar-wrap'><div class='bar-fill' style='width:{score_pct:.1f}%'></div>{marker}</div>"
                    if st["available"] and st["score"] is not None
                    else "<div class='bar-wrap muted'>N/A</div>"
                )
                dec_cls = "dec-unavail" if not st["available"] or st["decision"] is None else (
                    "dec-abn" if st["decision"] == 1 else "dec-norm"
                )
                rows_html.append(
                    "<tr>"
                    f"<td>{esc(STAGE_LABELS[stage_key])} (<code>{esc(stage_key)}</code>)</td>"
                    f"<td>{esc(cutoff_text)}</td>"
                    f"<td>{_fmt_score(st['score'])}{bar}</td>"
                    f"<td><code>{esc(str(st['rule']))}</code> / {esc(thresh_text)}</td>"
                    f"<td><span class='badge {dec_cls}'>{esc(_fmt_decision(st['decision'], st['available']))}</span></td>"
                    "</tr>"
                )
            model_cards.append(
                "<div class='card'>"
                "<div class='card-head'>"
                f"<h3>模型版本：<code>{esc(model['model_version'])}</code></h3>"
                f"<span class='badge change-{esc(change_code)}'>{esc(change_label)} (<code>{esc(change_code)}</code>)</span>"
                "</div>"
                f"{banner}"
                "<table><thead><tr><th>阶段</th><th>观察时刻</th><th>异常分数</th><th>阈值规则 / 阈值</th><th>判定</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
                "</div>"
            )
        cohort_sections.append(
            f"<section><h2>比较集合：<code>{esc(cohort['cohort_id'])}</code></h2>{''.join(model_cards)}</section>"
        )

    gallery_items = []
    for item in photo["thumbnails"]:
        if item["data_uri"]:
            gallery_items.append(
                f"<figure><img src='{item['data_uri']}' alt='{esc(item['path'])}'/><figcaption>{esc(item['path'])}</figcaption></figure>"
            )
        else:
            gallery_items.append(
                f"<figure class='placeholder'><div>无本地图像预览</div><figcaption>{esc(item['path'])}</figcaption></figure>"
            )
    gallery_html = (
        f"<div class='gallery'>{''.join(gallery_items)}</div>"
        if gallery_items
        else "<p class='muted'>该焊缝无有效焊后照片记录。</p>"
    )

    video_summary = (
        f"已加载视频缓存：共 {video['total_frames']} 帧，时长 {video['duration_s']:.2f} s"
        + (
            "，早期时刻帧数：" + ", ".join(f"{k}s -> {v}帧" for k, v in video["early_frame_counts"].items())
            if video["early_frame_counts"]
            else ""
        )
        if video["cache_present"]
        else "未提供或未命中视频缓存"
    )
    photo_summary = (
        f"清单照片数：{photo['manifest_photo_count'] if photo['manifest_photo_count'] is not None else len(photo['manifest_paths'])}"
        f" · 缓存特征数：{photo['cached_count']}"
    )

    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    true_label_text = "未知" if meta["y_binary"] is None else ("异常 (1)" if meta["y_binary"] == 1 else "正常 (0)")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>焊缝复检案例 - {esc(meta['weld_id'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px auto; max-width: 1080px; padding: 0 16px; color: #1f2937; background: #f8fafc; }}
  h1, h2, h3 {{ margin: 0 0 10px 0; }}
  .meta-card, .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .chip {{ background: #f1f5f9; padding: 4px 10px; border-radius: 6px; font-size: 13px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 12px; flex-wrap: wrap; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  .bar-wrap {{ position: relative; height: 8px; background: #e2e8f0; border-radius: 4px; margin-top: 4px; min-width: 120px; }}
  .bar-fill {{ height: 100%; background: #2563eb; border-radius: 4px; }}
  .thresh-line {{ position: absolute; top: -3px; bottom: -3px; width: 2px; background: #dc2626; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .dec-norm {{ background: #dcfce7; color: #166534; }}
  .dec-abn {{ background: #fee2e2; color: #991b1b; }}
  .dec-unavail, .change-post_weld_unavailable, .change-full_unavailable, .change-unknown_label {{ background: #e2e8f0; color: #475569; }}
  .change-corrected_fn, .change-eliminated_fp {{ background: #dcfce7; color: #166534; }}
  .change-introduced_fn, .change-introduced_fp {{ background: #fee2e2; color: #991b1b; }}
  .change-unchanged {{ background: #dbeafe; color: #1e40af; }}
  .banner-warn {{ background: #fef3c7; border: 1px solid #f59e0b; color: #92400e; padding: 8px 12px; border-radius: 6px; margin-bottom: 10px; font-size: 13px; }}
  .gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-top: 10px; }}
  figure {{ margin: 0; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; }}
  figure img {{ width: 100%; height: 140px; object-fit: cover; display: block; }}
  figure.placeholder div {{ height: 100px; display: flex; align-items: center; justify-content: center; background: #f1f5f9; color: #64748b; font-size: 13px; }}
  figcaption {{ padding: 6px 8px; font-size: 12px; color: #475569; word-break: break-all; }}
  .muted {{ color: #64748b; font-size: 13px; }}
</style>
</head>
<body>
  <div class="meta-card">
    <h1>焊缝三阶段与复检案例：<code>{esc(meta['weld_id'])}</code></h1>
    <div class="chips">
      <span class="chip"><b>session_id</b>: {esc(str(meta.get('session_id') or '-'))}</span>
      <span class="chip"><b>category</b>: {esc(str(meta.get('category') or '-'))}</span>
      <span class="chip"><b>真实标签</b>: {esc(true_label_text)}</span>
      <span class="chip"><b>project_split</b>: {esc(str(meta.get('project_split') or '-'))}</span>
      <span class="chip"><b>official_split</b>: {esc(str(meta.get('official_split') or '-'))}</span>
      {''.join(proc_items)}
    </div>
  </div>

  {''.join(cohort_sections)}

  <div class="meta-card">
    <h2>过程视频与焊后照片上下文</h2>
    <p class="muted">{esc(video_summary)}</p>
    <p class="muted">{esc(photo_summary)}</p>
    {gallery_html}
  </div>

  <script id="case-data" type="application/json">{embedded_json}</script>
</body>
</html>
"""


def render_case(
    weld_id: str,
    manifest: pd.DataFrame | Path | str,
    decisions: pd.DataFrame | Path | str,
    cache: Path | str | None,
    output_dir: Path | str,
    *,
    cohort_id: str | None = None,
    data_root: Path | str | None = None,
) -> Path:
    """导出指定焊缝的三阶段分数、阈值和复检变化，返回案例文件路径。"""
    clean_weld_id = _validate_weld_id(weld_id)
    out_dir = Path(output_dir).resolve()
    safe_stem = clean_weld_id.replace("/", "__")
    html_path = (out_dir / f"{safe_stem}.html").resolve()
    json_path = (out_dir / f"{safe_stem}.json").resolve()
    if not html_path.is_relative_to(out_dir) or not json_path.is_relative_to(out_dir):
        raise ValueError(f"Output path escapes output_dir for weld_id={weld_id!r}")

    manifest_df = _load_table(manifest)
    decisions_df = _load_table(decisions)
    if "weld_id" not in manifest_df.columns:
        raise ValueError("manifest must contain a weld_id column")
    if "weld_id" not in decisions_df.columns or "model_version" not in decisions_df.columns or "observation" not in decisions_df.columns:
        raise ValueError("decisions must contain weld_id, model_version, and observation columns")

    manifest_matches = manifest_df.loc[manifest_df["weld_id"].astype(str) == clean_weld_id]
    if manifest_matches.empty:
        raise KeyError(f"weld_id {clean_weld_id!r} not found in manifest")
    if len(manifest_matches) > 1:
        raise ValueError(f"Duplicate weld_id {clean_weld_id!r} in manifest")
    manifest_row = manifest_matches.iloc[0].to_dict()

    selected = decisions_df.loc[decisions_df["weld_id"].astype(str) == clean_weld_id].copy()
    if "cohort_id" in selected.columns:
        selected["_cohort_id"] = selected["cohort_id"].fillna("default").astype(str)
        if cohort_id is not None:
            selected = selected.loc[selected["_cohort_id"] == str(cohort_id)].copy()
    else:
        if cohort_id is not None:
            raise ValueError("cohort_id filter was provided, but decisions has no cohort_id column")
        selected["_cohort_id"] = "default"

    if selected.empty:
        raise ValueError(f"No decision rows found for weld_id={clean_weld_id!r}, cohort_id={cohort_id!r}")

    selected["_model_version"] = selected["model_version"].astype(str)
    selected["_observation"] = selected["observation"].astype(str)
    if selected.duplicated(subset=["_cohort_id", "_model_version", "_observation"]).any():
        raise ValueError(f"Duplicate (cohort_id, model_version, observation) rows for {clean_weld_id!r}")

    manifest_y = _as_optional_binary(manifest_row.get("y_binary"))
    if "y_binary" in selected.columns:
        decision_ys = {_as_optional_binary(v) for v in selected["y_binary"].tolist() if not _is_missing(v)}
        if len(decision_ys) > 1 or (manifest_y is not None and decision_ys and decision_ys != {manifest_y}):
            raise ValueError(f"Conflicting y_binary between manifest and decisions for {clean_weld_id!r}")
        if manifest_y is None and decision_ys:
            manifest_y = next(iter(decision_ys))

    photo_count = _as_optional_int(manifest_row.get("photo_count"))
    manifest_paths = _as_list_safe(manifest_row.get("image_paths"))
    has_photos = (photo_count > 0) if photo_count is not None else bool(manifest_paths)

    early_cutoffs: list[float] = []
    cohorts_payload: list[dict[str, Any]] = []
    for cid, cohort_group in selected.groupby("_cohort_id", sort=True):
        models_payload: list[dict[str, Any]] = []
        for model_ver, model_group in cohort_group.groupby("_model_version", sort=True):
            by_obs = {row["_observation"]: row for row in model_group.to_dict("records")}
            stages = {
                stage: _normalize_stage_row(by_obs[stage]) if stage in by_obs else _empty_stage()
                for stage in STAGES
            }
            if stages["early"]["cutoff_s"] is not None:
                early_cutoffs.append(stages["early"]["cutoff_s"])

            change_code, change_label = _resolve_change_from_rows(
                manifest_y,
                stages["full"],
                stages["post_weld"],
                by_obs.get("post_weld"),
                has_photos=has_photos,
            )
            models_payload.append(
                {
                    "model_version": model_ver,
                    "stages": stages,
                    "review_change": change_code,
                    "review_change_label": change_label,
                }
            )
        cohorts_payload.append({"cohort_id": cid, "models": models_payload})

    visual_cache = _inspect_visual_cache(clean_weld_id, manifest_row, cache, data_root, early_cutoffs)
    weld_meta: dict[str, Any] = {
        "weld_id": clean_weld_id,
        "session_id": None if _is_missing(manifest_row.get("session_id")) else str(manifest_row.get("session_id")),
        "category": None if _is_missing(manifest_row.get("category")) else str(manifest_row.get("category")),
        "quality_label": (
            None if _is_missing(manifest_row.get("quality_label")) else str(manifest_row.get("quality_label"))
        ),
        "y_binary": manifest_y,
        "official_split": (
            None if _is_missing(manifest_row.get("official_split")) else str(manifest_row.get("official_split"))
        ),
        "project_split": (
            None if _is_missing(manifest_row.get("project_split")) else str(manifest_row.get("project_split"))
        ),
    }
    for col in PROCESS_COLUMNS:
        raw = manifest_row.get(col)
        if _is_missing(raw):
            weld_meta[col] = None
        elif col in ("weld_type", "steel_type"):
            weld_meta[col] = str(raw)
        else:
            weld_meta[col] = _as_optional_float(raw)

    payload = {
        "weld": weld_meta,
        "has_photos": has_photos,
        "cohorts": cohorts_payload,
        "visual_cache": visual_cache,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(_render_html(payload), encoding="utf-8")
    return html_path
