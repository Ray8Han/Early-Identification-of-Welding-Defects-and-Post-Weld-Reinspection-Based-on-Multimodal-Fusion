"""D: frozen RGB features, timestamped visual caches and V1/V2 video interfaces.

A version directory is configured once by initialize_cache; runtime readers never
write caches. Unknown arc alignment is never silently replaced by zero.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import zipfile
from pathlib import Path, PurePosixPath
from itertools import islice

import numpy as np
import torch
from PIL import Image
from torch import nn

LOG = logging.getLogger(__name__)
WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"
PREPROCESS = "torchvision-imagenet1k-v1-rgb"
SCHEMA = 1


def load_backbone(device="cpu", weights_dir=None):
    """Create the shared frozen ResNet-18 (downloads weights if not cached)."""
    from torchvision.models import ResNet18_Weights, resnet18
    if weights_dir is not None:
        torch.hub.set_dir(str(Path(weights_dir).resolve()))
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model.visual_preprocess = weights.transforms()
    model.visual_weights = WEIGHTS
    model.visual_preprocess_version = PREPROCESS
    model.requires_grad_(False).eval().to(device).to(memory_format=torch.channels_last)
    return model


def encode_images(rgb_images, backbone, *, batch_size=32):
    """Encode RGB images to float32 [K,512] with bounded preprocessing batches.

    The original two-argument API is preserved. Image iterators are consumed in
    order; official weight-matched preprocessing is independent for each image.
    """
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    iterator = iter(rgb_images)
    images = list(islice(iterator, batch_size))
    if not images:
        return np.empty((0, 512), dtype=np.float32)
    if not hasattr(backbone, "visual_preprocess"):
        raise ValueError("Use load_backbone(), or attach its weight-matched visual_preprocess")
    device = next(backbone.parameters()).device
    backbone.requires_grad_(False).eval()
    batches = []
    with torch.inference_mode():
        while images:
            tensors = []
            for image in images:
                if not isinstance(image, Image.Image):
                    image = np.asarray(image)
                    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError("Expected uint8 HWC RGB images")
                    image = Image.fromarray(image)
                tensors.append(backbone.visual_preprocess(image.convert("RGB")))
            inputs = torch.stack(tensors).to(
                device=device, memory_format=torch.channels_last
            )
            result = backbone(inputs).detach().cpu().numpy().astype(np.float32)
            if result.shape != (len(images), 512) or not np.isfinite(result).all():
                raise ValueError("Backbone must return finite [K,512] features")
            batches.append(result)
            del inputs, tensors
            images = list(islice(iterator, batch_size))
    return batches[0] if len(batches) == 1 else np.concatenate(batches, axis=0)




def mean_features(values):
    """V1 aggregation. Empty input must be excluded by caller, not imputed."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 512 or not len(values):
        raise ValueError("mean_features requires nonempty [N,512]")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite visual features")
    return values.mean(axis=0, dtype=np.float32)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def initialize_cache(cache, *, fps=4.0, data_snapshot, alignment_version):
    """Create immutable version configuration, before any extraction."""
    cache = Path(cache)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    cfg = dict(schema=SCHEMA, fps=float(fps), weights=WEIGHTS,
               preprocess_version=PREPROCESS, data_snapshot=str(data_snapshot),
               alignment_version=str(alignment_version), timestamp_source="decoded_pts_seconds",
               sampling="first_frame_at_or_after_each_grid_point")
    path = cache / "config.json"
    if path.exists():
        if _json(path) != cfg:
            raise ValueError("Cache version is immutable; choose a new cache_version")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def cache_path(cache, modality, weld_id):
    """Preserve '/' within weld_id while rejecting traversal and absolute paths."""
    key = PurePosixPath(str(weld_id))
    if (modality not in ("video", "photo") or key.is_absolute()
            or not key.parts or any(p in ("..", ".") or ":" in p or "\\" in p for p in key.parts)):
        raise ValueError("Unsafe cache key")
    return Path(cache).joinpath(modality, *key.parts[:-1], key.parts[-1] + ".npz")


def _fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _source_matches(path, expected, digest):
    """Permit root relocation/mtime changes only when bytes still match."""
    current = _fingerprint(path)
    # Timestamps can survive copying or replacement; only the digest proves
    # that a same-sized source still contains the bytes used for extraction.
    return current["size"] == expected["size"] and _sha256(path) == digest


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bounds(record):
    if str(record.get("video_alignment_status", "")).startswith(("pending", "candidate", "unverified")):
        raise ValueError("video_alignment_not_verified")
    start, end = record.get("video_start_s"), record.get("video_end_s")
    if start is None or end is None:
        raise ValueError("video_alignment_unknown")
    start, end = float(start), float(end)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("video_alignment_invalid")
    return start, end


def _write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _check_backbone(backbone, cfg):
    if (getattr(backbone, "visual_weights", None) != cfg["weights"]
            or getattr(backbone, "visual_preprocess_version", None) != cfg["preprocess_version"]):
        raise ValueError("Backbone weights/preprocess do not match cache configuration")


def prepare_video_cache(record, cache, backbone, *, batch_size=32):
    """Explicit offline writer. Decode actual PTS, never synthesize index/fps time.

    Missing arc boundaries may be cached for inspection, but readers reject them.
    Such provisional caches use file time and must have a separate version.
    """
    import av
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    cfg = _json(Path(cache) / "config.json")
    _check_backbone(backbone, cfg)
    source = Path(record["video_path"])
    before = _fingerprint(source)
    if record.get("video_start_s") is None or record.get("video_end_s") is None:
        start, end, aligned = 0.0, float("inf"), False
    else:
        start, end = _bounds(record)
        aligned = True
    features, times, pending = [], [], []
    last_pts, first_pts, coverage_end, count, next_grid = None, None, None, 0, 0
    min_delta, max_delta = float("inf"), 0.0
    def flush():
        if pending:
            features.append(encode_images(pending, backbone))
            pending.clear()
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        time_base = str(stream.time_base)
        nominal_rate = str(stream.average_rate)
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("missing_frame_pts")
            pts = float(frame.pts * frame.time_base)
            if not math.isfinite(pts) or (last_pts is not None and pts <= last_pts):
                raise ValueError("nonmonotonic_frame_pts")
            if last_pts is not None:
                min_delta = min(min_delta, pts-last_pts)
                max_delta = max(max_delta, pts-last_pts)
            if first_pts is None:
                first_pts = pts
            last_pts = pts
            duration = float((frame.duration or 0) * frame.time_base)
            coverage_end = pts + duration
            count += 1
            if pts < start or pts > end:
                continue
            relative = pts - start
            if relative >= next_grid / cfg["fps"]:
                pending.append(frame.to_image().convert("RGB"))
                times.append(relative)
                next_grid = math.floor(relative * cfg["fps"]) + 1
                if len(pending) >= batch_size:
                    flush()
        flush()
    if last_pts is None:
        raise ValueError("empty_video")
    if _fingerprint(source) != before:
        raise ValueError("source_changed_during_extraction")
    # No extrapolation from nominal fps: duration must come from decoded frames.
    if aligned and first_pts > start:
        raise ValueError("video_does_not_cover_declared_start")
    if aligned and coverage_end < end:
        raise ValueError("video_does_not_cover_declared_end")
    metadata = dict(config=cfg, weld_id=str(record["weld_id"]),
                    source_id=str(record.get("video_source_id", source.name)),
                    source_fingerprint=before, source_sha256=_sha256(source),
                    video_start_s=start if aligned else None,
                    video_end_s=end if aligned else None,
                    alignment_status="verified_record" if aligned else "pending",
                    timestamp_axis="relative_to_arc" if aligned else "file_seconds",
                    decoded_frames=count, first_pts_s=first_pts, last_pts_s=last_pts, coverage_end_s=coverage_end,
                    min_frame_interval_s=min_delta if count>1 else None,
                    max_frame_interval_s=max_delta if count>1 else None,
                    time_base=time_base, nominal_rate=nominal_rate)
    path = cache_path(cache, "video", record["weld_id"])
    _write_npz(path, values=np.concatenate(features) if features else np.empty((0,512), np.float32),
               end_times_s=np.asarray(times, dtype=np.float32),
               exact_times_s=np.asarray(times, dtype=np.float64),
               metadata=np.asarray(json.dumps(metadata)))
    return metadata


def _empty(record, reason):
    LOG.warning("video unavailable weld_id=%s reason=%s", record.get("weld_id"), reason)
    return np.empty((0, 512), np.float32), np.empty((0,), np.float32)


def read_video_features(record, cutoff_s, cache):
    """Read-only runtime API. Invalid/missing/uncovered input returns empty arrays.

    Availability is len(values)>0; diagnostics are logged with weld_id.
    Cache directory is the absolute cache/vision/<cache_version> directory.
    """
    if cutoff_s is not None and (not math.isfinite(float(cutoff_s)) or cutoff_s < 0):
        raise ValueError("cutoff_s must be finite and nonnegative, or None")
    try:
        start, end = _bounds(record)
        duration = end - start
        if cutoff_s is not None and cutoff_s > duration:
            # Allow only arithmetic roundoff in the declared coverage check.
            # Actual frame selection below still uses a strict cutoff.
            tolerance = 4 * max(math.ulp(start), math.ulp(end), math.ulp(float(cutoff_s)))
            if not math.isclose(float(cutoff_s), duration, rel_tol=0.0, abs_tol=tolerance):
                return _empty(record, "cutoff_not_covered")
        source = record.get("video_path")
        if source is None or not Path(source).is_file():
            return _empty(record, "source_missing")
        cfg = _json(Path(cache) / "config.json")
        with np.load(cache_path(cache, "video", record["weld_id"]), allow_pickle=False) as data:
            values = np.array(data["values"], dtype=np.float32)
            times = np.array(data["end_times_s"], dtype=np.float32)
            exact = np.array(data["exact_times_s"], dtype=np.float64)
            meta = json.loads(str(data["metadata"].item()))
        if (meta["config"] != cfg or meta["weld_id"] != str(record["weld_id"])
                or (record.get("video_source_id") is not None
                    and meta["source_id"] != str(record["video_source_id"]))
                or not _source_matches(source, meta["source_fingerprint"], meta["source_sha256"])
                or meta["video_start_s"] != start or meta["video_end_s"] != end
                or meta["timestamp_axis"] != "relative_to_arc"
                or meta["coverage_end_s"] < end):
            return _empty(record, "stale_or_unaligned_cache")
        if (times.ndim != 1 or values.shape != (len(times), 512)
                or exact.shape != times.shape or not np.isfinite(exact).all()
                or not np.array_equal(exact.astype(np.float32), times)
                or not np.isfinite(values).all() or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)):
            return _empty(record, "invalid_cache_arrays")
        # float64 comparison prevents a rounded cutoff from including a future frame.
        selected = (exact >= 0) & (exact <= end-start)
        if cutoff_s is not None:
            selected &= exact <= float(cutoff_s)
        return values[selected], times[selected]
    except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, zipfile.BadZipFile) as error:
        return _empty(record, str(error))


def prepare_photo_cache(record, cache, backbone, data_root):
    """D shared writer for E: preserves successfully decoded photo/path order."""
    cfg = _json(Path(cache) / "config.json")
    _check_backbone(backbone, cfg)
    images, paths, sources, issues = [], [], [], []
    inputs = []
    for source in record.get("image_paths", []):
        source = Path(source)
        inputs.append(dict(path=source.resolve().relative_to(Path(data_root).resolve()).as_posix(),
                           fingerprint=_fingerprint(source) if source.is_file() else None,
                           sha256=_sha256(source) if source.is_file() else None))
        try:
            relative = source.resolve().relative_to(Path(data_root).resolve()).as_posix()
            with Image.open(source) as image:
                images.append(image.convert("RGB").copy())
            paths.append(relative)
            sources.append(dict(path=relative, **_fingerprint(source), sha256=_sha256(source)))
        except (OSError, ValueError) as error:
            issues.append(dict(path=str(source), reason=str(error)))
    metadata = dict(config=cfg, weld_id=str(record["weld_id"]), sources=sources, issues=issues, inputs=inputs)
    _write_npz(cache_path(cache, "photo", record["weld_id"]),
               values=encode_images(images, backbone),
               image_paths=np.asarray(paths, dtype=str),
               metadata=np.asarray(json.dumps(metadata)))
    return metadata


def read_photo_cache(record, cache):
    """Read-only D helper for E; return [K,512] and matching relative paths."""
    try:
        cfg = _json(Path(cache) / "config.json")
        with np.load(cache_path(cache, "photo", record["weld_id"]), allow_pickle=False) as data:
            values = np.array(data["values"], dtype=np.float32)
            paths = np.array(data["image_paths"], dtype=str)
            meta = json.loads(str(data["metadata"].item()))
        if (meta["config"] != cfg or meta["weld_id"] != str(record["weld_id"])
                or paths.ndim != 1 or values.shape != (len(paths), 512)
                or not np.isfinite(values).all()
                or [r["path"] for r in meta["sources"]] != list(paths)):
            raise ValueError("invalid_photo_cache")
        inputs = list(record.get("image_paths", []))
        original_inputs = meta.get("inputs", meta["sources"])
        if len(original_inputs) != len(inputs):
            raise ValueError("photo_input_list_changed")
        valid_source_paths = {item["path"] for item in meta["sources"]}
        for expected_input, actual in zip(original_inputs, inputs):
            if not Path(actual).as_posix().endswith("/" + expected_input["path"]):
                raise ValueError("photo_input_order_changed")
            if "fingerprint" in expected_input and expected_input["fingerprint"] is None and Path(actual).exists():
                raise ValueError("previously_missing_photo_now_exists")
            if (expected_input["path"] not in valid_source_paths
                    and expected_input.get("fingerprint") is not None
                    and (not Path(actual).is_file()
                         or expected_input.get("sha256") is None
                         or not _source_matches(actual, expected_input["fingerprint"], expected_input["sha256"]))):
                raise ValueError("previously_failed_photo_changed")
        for relative, expected in zip(paths, meta["sources"]):
            candidates = [Path(p) for p in inputs
                          if Path(p).as_posix().endswith("/" + relative)]
            if len(candidates) != 1 or not _source_matches(
                    candidates[0], {k: expected[k] for k in ("size", "mtime_ns")}, expected["sha256"]):
                raise ValueError("photo_source_missing_or_changed")
        return values, paths
    except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, zipfile.BadZipFile) as error:
        LOG.warning("photo unavailable weld_id=%s reason=%s", record.get("weld_id"), error)
        return np.empty((0, 512), np.float32), np.empty((0,), dtype=str)


def cache_is_current(record, cache, modality, data_root=None):
    """Offline resume check; verifies configuration, bounds and source bytes."""
    try:
        with np.load(cache_path(cache, modality, record["weld_id"]), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"].item()))
            values = data["values"]
            if values.ndim != 2 or values.shape[1] != 512 or not np.isfinite(values).all():
                return False
            if meta["config"] != _json(Path(cache) / "config.json") or meta["weld_id"] != str(record["weld_id"]):
                return False
            if modality == "video":
                if (record.get("video_source_id") is not None
                        and meta.get("source_id") != str(record["video_source_id"])):
                    return False
                expected = (record.get("video_start_s"), record.get("video_end_s"))
                if (meta["video_start_s"], meta["video_end_s"]) != expected:
                    return False
                times = data["end_times_s"]
                exact = data["exact_times_s"]
                if exact.shape != times.shape or not np.isfinite(exact).all() or not np.array_equal(exact.astype(np.float32), times):
                    return False
                if times.shape != (len(values),) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
                    return False
                return _source_matches(record["video_path"], meta["source_fingerprint"], meta["source_sha256"])
            if data_root is None:
                return False
            inputs = [dict(path=Path(p).resolve().relative_to(Path(data_root).resolve()).as_posix(),
                           fingerprint=_fingerprint(p) if Path(p).is_file() else None,
                           sha256=_sha256(p) if Path(p).is_file() else None)
                      for p in record.get("image_paths", [])]
            if inputs != meta.get("inputs"):
                return False
            values, paths = read_photo_cache(record, cache)
            return len(values) == len(meta["sources"])
    except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def reuse_photo_cache(record, source_cache, target_cache, data_root):
    """Offline writer: reuse frozen features only after source/version checks.

    Alignment/split versions may change; visual weights and preprocessing may not.
    Returns metadata on success, None if extraction is required.
    """
    try:
        source_cfg = _json(Path(source_cache) / "config.json")
        target_cfg = _json(Path(target_cache) / "config.json")
        for field in ("weights", "preprocess_version", "schema"):
            if source_cfg[field] != target_cfg[field]:
                return None
        values, paths = read_photo_cache(record, source_cache)
        with np.load(cache_path(source_cache,"photo",record["weld_id"]),allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"].item()))
        if meta["config"] != source_cfg or meta["weld_id"] != str(record["weld_id"]):
            return None
        if len(values) != len(meta["sources"]):
            return None
        # read_photo_cache returns empty on failure: distinguish an actual empty set.
        if not len(values) and record.get("image_paths"):
            return None
        previous = dict(cache_version=Path(source_cache).name,config=meta["config"])
        meta["config"] = target_cfg
        meta["reused_from"] = previous
        meta["inputs"] = [dict(path=Path(p).resolve().relative_to(Path(data_root).resolve()).as_posix(),
                              fingerprint=_fingerprint(p) if Path(p).is_file() else None,
                              sha256=_sha256(p) if Path(p).is_file() else None)
                          for p in record.get("image_paths",[])]
        for item in meta["sources"]:
            match = next(Path(p) for p in record["image_paths"]
                         if Path(p).as_posix().endswith("/"+item["path"]))
            item.update(_fingerprint(match))
        _write_npz(cache_path(target_cache,"photo",record["weld_id"]),
                   values=values,image_paths=paths,metadata=np.asarray(json.dumps(meta)))
        return meta
    except (OSError, ValueError, TypeError, IndexError, KeyError, StopIteration, EOFError, zipfile.BadZipFile):
        return None



class VideoEncoder(nn.Module):
    """V2 trainable projection; True means valid. No temporal mixing."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(512, 128)

    def forward(self, stream):
        """Return (tokens[B,N,128], original times, original valid_mask)."""
        values, end_times_s, valid_mask = stream
        if (values.ndim != 3 or values.shape[-1] != 512
                or end_times_s.shape != values.shape[:2]
                or valid_mask.shape != values.shape[:2] or valid_mask.dtype != torch.bool):
            raise ValueError("Expected [B,N,512], [B,N], bool [B,N]")
        if values.device != end_times_s.device or values.device != valid_mask.device:
            raise ValueError("Video features, times and valid_mask must be on the same device")
        clean = values.masked_fill(~valid_mask.unsqueeze(-1), 0)
        tokens = self.projection(clean).masked_fill(~valid_mask.unsqueeze(-1), 0)
        return tokens, end_times_s, valid_mask
