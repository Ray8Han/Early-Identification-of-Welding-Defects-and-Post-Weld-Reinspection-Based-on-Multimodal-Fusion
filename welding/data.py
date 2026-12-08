"""A1 数据清单、文件核验、会话划分与可迁移的样本记录。

过程文件的存在性与解码可用性分别记录。present_unverified 表示文件非空，
available 仍为缺失值，须由 B/C/D 核验后回填。照片在这里实际解码检查。
所有时间初始为未知，须由对应模态负责人标定，不能据此直接确定早期资格。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd
from PIL import Image


LABELS = {
    "Good": ("normal", 0),
    "Burnthrough": ("defective", 1),
    "Crater_Cracks": ("defective", 1),
    "Excessive_Convexity": ("defective", 1),
    "Excessive_Penetration": ("defective", 1),
    "Lack_of_Fusion": ("defective", 1),
    "Overlap": ("defective", 1),
    "Porosity": ("defective", 1),
    "Porosity_w_Excessive_Penetration": ("defective", 1),
    "Spatter": ("defective", 1),
    "Undercut": ("defective", 1),
    "Warping": ("defective", 1),
}
PROCESS_FIELDS = (
    "thickness_mm", "samples", "current_a", "voltage_v", "gas_bar",
    "robot_speed_cpm",
)
PROCESS_EXTENSIONS = {
    "sensor": {".csv"},
    "audio": {".flac", ".wav", ".ogg", ".mp3"},
    "video": {".avi", ".mp4", ".mov", ".mkv"},
}
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
MODALITIES = ("sensor", "audio", "video", "photo")
ISSUE_COLUMNS = ("source_row", "weld_id", "session_id", "modality", "reason", "path", "detail")


def _relative_path(value: str) -> str:
    """统一 / 分隔符，拒绝绝对路径、上级路径和空身份。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Empty relative path: {value!r}")
    value = value.strip().replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or PureWindowsPath(value).drive or ".." in path.parts:
        raise ValueError(f"Expected a relative path inside data_root: {value!r}")
    if not path.parts or any(":" in part for part in path.parts):
        raise ValueError(f"Invalid relative path: {value!r}")
    return path.as_posix()


def _resolve_path(data_root: Path, value: str) -> Path:
    path = (data_root / _relative_path(value)).resolve()
    try:
        path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes data_root: {value!r}") from exc
    return path


def _as_list(value, name: str) -> list:
    """兼容 Parquet 的 ndarray、内存 list 和 CSV 的 JSON 列。"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {name}: {value!r}") from exc
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    if value is None or value is pd.NA or (np.isscalar(value) and pd.isna(value)):
        return []
    raise ValueError(f"Expected a list in {name}, got {type(value).__name__}")


def normalize_label(category: str) -> tuple[str, int]:
    """
    显式映射 12 类，未知或空标签报错，由 build_manifest 补充源行
    将官方类别映射为模型使用的标签。例如 Good 映射为 ("normal", 0)，已知缺陷映射为 ("defective", 1)
    """
    if not isinstance(category, str) or category.strip() not in LABELS:
        raise ValueError(f"Unknown CATEGORY {category!r}; expected one of {list(LABELS)}")
    return LABELS[category.strip()]


def inspect_weld_files(data_root: Path, sample_dir: str) -> dict:
    """核验单条焊缝文件，返回相对路径、照片列表和结构化质量问题。

    检查一条焊缝目录里的传感器、音频、视频和照片，并返回路径、状态和质量问题列表。
    过程文件若缺失、为空或有多个候选，会记录相应问题；
    唯一且非空的过程文件只标为 present_unverified，不代表已经确认能解码。照片则会实际尝试解码，只有解码成功的照片才加入 image_paths。
    各过程模态的起弧与结束时间在这里保持未知。
    """
    data_root = Path(data_root).resolve()
    sample_dir = _relative_path(sample_dir)
    sample = _resolve_path(data_root, sample_dir)
    issues = []
    result = {"image_paths": [], "photo_count": 0, "photo_candidate_count": 0}
    for modality in MODALITIES:
        result.update({
            f"{modality}_present": False,
            f"{modality}_available": False,
            f"{modality}_verified": False,
            f"{modality}_status": "missing",
        })
    for modality in PROCESS_EXTENSIONS:
        result[f"{modality}_path"] = None
        result[f"{modality}_start_s"] = None
        result[f"{modality}_end_s"] = None

    def problem(modality, reason, path, detail=""):
        issues.append({"modality": modality, "reason": reason, "path": path, "detail": detail})

    files = []
    if not sample.is_dir():
        problem("sample", "missing_directory", sample_dir)
    else:
        try:
            files = sorted((p for p in sample.rglob("*") if p.is_file()), key=lambda p: p.as_posix())
        except OSError as exc:
            problem("sample", "scan_failed", sample_dir, str(exc))

    for modality, extensions in PROCESS_EXTENSIONS.items():
        candidates = [p for p in files if p.suffix.lower() in extensions]
        result[f"{modality}_present"] = bool(candidates)
        if not candidates:
            problem(modality, "missing_file", sample_dir)
            continue
        if len(candidates) != 1:
            result[f"{modality}_status"] = "ambiguous"
            for path in candidates:
                problem(modality, "multiple_candidates", path.relative_to(data_root).as_posix())
            continue
        path = candidates[0]
        relative = path.relative_to(data_root).as_posix()
        try:
            _resolve_path(data_root, relative)
            if path.stat().st_size == 0:
                result[f"{modality}_status"] = "empty"
                problem(modality, "empty_file", relative)
                continue
            with path.open("rb") as handle:
                handle.read(1)
        except (OSError, ValueError) as exc:
            result[f"{modality}_status"] = "unreadable"
            problem(modality, "read_failed", relative, str(exc))
            continue
        result[f"{modality}_path"] = relative
        result[f"{modality}_available"] = None
        result[f"{modality}_status"] = "present_unverified"

    photos = [p for p in files if p.suffix.lower() in PHOTO_EXTENSIONS]
    result["photo_candidate_count"] = len(photos)
    result["photo_present"] = bool(photos)
    if not photos:
        problem("photo", "missing_file", sample_dir)
    for path in photos:
        relative = path.relative_to(data_root).as_posix()
        try:
            _resolve_path(data_root, relative)
            if path.stat().st_size == 0:
                problem("photo", "empty_file", relative)
                continue
            with Image.open(path) as image:
                image.load()
            result["image_paths"].append(relative)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            problem("photo", "decode_failed", relative, str(exc))
    result["photo_count"] = len(result["image_paths"])
    result["photo_available"] = result["photo_count"] > 0
    result["photo_verified"] = bool(photos)
    if result["photo_available"]:
        result["photo_status"] = "verified" if result["photo_count"] == len(photos) else "partial"
    elif photos:
        result["photo_status"] = "unreadable"
    result["quality_issues"] = issues
    return result


def build_manifest(data_root: Path) -> pd.DataFrame:
    """读官方 manifest.csv；先校验身份与标签，再逐条检查文件。

    它会保留原始类别和官方划分，建立 weld_id、session_id、二分类标签及工艺字段，并调用 inspect_weld_files 检查对应文件。
    重复焊缝 ID、路径或会话类别冲突等问题会触发错误，而不是静默丢弃数据。
    """
    data_root = Path(data_root).resolve()
    source = data_root / "manifest.csv"
    frame = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"CATEGORY", "DIRECTORY", "SUBDIRS", "SPLIT", "WELD_TYPE", "STEEL_TYPE"}
    required.update(name.upper() for name in PROCESS_FIELDS)
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(frame.columns))}")
    if frame.empty:
        raise ValueError("Official manifest is empty")
    if len({name.lower() for name in frame.columns}) != len(frame.columns):
        raise ValueError("Manifest column names collide after lowercase normalization")

    records, errors = [], []
    for offset, source_record in enumerate(frame.to_dict("records"), start=2):
        record = {key.lower(): value.strip() for key, value in source_record.items()}
        record["source_row"] = offset
        try:
            record["quality_label"], record["y_binary"] = normalize_label(record["category"])
            record["weld_id"] = _relative_path(record["subdirs"])
            record["session_id"] = _relative_path(record["directory"])
            if PurePosixPath(record["weld_id"]).parent.as_posix() != record["session_id"]:
                raise ValueError("DIRECTORY does not match the parent of SUBDIRS")
            _resolve_path(data_root, record["weld_id"])
            for name in PROCESS_FIELDS:
                raw = record[name]
                number = float(raw) if raw else None
                if number is not None and not np.isfinite(number):
                    raise ValueError(f"Invalid numeric {name}={raw!r}")
                record[name] = number
            record["official_split"] = record.pop("split")
        except (ValueError, TypeError) as exc:
            errors.append(f"source_row={offset}, SUBDIRS={record.get('subdirs')!r}: {exc}")
        records.append(record)

    identities = pd.DataFrame(records)
    if "weld_id" in identities:
        # Case-insensitive filesystems must not give one file two identities.
        duplicate = identities["weld_id"].str.casefold().duplicated(keep=False)
        for record in identities.loc[duplicate].to_dict("records"):
            errors.append(f"source_row={record['source_row']}: duplicate SUBDIRS/weld_id {record.get('weld_id')!r}")
    if "session_id" in identities:
        for session_id, group in identities.dropna(subset=["session_id"]).groupby("session_id", sort=True):
            if group["category"].nunique() > 1:
                rows = group["source_row"].tolist()
                errors.append(f"session_id={session_id!r}, source_rows={rows}: conflicting categories in official session")
        session_ids = identities["session_id"].dropna().drop_duplicates()
        collision = session_ids.str.casefold().duplicated(keep=False)
        if collision.any():
            errors.append(f"Conflicting session_id capitalization: {session_ids[collision].tolist()}")
    if errors:
        raise ValueError("Manifest validation failed:\n" + "\n".join(errors))

    for record in records:
        record.update(inspect_weld_files(data_root, record["weld_id"]))
    manifest = pd.DataFrame(records).sort_values("weld_id", kind="stable").reset_index(drop=True)
    for modality in MODALITIES:
        manifest[f"{modality}_available"] = manifest[f"{modality}_available"].astype("boolean")
    for modality in PROCESS_EXTENSIONS:
        for boundary in ("start", "end"):
            manifest[f"{modality}_{boundary}_s"] = manifest[f"{modality}_{boundary}_s"].astype("Float64")
    manifest["project_split"] = pd.Series(pd.NA, index=manifest.index, dtype="string")
    manifest["split_seed"] = pd.Series(pd.NA, index=manifest.index, dtype="Int64")
    return manifest


def assign_session_split(manifest: pd.DataFrame, seed: int) -> pd.DataFrame:
    """整会话分组，尽量贴近焊缝数 70/15/15，同时保持类别覆盖。

    按完整会话分配 train/val/test，避免同一会话的焊缝落入不同集合。
    算法先确保三组都包含正常和缺陷样本，再尝试让焊缝数、二分类数量和细分类别分布接近目标比例；用固定 seed 可复现结果。
    函数返回新表，不直接修改输入清单；如果标签覆盖条件无法满足，会报错。
    """
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    required = {"weld_id", "session_id", "category", "y_binary"}
    if not required.issubset(manifest.columns) or manifest.empty:
        raise ValueError("Splitting requires a nonempty manifest with weld_id/session_id/category/y_binary")
    if manifest[list(required)].isna().any().any() or manifest["weld_id"].duplicated().any():
        raise ValueError("Splitting requires unique weld IDs and nonmissing identity/label fields")
    for row in manifest[["category", "y_binary"]].drop_duplicates().itertuples(index=False):
        if normalize_label(row.category)[1] != row.y_binary:
            raise ValueError(f"Inconsistent category/y_binary: {row}")
    binary = pd.crosstab(manifest["session_id"], manifest["y_binary"]).reindex(columns=[0, 1], fill_value=0)
    if len(binary) < 3 or ((binary > 0).sum(axis=0) < 3).any():
        raise ValueError("Session split infeasible: each class must occur in at least three independent sessions")
    groups = pd.crosstab(manifest["session_id"], manifest["category"]).sort_index().sort_index(axis=1)
    class_counts = groups.to_numpy(dtype=float)
    sizes = class_counts.sum(axis=1)
    binary_counts = binary.reindex(groups.index).to_numpy(dtype=float)
    session_has_class = binary_counts > 0
    features = np.column_stack((sizes, binary_counts, class_counts))
    ratios = np.array([0.70, 0.15, 0.15])
    targets = ratios[:, None] * features.sum(axis=0)
    scale = np.maximum(targets, 1.0)
    weights = np.array([2.0, 1.0, 1.0] + [1.0 / class_counts.shape[1]] * class_counts.shape[1])
    rng = np.random.default_rng(seed)

    def seed_class_coverage():
        """Backtrack over at most six split/class requirements before filling."""
        initial = np.full(len(groups), -1, dtype=int)

        def search(assignment):
            missing = [
                (split, label)
                for split in range(len(SPLITS))
                for label in range(2)
                if not np.any((assignment == split) & session_has_class[:, label])
            ]
            if not missing:
                return assignment
            requirements = []
            for split, label in missing:
                candidates = np.flatnonzero(session_has_class[:, label] & (assignment < 0))
                if not len(candidates):
                    return None
                requirements.append((len(candidates), split, label, candidates))
            fewest = min(item[0] for item in requirements)
            tied = [item for item in requirements if item[0] == fewest]
            _, split, label, candidates = tied[int(rng.integers(len(tied)))]
            candidates = rng.permutation(candidates)
            # Prefer a small session that also satisfies the other missing class.
            candidates = sorted(
                candidates.tolist(),
                key=lambda idx: (-int(session_has_class[idx].sum()), sizes[idx]),
            )
            for index in candidates:
                updated = assignment.copy()
                updated[index] = split
                completed = search(updated)
                if completed is not None:
                    return completed
            return None

        return search(initial)

    best = None
    best_error = float("inf")
    for _ in range(256):
        assignment = seed_class_coverage()
        if assignment is None:
            continue
        totals = np.zeros_like(targets)
        for index, split in enumerate(assignment):
            if split >= 0:
                totals[split] += features[index]
        remaining = np.flatnonzero(assignment < 0)
        order = rng.permutation(remaining)
        order = order[np.argsort(-sizes[order], kind="stable")]
        for index in order:
            before = (((totals - targets) / scale) ** 2 * weights).sum(axis=1)
            after = (((totals + features[index] - targets) / scale) ** 2 * weights).sum(axis=1)
            choice = int(np.argmin(after - before))
            totals[choice] += features[index]
            assignment[index] = choice
        error = float(((((totals - targets) / scale) ** 2) * weights).sum())
        if error < best_error:
            best, best_error = assignment.copy(), error
    if best is None:
        raise ValueError("No valid session split found; reduce split constraints or inspect session/class distribution")
    mapping = {session: SPLITS[split] for session, split in zip(groups.index, best)}
    result = manifest.copy(deep=True)
    result["project_split"] = result["session_id"].map(mapping)
    result["split_seed"] = int(seed)
    return result


def summarize_manifest(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回计数表与逐焊缝问题表，缺失 project_split 统计为 unassigned。

    返回两个 DataFrame：计数汇总表和质量问题明细表。
    汇总表分别按数据划分、原始类别、划分与类别组合统计焊缝数、会话数、正常／缺陷数、照片数和模态状态；时间统计仅使用已知且有效的时长。
    问题明细保留焊缝及其来源行等信息，便于追查。
    """
    frame = manifest.copy()
    frame["project_split"] = frame["project_split"].fillna("unassigned")
    summary = []
    for grouping, keys in (("split", ["project_split"]), ("category", ["category"]), ("split_category", ["project_split", "category"])):
        group_key = keys[0] if len(keys) == 1 else keys
        for key, group in frame.groupby(group_key, sort=True, dropna=False):
            values = (key,) if len(keys) == 1 else key
            row = {"grouping": grouping, "project_split": "all", "category": "all"}
            row.update(dict(zip(keys, values)))
            row.update({
                "n_welds": len(group), "n_sessions": group["session_id"].nunique(),
                "n_normal": int((group["y_binary"] == 0).sum()),
                "n_abnormal": int((group["y_binary"] == 1).sum()),
                "source_count": len(group), "retained_count": len(group), "excluded_count": 0,
                "weld_fraction": len(group) / len(frame),
                "photo_count": int(group["photo_count"].sum()),
            })
            for modality in MODALITIES:
                available = group[f"{modality}_available"].fillna(False).astype(bool)
                present = group[f"{modality}_present"].fillna(False).astype(bool)
                row[f"{modality}_present_count"] = int(present.sum())
                row[f"{modality}_available_count"] = int(available.sum())
                row[f"{modality}_available_rate"] = float(available.sum() / len(group))
                row[f"{modality}_unverified_count"] = int(group[f"{modality}_available"].isna().sum())
            for modality in PROCESS_EXTENSIONS:
                duration = pd.to_numeric(group[f"{modality}_end_s"], errors="coerce") - pd.to_numeric(group[f"{modality}_start_s"], errors="coerce")
                valid_duration = duration[duration >= 0]
                row[f"{modality}_duration_known_count"] = int(valid_duration.notna().sum())
                for statistic in ("min", "median", "max"):
                    row[f"{modality}_duration_{statistic}_s"] = getattr(valid_duration, statistic)()
            summary.append(row)
    issues = []
    for record in frame.to_dict("records"):
        for issue in _as_list(record["quality_issues"], "quality_issues"):
            detail = {column: issue.get(column, "") for column in ISSUE_COLUMNS}
            detail.update({name: record.get(name) for name in ("source_row", "weld_id", "session_id")})
            issues.append(detail)
    return pd.DataFrame(summary), pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def save_manifest(manifest: pd.DataFrame, output_dir: Path) -> None:
    """暂存并读回核验四份产物，再以原子单文件替换发布。

    将已分好数据集的清单写成 manifest.parquet、manifest_clean.csv、split_counts.csv 和 quality_issues.csv。
    写出前会检查焊缝 ID、划分和会话一致性，并暂存后重读，核对标签、划分及照片路径列表是否保留。
    """
    if manifest["weld_id"].duplicated().any():
        raise ValueError("Cannot save a manifest with duplicate weld_id")
    if manifest["project_split"].isna().any() or not manifest["project_split"].isin(SPLITS).all():
        raise ValueError("Assign project_split before saving the frozen manifest")
    if manifest.groupby("session_id")["project_split"].nunique().gt(1).any():
        raise ValueError("Cannot save a manifest with overlapping sessions")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = manifest.copy()
    for name in ("image_paths", "quality_issues"):
        exported[name] = exported[name].map(lambda value: _as_list(value, name))
    csv_frame = exported.copy()
    for name in ("image_paths", "quality_issues"):
        csv_frame[name] = csv_frame[name].map(lambda value: json.dumps(value, ensure_ascii=False))
    counts, issues = summarize_manifest(exported)
    names = ("manifest.parquet", "manifest_clean.csv", "split_counts.csv", "quality_issues.csv")
    with tempfile.TemporaryDirectory(prefix=".manifest-", dir=output_dir) as temporary:
        staging = Path(temporary)
        exported.to_parquet(staging / names[0], index=False, engine="pyarrow")
        csv_frame.to_csv(staging / names[1], index=False, encoding="utf-8-sig")
        counts.to_csv(staging / names[2], index=False, encoding="utf-8-sig")
        issues.to_csv(staging / names[3], index=False, encoding="utf-8-sig")
        parquet_copy = pd.read_parquet(staging / names[0])
        csv_copy = pd.read_csv(staging / names[1], dtype={"weld_id": str, "session_id": str}, keep_default_na=False, encoding="utf-8-sig")
        identity = ["weld_id", "session_id", "category", "quality_label", "y_binary", "official_split", "project_split", "split_seed"]
        expected = exported[identity].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, parquet_copy[identity], check_dtype=False)
        pd.testing.assert_frame_equal(expected, csv_copy[identity], check_dtype=False)
        for copy in (parquet_copy, csv_copy):
            actual = copy["image_paths"].map(lambda value: _as_list(value, "image_paths")).tolist()
            if actual != exported["image_paths"].tolist():
                raise ValueError("Photo path list changed during manifest round trip")
        for name in names:
            os.replace(staging / name, output_dir / name)


def records_for(manifest: pd.DataFrame, split: str, data_root: Path) -> list[dict]:
    """稳定排序后解析路径，换机器只需指定 data_root；保留未知时间。
    
    取出指定划分的焊缝，按 weld_id 稳定排序，并把清单中的相对路径解析为当前数据根目录下的 Path 对象。
    它也会还原照片列表和质量问题列表；缺少的路径、未知的时间仍显式保持为空
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected {SPLITS}")
    if manifest["weld_id"].duplicated().any():
        raise ValueError("Duplicate weld_id in manifest")
    data_root = Path(data_root).resolve()
    selected = manifest.loc[manifest["project_split"] == split].sort_values("weld_id", kind="stable")
    records = []
    for record in selected.to_dict("records"):
        for modality in PROCESS_EXTENSIONS:
            name = f"{modality}_path"
            value = record.get(name)
            record[name] = _resolve_path(data_root, value) if isinstance(value, str) and value else None
            for boundary in ("start", "end"):
                name = f"{modality}_{boundary}_s"
                raw = record.get(name)
                record[name] = None if pd.isna(raw) or raw == "" else float(raw)
        record["image_paths"] = [_resolve_path(data_root, value) for value in _as_list(record.get("image_paths"), "image_paths")]
        record["quality_issues"] = _as_list(record.get("quality_issues"), "quality_issues")
        records.append(record)
    return records
