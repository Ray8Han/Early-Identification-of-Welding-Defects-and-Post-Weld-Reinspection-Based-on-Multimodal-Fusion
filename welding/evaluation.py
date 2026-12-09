"""A2 工艺基线、阈值选择与焊后复检评估。"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd


NUMERIC_PROCESS_FIELDS = (
    "thickness_mm", "samples", "current_a", "voltage_v", "gas_bar", "robot_speed_cpm",
)
CATEGORICAL_PROCESS_FIELDS = ("steel_type", "weld_type")
SCORE_KEY = ("model_version", "weld_id", "observation")
THRESHOLD_KEY = ("model_version", "observation")


def _records_frame(records) -> pd.DataFrame:
    """Convert record dictionaries or a DataFrame to a defensive copy."""
    if isinstance(records, pd.DataFrame):
        return records.copy()
    try:
        rows = list(records)
    except TypeError as exc:
        raise TypeError("records must be a DataFrame or an iterable of mappings") from exc
    if any(not isinstance(row, Mapping) for row in rows):
        raise TypeError("each record must be a mapping")
    return pd.DataFrame.from_records(rows)


def _require_columns(frame: pd.DataFrame, columns, name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError("{} is missing required columns: {}".format(name, missing))


def _require_non_null(frame: pd.DataFrame, columns, name: str) -> None:
    _require_columns(frame, columns, name)
    bad = {column: int(frame[column].isna().sum()) for column in columns if frame[column].isna().any()}
    if bad:
        raise ValueError("{} has null key/label values: {}".format(name, bad))


def _check_unique(frame: pd.DataFrame, columns, name: str) -> None:
    duplicate = frame.duplicated(subset=list(columns), keep=False)
    if duplicate.any():
        examples = frame.loc[duplicate, list(columns)].head(5).to_dict("records")
        raise ValueError("{} contains duplicate key {}: {}".format(name, tuple(columns), examples))


def _binary_labels(values, name="y_binary") -> np.ndarray:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.values.astype(float)).all():
        raise ValueError("{} must contain only binary labels 0 and 1".format(name))
    labels = numeric.values.astype(float)
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("{} must contain only binary labels 0 and 1".format(name))
    return labels.astype(int)


def _availability(values, name="available") -> np.ndarray:
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError("{} must be explicitly true or false".format(name))
    result = []
    for value in series.tolist():
        if isinstance(value, (bool, np.bool_)):
            result.append(bool(value))
        elif isinstance(value, (int, np.integer, float, np.floating)) and value in (0, 1):
            result.append(bool(value))
        else:
            raise ValueError("{} must contain only boolean values".format(name))
    return np.asarray(result, dtype=bool)


def _numeric_scores(values, available, name="score") -> np.ndarray:
    raw = pd.Series(values)
    numeric = pd.to_numeric(raw, errors="coerce")
    if (raw.notnull() & numeric.isnull()).any():
        raise ValueError("{} contains non-numeric values".format(name))
    scores = numeric.values.astype(float)
    required = np.asarray(available, dtype=bool)
    if np.any(required & ~np.isfinite(scores)):
        raise ValueError("available rows must have finite {} values".format(name))
    active_scores = scores[required]
    if np.any((active_scores < 0.0) | (active_scores > 1.0)):
        raise ValueError("available {} values must be in [0, 1]".format(name))
    return scores


def _check_score_table(scores: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(scores, pd.DataFrame):
        raise TypeError("{} must be a pandas DataFrame".format(name))
    _require_non_null(scores, list(SCORE_KEY) + ["y_binary", "available"], name)
    _check_unique(scores, SCORE_KEY, name)
    result = scores.copy()
    result["_available"] = _availability(result["available"], name + ".available")
    result["_y"] = _binary_labels(result["y_binary"], name + ".y_binary")
    result["_score"] = _numeric_scores(result["score"], result["_available"], name + ".score")
    return result


def _process_feature_frame(records, numeric_fields, categorical_fields) -> pd.DataFrame:
    frame = _records_frame(records)
    expected = list(numeric_fields) + list(categorical_fields)
    for column in expected:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[expected].copy()


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
        return bool(missing) if np.isscalar(missing) else False
    except (TypeError, ValueError):
        return False


def _categorical_value(value):
    if _is_missing(value):
        return None
    value = str(value).strip()
    return value if value else None


def _numeric_value(value, field):
    if _is_missing(value):
        return np.nan
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid numeric process field {}={!r}".format(field, value)) from exc
    if not math.isfinite(number):
        raise ValueError("Non-finite numeric process field {}={!r}".format(field, value))
    return number


class _ProcessPreprocessor:
    """Serializable sklearn transformer; statistics/categories are fit on train only."""

    def __init__(self, numeric_fields=NUMERIC_PROCESS_FIELDS, categorical_fields=CATEGORICAL_PROCESS_FIELDS):
        self.numeric_fields = tuple(numeric_fields)
        self.categorical_fields = tuple(categorical_fields)

    def get_params(self, deep=True):
        return {"numeric_fields": self.numeric_fields, "categorical_fields": self.categorical_fields}

    def set_params(self, **params):
        for name, value in params.items():
            if name not in ("numeric_fields", "categorical_fields"):
                raise ValueError("Invalid parameter {!r}".format(name))
            setattr(self, name, tuple(value))
        return self

    def fit(self, records, y=None):
        frame = _process_feature_frame(records, self.numeric_fields, self.categorical_fields)
        self.numeric_medians_ = []
        self.numeric_means_ = []
        self.numeric_scales_ = []
        for field in self.numeric_fields:
            values = np.asarray([_numeric_value(value, field) for value in frame[field].tolist()], dtype=float)
            finite = values[np.isfinite(values)]
            median = float(np.median(finite)) if finite.size else 0.0
            imputed = np.where(np.isfinite(values), values, median)
            mean = float(np.mean(imputed))
            scale = float(np.std(imputed))
            if not math.isfinite(scale) or scale == 0.0:
                scale = 1.0
            self.numeric_medians_.append(median)
            self.numeric_means_.append(mean)
            self.numeric_scales_.append(scale)
        self.categories_ = []
        for field in self.categorical_fields:
            values = [_categorical_value(value) for value in frame[field].tolist()]
            self.categories_.append(tuple(sorted({value for value in values if value is not None})))
        self.is_fitted_ = True
        return self

    def transform(self, records):
        if not getattr(self, "is_fitted_", False):
            raise ValueError("Process preprocessor has not been fitted")
        frame = _process_feature_frame(records, self.numeric_fields, self.categorical_fields)
        columns = []
        for index, field in enumerate(self.numeric_fields):
            values = np.asarray([_numeric_value(value, field) for value in frame[field].tolist()], dtype=float)
            missing = ~np.isfinite(values)
            values[missing] = self.numeric_medians_[index]
            standardized = (values - self.numeric_means_[index]) / self.numeric_scales_[index]
            standardized[missing] = 0.0
            columns.append(standardized)
        for index, field in enumerate(self.categorical_fields):
            values = [_categorical_value(value) for value in frame[field].tolist()]
            for category in self.categories_[index]:
                columns.append(np.asarray([1.0 if value == category else 0.0 for value in values], dtype=float))
        return np.column_stack(columns).astype(float, copy=False) if columns else np.empty((len(frame), 0), dtype=float)

    def fit_transform(self, records, y=None, **fit_params):
        return self.fit(records, y).transform(records)


def fit_process_baseline(train_records):
    """仅用 train 的工艺特征拟合预处理与逻辑回归，返回 sklearn Pipeline。

    使用钢材、焊接类型的训练集 one-hot 类别和工艺数值字段；数值缺失用训练中位数
    填补并用训练均值/标准差标准化。路径、类别标签、ID、会话、切分及模态数据均不入模。
    输入为 records_for(..., "train", ...) 的记录列表或 DataFrame，且须同时有 0/1 标签。
    """
    records = _records_frame(train_records)
    _require_columns(records, ["y_binary"], "train_records")
    if records.empty:
        raise ValueError("train_records must not be empty")
    if "weld_id" in records.columns:
        _check_unique(records, ["weld_id"], "train_records")
    labels = _binary_labels(records["y_binary"], "train_records.y_binary")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("train_records must contain both normal (0) and defective (1) labels")
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
    except ImportError as exc:
        raise ImportError("fit_process_baseline requires scikit-learn") from exc
    pipeline = Pipeline([
        ("preprocess", _ProcessPreprocessor()),
        ("classifier", LogisticRegression(solver="liblinear", max_iter=1000, random_state=0)),
    ])
    pipeline.fit(records, labels)
    return pipeline


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute non-interpolated average precision, grouping tied scores."""
    positives = int(np.sum(labels == 1))
    if positives == 0 or positives == len(labels):
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    true_positives = np.cumsum(sorted_labels == 1)
    false_positives = np.cumsum(sorted_labels == 0)
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(sorted_scores) - 1]
    recalls = true_positives[ends] / float(positives)
    precisions = true_positives[ends] / (true_positives[ends] + false_positives[ends]).astype(float)
    return float(np.sum((recalls - np.r_[0.0, recalls[:-1]]) * precisions))


def select_thresholds(val_scores: pd.DataFrame, max_fpr: float) -> pd.DataFrame:
    """在验证分数上按模型/阶段选最大召回且 FPR 不超标的冻结规则。

    同分样本始终一起判为异常（score >= threshold）。若没有任何正召回阈值满足目标，
    返回显式 all_normal 后备；验证数据缺任一类别或没有可用分数时，规则为 unavailable。
    输出一行一个 (model_version, observation)，供测试集直接复用。
    """
    if not isinstance(max_fpr, (int, float, np.integer, np.floating)) or not math.isfinite(float(max_fpr)):
        raise ValueError("max_fpr must be a finite number in [0, 1]")
    max_fpr = float(max_fpr)
    if not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be in [0, 1]")
    frame = _check_score_table(val_scores, "val_scores")
    rows = []
    for (model_version, observation), group in frame.groupby(list(THRESHOLD_KEY), sort=True):
        valid = group.loc[group["_available"]]
        labels = valid["_y"].values.astype(int)
        values = valid["_score"].values.astype(float)
        n_normal = int(np.sum(labels == 0))
        n_abnormal = int(np.sum(labels == 1))
        row = {
            "model_version": model_version, "observation": observation, "rule": "unavailable",
            "threshold": np.nan, "n_val": int(len(group)), "n_available": int(len(valid)),
            "n_normal": n_normal, "n_abnormal": n_abnormal,
            "validation_fpr": np.nan, "validation_recall": np.nan, "max_fpr": max_fpr,
        }
        if n_normal > 0 and n_abnormal > 0:
            candidates = []
            for threshold in np.unique(values):
                predicted = values >= threshold
                tp = int(np.sum(predicted & (labels == 1)))
                fp = int(np.sum(predicted & (labels == 0)))
                recall = tp / float(n_abnormal)
                fpr = fp / float(n_normal)
                if fpr <= max_fpr:
                    candidates.append((recall, fpr, float(threshold)))
            best_recall = max((candidate[0] for candidate in candidates), default=0.0)
            if best_recall > 0.0:
                best = min(
                    (candidate for candidate in candidates if candidate[0] == best_recall),
                    key=lambda candidate: (candidate[1], -candidate[2]),
                )
                row.update({"rule": "threshold", "threshold": best[2],
                            "validation_fpr": best[1], "validation_recall": best[0]})
            else:
                row.update({"rule": "all_normal", "validation_fpr": 0.0, "validation_recall": 0.0})
        rows.append(row)
    return pd.DataFrame.from_records(rows, columns=[
        "model_version", "observation", "rule", "threshold", "n_val", "n_available",
        "n_normal", "n_abnormal", "validation_fpr", "validation_recall", "max_fpr",
    ])


def _validate_thresholds(thresholds: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(thresholds, pd.DataFrame):
        raise TypeError("thresholds must be a pandas DataFrame")
    _require_non_null(thresholds, list(THRESHOLD_KEY) + ["rule"], "thresholds")
    _check_unique(thresholds, THRESHOLD_KEY, "thresholds")
    result = thresholds.copy()
    allowed = {"threshold", "all_normal", "unavailable"}
    if not result["rule"].isin(allowed).all():
        raise ValueError("thresholds.rule must be threshold, all_normal, or unavailable")
    values = pd.to_numeric(result.get("threshold", pd.Series(np.nan, index=result.index)), errors="coerce")
    threshold_rows = result["rule"] == "threshold"
    if values[threshold_rows].isnull().any():
        raise ValueError("threshold rules require numeric thresholds")
    if (threshold_rows & ((values < 0.0) | (values > 1.0))).any():
        raise ValueError("threshold values must be in [0, 1]")
    result["_threshold"] = values.astype(float)
    return result


def evaluate(scores: pd.DataFrame, thresholds: pd.DataFrame, weld_ids: list[str]):
    """对固定焊缝集合应用已冻结阈值，返回逐焊缝判定与指标表。

    每个模型/阶段必须包含 cohort 的全部 ID；不可用样本也需用 available=False 保留。
    不同模型和阶段不得静默使用不同 ID 集合。AP 与混淆计数只在有效可用样本上计算，
    同时报告覆盖率和 cohort 原始类别数量。
    """
    frame = _check_score_table(scores, "scores")
    frozen = _validate_thresholds(thresholds)
    if isinstance(weld_ids, (str, bytes)):
        raise TypeError("weld_ids must be a sequence of IDs, not a single string")
    cohort = list(weld_ids)
    if not cohort or any(_is_missing(value) for value in cohort):
        raise ValueError("weld_ids must be nonempty and contain no missing IDs")
    cohort = [str(value) for value in cohort]
    if len(set(cohort)) != len(cohort):
        raise ValueError("weld_ids contains duplicate IDs")
    selected = frame.loc[frame["weld_id"].astype(str).isin(cohort)].copy()
    missing = sorted(set(cohort) - set(selected["weld_id"].astype(str)))
    if missing:
        present_ids = set(selected["weld_id"].astype(str))
        grouped = selected.groupby(list(THRESHOLD_KEY), sort=True)
        paired_groups = [
            key for key, group in grouped
            if set(group["weld_id"].astype(str)) == present_ids and len(group) == len(present_ids)
        ]
        if paired_groups and len(paired_groups) < grouped.ngroups:
            raise ValueError("Unpaired cohort for model/observation; missing requested weld_ids: {}".format(missing[:10]))
        raise ValueError("scores are missing requested weld_ids: {}".format(missing[:10]))
    label_counts = selected.groupby("weld_id")["_y"].nunique()
    inconsistent = label_counts[label_counts != 1]
    if len(inconsistent):
        raise ValueError("Conflicting y_binary values for weld_ids: {}".format(inconsistent.index.tolist()[:10]))
    score_groups = {}
    for key, group in selected.groupby(list(THRESHOLD_KEY), sort=True):
        ids = set(group["weld_id"].astype(str).tolist())
        if ids != set(cohort) or len(group) != len(cohort):
            absent, extra = sorted(set(cohort) - ids), sorted(ids - set(cohort))
            raise ValueError("Unpaired cohort for model/observation {}: missing={}, extra={}".format(key, absent[:10], extra[:10]))
        score_groups[key] = group
    threshold_lookup = {(row["model_version"], row["observation"]): row for row in frozen.to_dict("records")}
    decision_frames, metric_rows = [], []
    for key, group in score_groups.items():
        if key not in threshold_lookup:
            raise ValueError("No frozen threshold for model/observation {!r}".format(key))
        threshold_row = threshold_lookup[key]
        rule, threshold = threshold_row["rule"], threshold_row["_threshold"]
        group = group.sort_values("weld_id", kind="mergesort").copy()
        predictions = []
        for available, score in zip(group["_available"].tolist(), group["_score"].tolist()):
            if not available or rule == "unavailable":
                predictions.append(np.nan)
            elif rule == "all_normal":
                predictions.append(0)
            else:
                predictions.append(int(score >= threshold))
        group["rule"], group["threshold"] = rule, threshold
        group["decision"] = pd.Series(predictions, index=group.index, dtype=object)
        group["y_binary"] = group["_y"].values
        public_columns = list(SCORE_KEY) + ["score", "available", "y_binary", "rule", "threshold", "decision"]
        for optional in ("session_id", "cutoff_s", "cohort_id"):
            if optional in group.columns:
                public_columns.append(optional)
        decision_frames.append(group[public_columns])

        valid = group.loc[group["_available"] & group["decision"].notnull()]
        labels = valid["_y"].values.astype(int)
        decisions = np.asarray(valid["decision"].tolist(), dtype=int) if len(valid) else np.asarray([], dtype=int)
        valid_scores = valid["_score"].values.astype(float)
        tp = int(np.sum((labels == 1) & (decisions == 1)))
        fp = int(np.sum((labels == 0) & (decisions == 1)))
        tn = int(np.sum((labels == 0) & (decisions == 0)))
        fn = int(np.sum((labels == 1) & (decisions == 0)))
        n_normal, n_abnormal = int(np.sum(labels == 0)), int(np.sum(labels == 1))
        recall = tp / float(n_abnormal) if n_abnormal else np.nan
        fpr = fp / float(n_normal) if n_normal else np.nan
        ap = _average_precision(labels, valid_scores) if n_normal and n_abnormal else np.nan
        status = "ok" if n_normal and n_abnormal else ("no_available_samples" if not len(valid) else "single_class")
        metric = {
            "model_version": key[0], "observation": key[1], "rule": rule, "threshold": threshold,
            "n_welds": int(len(group)), "n_available": int(len(valid)), "n_unavailable": int(len(group) - len(valid)),
            "cohort_n_normal": int(np.sum(group["_y"].values == 0)),
            "cohort_n_abnormal": int(np.sum(group["_y"].values == 1)),
            "n_normal": n_normal, "n_abnormal": n_abnormal,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": recall, "normal_fpr": fpr, "average_precision": ap,
            "n_sessions": int(valid["session_id"].nunique()) if "session_id" in valid.columns else np.nan,
            "metric_status": status,
        }
        if "cohort_id" in group.columns:
            metric["cohort_id"] = group["cohort_id"].iloc[0]
        metric_rows.append(metric)
    if not decision_frames:
        raise ValueError("No model/observation score rows match the requested cohort")
    return (pd.concat(decision_frames, ignore_index=True).reset_index(drop=True),
            pd.DataFrame.from_records(metric_rows).reset_index(drop=True))


def compare_review(decisions: pd.DataFrame) -> pd.DataFrame:
    """配对 full/post_weld 判定，逐焊缝识别焊后复检带来的错误变化。"""
    if not isinstance(decisions, pd.DataFrame):
        raise TypeError("decisions must be a pandas DataFrame")
    _require_non_null(decisions, ["model_version", "weld_id", "observation", "y_binary"], "decisions")
    selected = decisions.loc[decisions["observation"].isin(["full", "post_weld"])].copy()
    if selected.empty:
        raise ValueError("decisions must contain full and post_weld observations")
    selected["_y"] = _binary_labels(selected["y_binary"], "decisions.y_binary")
    if "cohort_id" in selected.columns:
        pair_key, grouping = ["model_version", "cohort_id", "weld_id", "observation"], ["model_version", "cohort_id"]
    else:
        pair_key, grouping = ["model_version", "weld_id", "observation"], ["model_version"]
    _check_unique(selected, pair_key, "decisions")
    if "decision" not in selected.columns:
        raise ValueError("decisions is missing required columns: ['decision']")
    valid_decisions = []
    for value in selected["decision"].tolist():
        if _is_missing(value):
            valid_decisions.append(np.nan)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("decision must be 0, 1, or missing") from exc
        if number not in (0.0, 1.0):
            raise ValueError("decision must be 0, 1, or missing")
        valid_decisions.append(int(number))
    selected["_decision"] = pd.Series(valid_decisions, index=selected.index, dtype=object)
    output = []
    for group_key, group in selected.groupby(grouping, sort=True):
        full = group.loc[group["observation"] == "full"].copy()
        post = group.loc[group["observation"] == "post_weld"].copy()
        full_ids, post_ids = set(full["weld_id"].astype(str)), set(post["weld_id"].astype(str))
        if full_ids != post_ids:
            raise ValueError("Unpaired full/post_weld IDs for {}: full_only={}, post_weld_only={}".format(
                group_key, sorted(full_ids - post_ids)[:10], sorted(post_ids - full_ids)[:10]))
        if not full_ids:
            raise ValueError("Both full and post_weld rows are required for {}".format(group_key))
        joined = full.merge(post, on="weld_id", how="inner", suffixes=("_full", "_post_weld"), validate="one_to_one")
        if (joined["_y_full"].values != joined["_y_post_weld"].values).any():
            raise ValueError("Conflicting labels between full and post_weld for {}".format(group_key))
        for row in joined.sort_values("weld_id", kind="mergesort").to_dict("records"):
            label, full_decision, post_decision = int(row["_y_full"]), row["_decision_full"], row["_decision_post_weld"]
            if _is_missing(full_decision) or _is_missing(post_decision):
                change = "unavailable"
            elif full_decision == post_decision:
                change = "unchanged"
            elif label == 1 and full_decision == 0 and post_decision == 1:
                change = "corrected_miss"
            elif label == 0 and full_decision == 1 and post_decision == 0:
                change = "eliminated_false_alarm"
            elif label == 1 and full_decision == 1 and post_decision == 0:
                change = "new_miss"
            else:
                change = "new_false_alarm"
            result = {"model_version": row["model_version_full"], "weld_id": row["weld_id"],
                      "y_binary": label, "full_decision": full_decision,
                      "post_weld_decision": post_decision, "change": change}
            if "cohort_id_full" in row:
                result["cohort_id"] = row["cohort_id_full"]
            if "session_id_full" in row:
                result["session_id"] = row["session_id_full"]
            output.append(result)
    columns = ["model_version"]
    if "cohort_id" in selected.columns:
        columns.append("cohort_id")
    columns.append("weld_id")
    if "session_id" in selected.columns:
        columns.append("session_id")
    columns += ["y_binary", "full_decision", "post_weld_decision", "change"]
    return pd.DataFrame.from_records(output, columns=columns)
