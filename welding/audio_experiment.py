"""C 岗独立音频实验。团队清单和 B 分支就绪后应使用团队的时间字段和划分。"""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import time
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audio import _log_mel, _read_audio, audio_features, read_audio


def read_electrical(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        samples = []
        for row in rows:
            whole, _, fractional = row["Time"].strip().partition(".")
            stamp = time.fromisoformat(whole)
            seconds = stamp.hour * 3600 + stamp.minute * 60 + stamp.second
            samples.append(
                (
                    seconds + (float(f"0.{fractional}") if fractional else 0),
                    float(row["Primary Weld Current"]),
                    float(row["Secondary Weld Voltage"]),
                )
            )
    if not samples or not np.isfinite(samples).all():
        raise ValueError("invalid_electrical_samples")
    times, current, voltage = np.asarray(samples).T
    rollovers = np.r_[0, np.cumsum(np.diff(times) < -43200)]
    times = times - times[0] + rollovers * 86400
    if np.any(np.diff(times) < 0):
        raise ValueError("out_of_order_electrical_samples")
    active = np.flatnonzero(current > max(1, current.max() * 0.2))
    if len(active) < 3:
        raise ValueError("missing_electrical_arc")
    arc = slice(active[0], active[-1] + 1)
    return (
        float(times[arc.start]),
        times[arc] - times[arc.start],
        np.column_stack((current, voltage))[arc],
    )


def estimate_audio_bounds(path, electrical_start_s, electrical_duration_s):
    # 只探测电信号起弧附近的局部波形。全程结束由电信号有效时长推算。
    with sf.SoundFile(path) as source:
        sr = source.samplerate
        step = max(1, round(sr * 0.05))
        seek = max(0, int((electrical_start_s - 3.5) * sr) // step * step)
        stop = min(source.frames, int((electrical_start_s + 1.5) * sr))
        if stop - seek < 12 * step:
            raise ValueError("audio_onset_search_uncovered")
        source.seek(seek)
        pcm = source.read(stop - seek, dtype="float32", always_2d=True)
    frames = pcm[: len(pcm) // step * step].reshape(-1, step, pcm.shape[1])
    rms_db = 10 * np.log10(np.maximum(np.mean(frames**2, axis=(1, 2)), 1e-12))
    smoothed = median_filter(rms_db, size=5, mode="nearest")
    indices = np.arange(5, len(smoothed) - 5)
    times = (seek + indices * step) / sr
    gains = np.array(
        [
            np.median(smoothed[i : i + 5]) - np.median(smoothed[i - 5 : i])
            for i in indices
        ]
    )
    candidates = np.flatnonzero(
        (times >= electrical_start_s - 3.0) & (times <= electrical_start_s + 1.0)
    )
    if len(candidates) == 0:
        raise ValueError("audio_onset_search_uncovered")
    best = candidates[np.argmax(gains[candidates])]
    if not np.isfinite(gains[best]) or gains[best] < 8:
        raise ValueError("weak_audio_onset")
    start = float(times[best])
    return start, start + electrical_duration_s, float(gains[best])


def electrical_features(times, values, cutoff):
    if cutoff is not None and times[-1] < cutoff:
        return None
    visible = values if cutoff is None else values[times <= cutoff]
    if len(visible) < 2:
        return None
    return np.concatenate(
        (
            visible.mean(0),
            visible.std(0),
            *np.percentile(visible, [10, 90], axis=0),
            np.abs(np.diff(visible, axis=0)).mean(0),
        )
    )


def extract(row, data_root, cutoff):
    weld_id = row["SUBDIRS"].replace("\\", "/")
    base = data_root / weld_id
    stem = base / base.name
    record = {
        "weld_id": weld_id,
        "session_id": row["DIRECTORY"],
        "category": row["CATEGORY"],
        "y_binary": int(row["CATEGORY"] != "Good"),
        "official_split": row["SPLIT"],
        "project_split": row["project_split"],
        "audio_path": stem.with_suffix(".flac"),
    }
    features = {}
    audio_ok = True
    try:
        info = sf.info(record["audio_path"])
        record.update(sample_rate=info.samplerate, audio_duration_s=info.duration)
    except (OSError, RuntimeError):
        audio_ok = False
        record["alignment_issue"] = "audio_header_unreadable"

    try:
        sensor_start, times, values = read_electrical(stem.with_suffix(".csv"))
        record.update(
            sensor_start_s=sensor_start, sensor_end_s=sensor_start + times[-1]
        )
        for observation, limit in (("early", cutoff), ("full", None)):
            features[observation, "sensor"] = electrical_features(times, values, limit)
        sensor_bounds = sensor_start, times[-1]
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        sensor_bounds = None
        record["sensor_issue"] = str(error)
    if not audio_ok:
        return record, features
    try:
        if "audio_start_s" in row:
            record.update(
                audio_start_s=float(row["audio_start_s"]),
                audio_end_s=float(row["audio_end_s"]),
            )
        elif sensor_bounds is not None:
            start, end, gain = estimate_audio_bounds(
                record["audio_path"], *sensor_bounds
            )
            record.update(audio_start_s=start, audio_end_s=end, onset_gain_db=gain)
        else:
            raise ValueError("missing_electrical_reference")
    except (OSError, RuntimeError, ValueError) as error:
        record["alignment_issue"] = str(error)
        return record, features
    for observation, limit in (("early", cutoff), ("full", None)):
        wave, sr, issue = _read_audio(record, limit)
        vector = audio_features(wave, sr)
        if vector.size:
            features[observation, "audio"] = vector
        else:
            record[f"{observation}_issue"] = issue or "shorter_than_analysis_window"
    return record, features


def assign_splits(rows, seed, split_manifest):
    ids = [row["SUBDIRS"].replace("\\", "/") for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate weld_id in official manifest")
    if split_manifest:
        with split_manifest.open(encoding="utf-8-sig", newline="") as source:
            frozen = list(csv.DictReader(source))
        by_id = {row["weld_id"]: row for row in frozen}
        if len(by_id) != len(frozen):
            raise ValueError("duplicate weld_id in split manifest")
        if unknown := set(by_id).difference(ids):
            raise ValueError(
                f"unknown weld_id in split manifest: {sorted(unknown)[:5]}"
            )
        rows = [row for row in rows if row["SUBDIRS"].replace("\\", "/") in by_id]
        for row in rows:
            reference = by_id[row["SUBDIRS"].replace("\\", "/")]
            row["project_split"] = reference["project_split"].lower()
            if {"audio_start_s", "audio_end_s"} <= reference.keys():
                row.update(
                    audio_start_s=reference["audio_start_s"],
                    audio_end_s=reference["audio_end_s"],
                )
    else:
        category_by_session = {row["DIRECTORY"]: row["CATEGORY"] for row in rows}
        sessions = sorted(category_by_session)
        train, held = train_test_split(
            sessions,
            test_size=0.30,
            random_state=seed,
            stratify=[category_by_session[s] for s in sessions],
        )
        val, test = train_test_split(
            sorted(held),
            test_size=0.5,
            random_state=seed,
            stratify=[category_by_session[s] for s in sorted(held)],
        )
        split_by_session = {
            s: split
            for split, names in (("train", train), ("val", val), ("test", test))
            for s in names
        }
        for row in rows:
            row["project_split"] = split_by_session[row["DIRECTORY"]]
    pairs = {(row["DIRECTORY"], row["project_split"]) for row in rows}
    if len(pairs) != len({session for session, _ in pairs}) or {
        split for _, split in pairs
    } != {"train", "val", "test"}:
        raise ValueError("a session spans splits or a required split is missing")
    return sorted(rows, key=lambda row: row["SUBDIRS"])


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fit_and_score(samples, output, cutoff, max_fpr, seed):
    scores, metrics, models = [], [], {}
    for observation in ("early", "full"):
        for modality in ("audio", "sensor"):
            key = observation, modality
            cohorts = {
                split: [
                    (r, f[key])
                    for r, f in samples
                    if r["project_split"] == split and f.get(key) is not None
                ]
                for split in ("train", "val", "test")
            }
            matrices = {}
            for split, items in cohorts.items():
                y = np.array([r["y_binary"] for r, _ in items])
                if np.unique(y).size != 2:
                    raise ValueError(f"{key} {split} requires both labels")
                matrices[split] = (np.stack([x for _, x in items]), y)

            model = (
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                if modality == "audio"
                else RandomForestClassifier(
                    n_estimators=200, random_state=seed, n_jobs=2
                )
            )
            model.fit(*matrices["train"])
            models[key] = model
            probabilities = {
                split: model.predict_proba(x)[:, list(model.classes_).index(1)]
                for split, (x, _) in matrices.items()
                if split != "train"
            }
            fpr, _, thresholds = roc_curve(
                matrices["val"][1], probabilities["val"], drop_intermediate=False
            )
            threshold = float(thresholds[np.flatnonzero(fpr <= max_fpr)[-1]])
            for split, predicted in probabilities.items():
                y = matrices[split][1]
                decisions = predicted >= threshold
                metrics.append(
                    {
                        "observation": observation,
                        "modality": modality,
                        "split": split,
                        "available": len(y),
                        "ap": float(average_precision_score(y, predicted)),
                        "threshold": threshold if np.isfinite(threshold) else None,
                        "rule": "threshold" if np.isfinite(threshold) else "all_normal",
                        "tp": int(sum(decisions & (y == 1))),
                        "fn": int(sum(~decisions & (y == 1))),
                        "fp": int(sum(decisions & (y == 0))),
                        "tn": int(sum(~decisions & (y == 0))),
                    }
                )
                by_id = {
                    record["weld_id"]: (float(score), int(decision))
                    for (record, _), score, decision in zip(
                        cohorts[split], predicted, decisions
                    )
                }
                for record, _ in samples:
                    if record["project_split"] != split:
                        continue
                    score, decision = by_id.get(record["weld_id"], (None, None))
                    scores.append(
                        dict(
                            record,
                            model_version="v1",
                            observation=observation,
                            modality=modality,
                            score=score,
                            decision=decision,
                            available=score is not None,
                            cutoff_s=cutoff if observation == "early" else None,
                        )
                    )
    joblib.dump(
        {key[0]: model for key, model in models.items() if key[1] == "audio"},
        output / "audio_models.joblib",
    )
    write_csv(
        output / "branch_scores.csv",
        scores,
        [
            "model_version",
            "weld_id",
            "observation",
            "modality",
            "score",
            "available",
            "cutoff_s",
            "project_split",
            "session_id",
            "category",
            "y_binary",
            "decision",
        ],
    )
    write_csv(output / "metrics.csv", metrics, list(metrics[0]))
    return scores


def paired_scores(scores, observation):
    by_weld = {}
    for row in scores:
        if (
            row["available"]
            and row["project_split"] == "test"
            and row["observation"] == observation
        ):
            by_weld.setdefault(row["weld_id"], {})[row["modality"]] = row
    return [pair for pair in by_weld.values() if len(pair) == 2]


def summarize_pairs(pairs):
    labels = [p["audio"]["y_binary"] for p in pairs]
    decisions = Counter(
        f"label_{label}_audio_{p['audio']['decision']}_sensor_{p['sensor']['decision']}"
        for p, label in zip(pairs, labels)
    )
    ap = (
        {
            key: float(
                average_precision_score(labels, [p[key]["score"] for p in pairs])
            )
            for key in ("audio", "sensor")
        }
        if len(set(labels)) == 2
        else {}
    )
    return {
        "welds": len(labels),
        "positives": sum(labels),
        "ap": ap,
        "decisions": decisions,
    }


def render_cases(paired, data_root, output, cutoff):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candidates = [
        pair
        for pair in paired
        if pair["audio"]["decision"] != pair["sensor"]["decision"]
    ]
    chosen = []
    for audio_correct in (True, False):
        for label in (1, 0):
            matching = [
                p
                for p in candidates
                if p["audio"]["y_binary"] == label
                and (p["audio"]["decision"] == label) == audio_correct
            ]
            if not matching:
                continue
            pair = max(
                matching, key=lambda p: abs(p["audio"]["score"] - p["sensor"]["score"])
            )
            row = pair["audio"]
            wave, sr = read_audio(row, cutoff)
            mel, window, hop = _log_mel(wave, sr)
            end_times = (window + np.arange(len(mel)) * hop) / sr
            base = data_root / row["weld_id"]
            _, times, values = read_electrical(base / f"{base.name}.csv")
            visible = times <= cutoff
            fig, axes = plt.subplots(
                3,
                1,
                figsize=(9, 7),
                sharex=True,
                layout="constrained",
                gridspec_kw={"height_ratios": [2, 1, 1]},
            )
            spec = axes[0].pcolormesh(
                end_times,
                np.arange(64),
                mel.T,
                shading="nearest",
                cmap="magma",
                vmin=-23,
                vmax=-3,
            )
            axes[0].set_ylabel("Mel band")
            fig.colorbar(spec, ax=axes.tolist(), label="Log Mel power")
            for ax, signal, name in zip(
                axes[1:], values.T, ("Primary current", "Secondary voltage")
            ):
                ax.plot(times[visible], signal[visible], marker=".", markersize=3)
                ax.set_ylabel(name)
                ax.grid(alpha=0.2)
            axes[-1].set(xlabel="Seconds after estimated arc onset", xlim=(0, cutoff))
            fig.suptitle(
                f"{row['weld_id']}\n{row['category']} | Audio {row['score']:.3f} / "
                f"Electrical {pair['sensor']['score']:.3f}",
                fontsize=10,
            )
            filename = f"case_{len(chosen) + 1}.png"
            fig.savefig(output / filename, dpi=160, bbox_inches="tight")
            plt.close(fig)
            chosen.append(
                {
                    "weld_id": row["weld_id"],
                    "category": row["category"],
                    "y_binary": label,
                    "audio_score": row["score"],
                    "audio_decision": row["decision"],
                    "sensor_score": pair["sensor"]["score"],
                    "sensor_decision": pair["sensor"]["decision"],
                    "figure": filename,
                }
            )
    write_csv(
        output / "cases.csv",
        chosen,
        [
            "weld_id",
            "category",
            "y_binary",
            "audio_score",
            "audio_decision",
            "sensor_score",
            "sensor_decision",
            "figure",
        ],
    )
    return len(candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/audio_c"))
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--cutoff", type=float, default=1.0)
    parser.add_argument("--max-fpr", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (
        not np.isfinite(args.cutoff)
        or args.cutoff <= 0
        or not 0 <= args.max_fpr <= 1
        or args.workers < 1
    ):
        parser.error(
            "cutoff and workers must be positive and max-fpr must be within [0, 1]"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data_root / "manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        rows = assign_splits(
            list(csv.DictReader(source)), args.seed, args.split_manifest
        )
    with ThreadPoolExecutor(args.workers) as pool:
        samples = list(
            pool.map(
                partial(extract, data_root=args.data_root, cutoff=args.cutoff), rows
            )
        )
    fields = [
        "weld_id",
        "session_id",
        "category",
        "y_binary",
        "official_split",
        "project_split",
        "sensor_start_s",
        "sensor_end_s",
        "audio_start_s",
        "audio_end_s",
        "sample_rate",
        "audio_duration_s",
        "onset_gain_db",
        "sensor_issue",
        "alignment_issue",
        "early_issue",
        "full_issue",
    ]
    write_csv(
        args.output / "audio_alignment.csv", (record for record, _ in samples), fields
    )
    scores = fit_and_score(samples, args.output, args.cutoff, args.max_fpr, args.seed)
    pairs = {
        observation: paired_scores(scores, observation)
        for observation in ("early", "full")
    }
    disagreements = render_cases(
        pairs["early"], args.data_root, args.output, args.cutoff
    )
    summary = {
        "t_early_s": args.cutoff,
        "max_fpr": args.max_fpr,
        "split_seed": args.seed,
        "split_manifest": str(args.split_manifest) if args.split_manifest else None,
        "audio": {
            "n_mfcc": 20,
            "n_mels": 64,
            "window_ms": 25,
            "hop_ms": 10,
            "frames_per_segment": 32,
        },
        "welds": Counter(r["project_split"] for r, _ in samples),
        "early_test_disagreements": disagreements,
        "paired_test": {obs: summarize_pairs(group) for obs, group in pairs.items()},
    }
    (args.output / "config.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
