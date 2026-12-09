import json
import os
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from welding.review import (
    REVIEW_CHANGE_LABELS,
    ReviewHead,
    classify_review_change,
    prepare_photo_features,
    read_photo_features,
    render_case,
)
from welding.vision import (
    PREPROCESS,
    WEIGHTS,
    cache_path,
    encode_images,
    initialize_cache,
    prepare_photo_cache,
    prepare_video_cache,
)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.visual_preprocess = lambda im: torch.tensor(np.asarray(im).copy()).permute(2, 0, 1).float()
        self.visual_weights = WEIGHTS
        self.visual_preprocess_version = PREPROCESS

    def forward(self, x):
        return x.mean((1, 2, 3))[:, None].expand(-1, 512) + self.anchor


def _write_test_video(path: Path) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=4)
        stream.width = 32
        stream.height = 32
        stream.pix_fmt = "bgr0"
        for idx in range(8):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), 20 + idx * 10, dtype=np.uint8), format="rgb24"
            )
            frame.pts = idx
            frame.time_base = Fraction(1, 4)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _make_manifest(
    weld_id: str = "s1/w1",
    *,
    y_binary: int = 1,
    category: str = "Porosity",
    photo_count: int = 2,
    image_paths: list[str] | None = None,
) -> pd.DataFrame:
    if image_paths is None:
        image_paths = [f"{weld_id}/images/p{i}.jpg" for i in range(photo_count)]
    return pd.DataFrame(
        [
            {
                "weld_id": weld_id,
                "session_id": weld_id.split("/")[0],
                "category": category,
                "quality_label": "normal" if y_binary == 0 else "defective",
                "y_binary": y_binary,
                "official_split": "test",
                "project_split": "test",
                "photo_count": photo_count,
                "image_paths": image_paths,
                "weld_type": "butt",
                "steel_type": "Fe410",
                "thickness_mm": 3.0,
                "samples": 100.0,
                "current_a": 150.0,
                "voltage_v": 20.5,
                "gas_bar": 1.2,
                "robot_speed_cpm": 30.0,
            }
        ]
    )


def _make_decisions(
    weld_id: str,
    y_binary: int,
    specs: list[tuple[str, str, str, float | None, bool, float | None, str, float | None, int | None]],
) -> pd.DataFrame:
    rows = []
    for cohort_id, model_version, obs, score, avail, cutoff, rule, thresh, dec in specs:
        rows.append(
            {
                "cohort_id": cohort_id,
                "model_version": model_version,
                "weld_id": weld_id,
                "observation": obs,
                "y_binary": y_binary,
                "score": score,
                "available": avail,
                "cutoff_s": cutoff,
                "rule": rule,
                "threshold": thresh,
                "decision": dec,
            }
        )
    return pd.DataFrame(rows)


def test_read_photo_features_roundtrip_and_zero_photos(tmp_path):
    cache = tmp_path / "cache"
    initialize_cache(cache, data_snapshot="test", alignment_version="test")
    backbone = TinyBackbone()

    p1 = tmp_path / "p1.jpg"
    p2 = tmp_path / "p2.jpg"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(p1)
    Image.new("RGB", (32, 32), (40, 60, 80)).save(p2)

    multi = {"weld_id": "s/multi", "image_paths": [p1, p2]}
    single = {"weld_id": "s/single", "image_paths": [p1]}
    prepare_photo_cache(multi, cache, backbone, tmp_path)
    prepare_photo_cache(single, cache, backbone, tmp_path)

    multi_feats = read_photo_features(multi, cache)
    single_feats = read_photo_features(single, cache)
    expected_multi = encode_images([Image.open(p1), Image.open(p2)], backbone)
    assert multi_feats.shape == (2, 512) and multi_feats.dtype == np.float32
    assert single_feats.shape == (1, 512) and single_feats.dtype == np.float32
    np.testing.assert_allclose(multi_feats, expected_multi, atol=2.0)
    np.testing.assert_allclose(single_feats, expected_multi[:1], atol=2.0)

    for empty_record in (
        {"weld_id": "s/empty1", "image_paths": []},
        {"weld_id": "s/empty2", "image_paths": None},
        {"weld_id": "s/empty3"},
        {"weld_id": "s/empty4", "image_paths": "[]"},
    ):
        feats = read_photo_features(empty_record, cache)
        assert feats.shape == (0, 512) and feats.dtype == np.float32
        assert not cache_path(cache, "photo", empty_record["weld_id"]).exists()


def test_read_photo_features_failures_are_readonly_and_empty(tmp_path):
    cache = tmp_path / "cache"
    initialize_cache(cache, data_snapshot="test", alignment_version="test")
    backbone = TinyBackbone()

    photo = tmp_path / "a.bmp"
    Image.new("RGB", (32, 32), (15, 25, 35)).save(photo)
    record = {"weld_id": "s/w", "image_paths": [photo]}

    # Cache does not exist yet
    missing_res = read_photo_features(record, cache)
    assert missing_res.shape == (0, 512) and missing_res.dtype == np.float32
    assert not cache_path(cache, "photo", "s/w").exists()
    assert read_photo_features(record, None).shape == (0, 512)

    # Populate, then test modified file bytes with preserved stat
    prepare_photo_cache(record, cache, backbone, tmp_path)
    assert read_photo_features(record, cache).shape == (1, 512)

    stat = photo.stat()
    Image.new("RGB", (32, 32), (90, 90, 90)).save(photo)
    os.utime(photo, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert read_photo_features(record, cache).shape == (0, 512)

    # Corrupt cache file directly
    npz_file = cache_path(cache, "photo", "s/w")
    npz_file.write_bytes(b"corrupted")
    assert read_photo_features(record, cache).shape == (0, 512)


def test_prepare_photo_features_batch_and_skip_current(tmp_path):
    cache = tmp_path / "cache"
    initialize_cache(cache, data_snapshot="test", alignment_version="test")
    backbone = TinyBackbone()

    good = tmp_path / "good.jpg"
    bad = tmp_path / "bad.jpg"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(good)
    bad.write_bytes(b"not an image")

    records = [
        {"weld_id": "s/mixed", "image_paths": [good, bad]},
        {"weld_id": "s/zero", "image_paths": []},
    ]
    first = prepare_photo_features(records, cache, backbone, tmp_path)
    assert first == [
        {"weld_id": "s/mixed", "status": "written", "n_photos": 1, "n_issues": 1},
        {"weld_id": "s/zero", "status": "written", "n_photos": 0, "n_issues": 0},
    ]
    second = prepare_photo_features(records, cache, backbone, tmp_path)
    assert [row["status"] for row in second] == ["reused", "reused"]
    assert read_photo_features(records[0], cache).shape == (1, 512)
    assert read_photo_features(records[1], cache).shape == (0, 512)


def test_review_head_mixed_zero_one_multi_and_all_invalid():
    torch.manual_seed(0)
    head = ReviewHead().eval()
    h_full = torch.randn(3, 128)
    photos = torch.randn(3, 3, 512)
    mask = torch.tensor(
        [
            [False, False, False],  # 0 photos
            [True, False, False],   # 1 photo
            [True, True, True],     # 3 photos
        ],
        dtype=torch.bool,
    )
    logits, valid = head(h_full, photos, mask)
    assert logits.shape == (3,) and valid.shape == (3,) and valid.dtype == torch.bool
    assert valid.tolist() == [False, True, True]
    assert logits[0].item() == 0.0
    assert torch.isfinite(logits).all()

    # All-invalid cases: K=0, K=3 all-False, B=0
    logits_k0, valid_k0 = head(h_full, torch.empty(3, 0, 512), torch.empty(3, 0, dtype=torch.bool))
    assert logits_k0.shape == (3,) and torch.equal(logits_k0, torch.zeros(3))
    assert not valid_k0.any()

    logits_all_false, valid_all_false = head(h_full, photos, torch.zeros(3, 3, dtype=torch.bool))
    assert logits_all_false.shape == (3,) and torch.equal(logits_all_false, torch.zeros(3))
    assert not valid_all_false.any()

    logits_b0, valid_b0 = head(torch.empty(0, 128), torch.empty(0, 2, 512), torch.empty(0, 2, dtype=torch.bool))
    assert logits_b0.shape == (0,) and valid_b0.shape == (0,)


def test_review_head_nan_immunity_gradients_and_invariance():
    torch.manual_seed(42)
    head = ReviewHead().eval()

    h_base = torch.randn(3, 128)
    p_base = torch.randn(3, 3, 512)
    mask = torch.tensor(
        [
            [False, False, False],
            [True, False, False],
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    h_clean = h_base.clone().requires_grad_(True)
    p_clean = p_base.clone()
    p_clean[~mask] = 0.0
    p_clean.requires_grad_(True)
    logits_clean, valid_clean = head(h_clean, p_clean, mask)

    h_dirty = h_base.clone().requires_grad_(True)
    p_dirty = p_base.clone()
    p_dirty[0] = float("nan")
    p_dirty[1, 1] = 1e9
    p_dirty[1, 2] = float("nan")
    p_dirty[2, 2] = float("nan")
    p_dirty.requires_grad_(True)
    logits_dirty, valid_dirty = head(h_dirty, p_dirty, mask)

    assert torch.equal(valid_clean, valid_dirty)
    torch.testing.assert_close(logits_dirty, logits_clean)
    assert torch.isfinite(logits_dirty).all()

    logits_dirty[valid_dirty].sum().backward()
    for name, param in head.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name

    assert h_dirty.grad is not None and torch.isfinite(h_dirty.grad).all()
    assert torch.count_nonzero(h_dirty.grad[0]) == 0
    assert h_dirty.grad[1:].abs().sum() > 0

    assert p_dirty.grad is not None and torch.isfinite(p_dirty.grad).all()
    assert torch.count_nonzero(p_dirty.grad[~mask]) == 0
    assert p_dirty.grad[mask].abs().sum() > 0

    # Permutation invariance and invariance to dropping invalid rows
    head.eval()
    perm = torch.tensor([2, 0, 1])
    logits_perm, valid_perm = head(h_base[perm], p_clean[perm], mask[perm])
    torch.testing.assert_close(logits_perm, logits_clean[perm])
    assert torch.equal(valid_perm, valid_clean[perm])

    logits_only_valid, _ = head(h_base[1:], p_clean[1:], mask[1:])
    torch.testing.assert_close(logits_only_valid, logits_clean[1:])


def test_review_head_attention_weights_and_validation_errors():
    torch.manual_seed(7)
    head = ReviewHead().eval()
    h_full = torch.randn(3, 128)
    photos = torch.randn(3, 3, 512)
    mask = torch.tensor(
        [
            [False, False, False],
            [True, False, False],
            [True, False, True],
        ],
        dtype=torch.bool,
    )
    logits, valid, weights = head.attention_weights(h_full, photos, mask)
    assert weights.shape == (3, 3) and torch.isfinite(weights).all()
    assert torch.count_nonzero(weights[~mask]) == 0
    torch.testing.assert_close(weights[valid].sum(dim=1), torch.ones(2))
    logits_fwd, valid_fwd = head(h_full, photos, mask)
    torch.testing.assert_close(logits, logits_fwd)
    assert torch.equal(valid, valid_fwd)

    with pytest.raises(ValueError):
        head(torch.zeros(3, 64), photos, mask)
    with pytest.raises(ValueError):
        head(h_full, torch.zeros(3, 3, 256), mask)
    with pytest.raises(ValueError):
        head(h_full, photos, torch.ones(3, 3, dtype=torch.int64))
    with pytest.raises(ValueError):
        head(h_full, photos, torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="same device"):
        head(h_full, torch.empty(3, 3, 512, device="meta"), mask)


def test_classify_review_change_all_categories():
    assert classify_review_change(1, 0, 1) == ("corrected_fn", REVIEW_CHANGE_LABELS["corrected_fn"])
    assert classify_review_change(0, 1, 0) == ("eliminated_fp", REVIEW_CHANGE_LABELS["eliminated_fp"])
    assert classify_review_change(1, 1, 0) == ("introduced_fn", REVIEW_CHANGE_LABELS["introduced_fn"])
    assert classify_review_change(0, 0, 1) == ("introduced_fp", REVIEW_CHANGE_LABELS["introduced_fp"])
    assert classify_review_change(1, 1, 1) == ("unchanged", REVIEW_CHANGE_LABELS["unchanged"])
    assert classify_review_change(1, 0, None, post_available=False) == (
        "post_weld_unavailable",
        REVIEW_CHANGE_LABELS["post_weld_unavailable"],
    )
    assert classify_review_change(1, None, 1, full_available=False) == (
        "full_unavailable",
        REVIEW_CHANGE_LABELS["full_unavailable"],
    )


def test_render_case_all_changes_rules_and_missing_photos(tmp_path):
    manifest = pd.concat(
        [
            _make_manifest("s1/w_fn_fp", y_binary=1, category="Porosity", photo_count=2),
            _make_manifest("s1/w_fp_elim", y_binary=0, category="Good", photo_count=2),
            _make_manifest("s1/w_no_photo", y_binary=1, category="Spatter", photo_count=0, image_paths=[]),
        ],
        ignore_index=True,
    )

    # Case 1: V1 = corrected_fn, V2 = introduced_fn, with threshold & all_normal rules
    d1 = _make_decisions(
        "s1/w_fn_fp",
        1,
        [
            ("main", "v1", "early", 0.20, True, 1.0, "threshold", 0.50, 0),
            ("main", "v1", "full", 0.40, True, None, "threshold", 0.50, 0),
            ("main", "v1", "post_weld", 0.75, True, None, "threshold", 0.50, 1),
            ("main", "v2", "early", 0.15, True, 1.0, "all_normal", None, 0),
            ("main", "v2", "full", 0.80, True, None, "threshold", 0.50, 1),
            ("main", "v2", "post_weld", 0.35, True, None, "threshold", 0.50, 0),
        ],
    )
    out_dir = tmp_path / "cases"
    html_path = render_case("s1/w_fn_fp", manifest, d1, None, out_dir)
    assert html_path.is_file()
    payload = json.loads((out_dir / "s1__w_fn_fp.json").read_text(encoding="utf-8"))
    models = {m["model_version"]: m for m in payload["cohorts"][0]["models"]}
    assert models["v1"]["review_change"] == "corrected_fn"
    assert models["v2"]["review_change"] == "introduced_fn"
    assert models["v2"]["stages"]["early"]["rule"] == "all_normal"
    html_text = html_path.read_text(encoding="utf-8")
    assert "纠正漏判" in html_text and "新增漏判" in html_text
    assert '<script id="case-data" type="application/json">' in html_text

    # Case 2: V1 = eliminated_fp, V2 = introduced_fp, V2-early = unchanged/unavailable
    d2 = _make_decisions(
        "s1/w_fp_elim",
        0,
        [
            ("main", "v1", "early", 0.30, True, 1.0, "threshold", 0.50, 0),
            ("main", "v1", "full", 0.70, True, None, "threshold", 0.50, 1),
            ("main", "v1", "post_weld", 0.25, True, None, "threshold", 0.50, 0),
            ("main", "v2", "early", None, False, 1.0, "unavailable", None, None),
            ("main", "v2", "full", 0.20, True, None, "threshold", 0.50, 0),
            ("main", "v2", "post_weld", 0.85, True, None, "threshold", 0.50, 1),
        ],
    )
    html_path2 = render_case("s1/w_fp_elim", manifest, d2, None, out_dir)
    payload2 = json.loads(html_path2.with_suffix(".json").read_text(encoding="utf-8"))
    models2 = {m["model_version"]: m for m in payload2["cohorts"][0]["models"]}
    assert models2["v1"]["review_change"] == "eliminated_fp"
    assert models2["v2"]["review_change"] == "introduced_fp"
    assert models2["v2"]["stages"]["early"]["available"] is False

    # Case 3: Missing photos -> preserve full decision and show post-weld unavailable
    d3 = _make_decisions(
        "s1/w_no_photo",
        1,
        [
            ("main", "v1", "early", 0.60, True, 1.0, "threshold", 0.50, 1),
            ("main", "v1", "full", 0.88, True, None, "threshold", 0.50, 1),
            ("main", "v1", "post_weld", None, False, None, "unavailable", None, None),
        ],
    )
    html_path3 = render_case("s1/w_no_photo", manifest, d3, None, out_dir)
    payload3 = json.loads(html_path3.with_suffix(".json").read_text(encoding="utf-8"))
    m3 = payload3["cohorts"][0]["models"][0]
    assert m3["stages"]["full"]["decision"] == 1
    assert m3["review_change"] == "post_weld_unavailable"
    assert "复检不可用" in html_path3.read_text(encoding="utf-8")


def test_render_case_cohort_isolation_cache_thumbnails_and_validation(tmp_path):
    data_root = tmp_path / "data"
    weld_dir = data_root / "s1" / "w1"
    (weld_dir / "images").mkdir(parents=True)
    img1 = weld_dir / "images" / "p1.jpg"
    img2 = weld_dir / "images" / "p2.jpg"
    Image.new("RGB", (64, 48), (120, 40, 40)).save(img1)
    Image.new("RGB", (64, 48), (40, 120, 40)).save(img2)
    vid = weld_dir / "weld.avi"
    _write_test_video(vid)

    cache = tmp_path / "cache"
    initialize_cache(cache, data_snapshot="test", alignment_version="test")
    backbone = TinyBackbone()
    prepare_photo_cache({"weld_id": "s1/w1", "image_paths": [img1, img2]}, cache, backbone, data_root)
    prepare_video_cache(
        {"weld_id": "s1/w1", "video_path": vid, "video_start_s": 0.0, "video_end_s": 1.75},
        cache,
        backbone,
    )

    manifest = _make_manifest(
        "s1/w1",
        y_binary=1,
        photo_count=2,
        image_paths=["s1/w1/images/p1.jpg", "s1/w1/images/p2.jpg"],
    )
    manifest_pq = tmp_path / "manifest.parquet"
    manifest.to_parquet(manifest_pq, index=False)

    decisions = pd.concat(
        [
            _make_decisions(
                "s1/w1",
                1,
                [
                    ("process_only", "v1", "early", 0.3, True, 1.0, "threshold", 0.5, 0),
                    ("process_only", "v1", "full", 0.9, True, None, "threshold", 0.5, 1),
                    ("process_only", "v1", "post_weld", 0.9, True, None, "threshold", 0.5, 1),
                ],
            ),
            _make_decisions(
                "s1/w1",
                1,
                [
                    ("review_cohort", "v1", "early", 0.3, True, 1.0, "threshold", 0.5, 0),
                    ("review_cohort", "v1", "full", 0.4, True, None, "threshold", 0.5, 0),
                    ("review_cohort", "v1", "post_weld", 0.8, True, None, "threshold", 0.5, 1),
                ],
            ),
        ],
        ignore_index=True,
    )
    decisions_csv = tmp_path / "decisions.csv"
    decisions.to_csv(decisions_csv, index=False)

    out_dir = tmp_path / "out"
    html_filtered = render_case(
        "s1/w1", manifest_pq, decisions_csv, cache, out_dir, cohort_id="review_cohort", data_root=data_root
    )
    payload = json.loads(html_filtered.with_suffix(".json").read_text(encoding="utf-8"))
    assert [c["cohort_id"] for c in payload["cohorts"]] == ["review_cohort"]
    assert payload["cohorts"][0]["models"][0]["review_change"] == "corrected_fn"
    assert payload["visual_cache"]["photo"]["cache_verified"] is True
    assert payload["visual_cache"]["photo"]["cached_count"] == 2
    assert all(item["data_uri"].startswith("data:image/jpeg;base64,") for item in payload["visual_cache"]["photo"]["thumbnails"])
    assert payload["visual_cache"]["video"]["total_frames"] == 8
    assert payload["visual_cache"]["video"]["early_frame_counts"]["1"] == 5

    # Without cohort_id, both cohorts render without cross-pairing
    html_all = render_case("s1/w1", manifest, decisions, cache, out_dir)
    payload_all = json.loads(html_all.with_suffix(".json").read_text(encoding="utf-8"))
    by_cohort = {c["cohort_id"]: c["models"][0]["review_change"] for c in payload_all["cohorts"]}
    assert by_cohort == {"process_only": "unchanged", "review_cohort": "corrected_fn"}

    # Validation errors
    with pytest.raises(KeyError):
        render_case("s1/missing", manifest, decisions, None, out_dir)
    with pytest.raises(ValueError, match="Unsafe weld_id"):
        render_case("../evil", manifest, decisions, None, out_dir)
    with pytest.raises(ValueError, match="Duplicate"):
        render_case("s1/w1", manifest, pd.concat([decisions, decisions.iloc[:1]], ignore_index=True), None, out_dir)
    bad_y = decisions.copy()
    bad_y["y_binary"] = 0
    with pytest.raises(ValueError, match="Conflicting y_binary"):
        render_case("s1/w1", manifest, bad_y, None, out_dir)
