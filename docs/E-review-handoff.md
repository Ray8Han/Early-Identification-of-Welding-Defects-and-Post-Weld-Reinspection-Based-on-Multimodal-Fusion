# E · 焊后照片、复检与案例展示交接

E 负责焊后照片特征读取、V2 交叉注意力复检头以及三阶段案例展示，全部接口在 [welding/review.py](../welding/review.py)。当前提交已完成全部接口实现、合成数据与缓存往返测试、本地数据集照片核验及单条真实焊缝端到端冒烟验证。

## 当前文件清单

- `welding/review.py`：`read_photo_features`、`ReviewHead`、`render_case`，以及批处理缓存助手 `prepare_photo_features` 和判定变化分类器 `classify_review_change`。
- `tests/test_review.py`：9 项单元测试，覆盖照片缓存读写与只读失败回退、同批次 0/1/多张照片掩码、NaN 屏蔽与梯度隔离、全部 5 类复检判定变化、阈值规则、`cohort_id` 隔离及可视化缩略图渲染。
- `docs/E-review-handoff.md`：本交接说明。

## 对外接口契约

| 接口 | 签名与返回 | 说明 |
|---|---|---|
| `read_photo_features(record, cache)` | 返回 `float32 [K, 512]`（缺图或无效返回 `[0, 512]`） | 只读运行期接口，V1 与 V2 共用；复用 D 的 `read_photo_cache`，永不写入缓存 |
| `ReviewHead.forward(h_full, photos, photo_mask)` | 输入 `[B,128]`、`[B,K,512]`、`bool [B,K]`；返回 `(logits[B], valid[B])` | 对照片做独立 `512→128` 投影，以 `h_full` 为 Query 做 4 头交叉注意力 + 残差 + LayerNorm + 线性分类；无有效照片行输出 `0.0` 且 `valid=False` |
| `render_case(weld_id, manifest, decisions, cache, output_dir, *, cohort_id=None, data_root=None)` | 返回生成的 `<safe_id>.html` 路径（同目录生成 `<safe_id>.json`） | 按 `(cohort_id, model_version)` 独立配对 `full` 与 `post_weld`；无照片时保留 `full` 判定并标为 `复检不可用` |
| `prepare_photo_features(records, cache, backbone, data_root, *, skip_current=True)` | 返回每条焊缝的缓存状态摘要列表 | 离线批量预生成照片缓存，复用 D 的 `cache_is_current` 与 `prepare_photo_cache` |
| `classify_review_change(y_binary, full_decision, post_decision, *, full_available=True, post_available=True)` | 返回 `(code, 中文标签)` | 支持 `corrected_fn`（纠正漏判）、`eliminated_fp`（消除误报）、`introduced_fn`（新增漏判）、`introduced_fp`（新增误报）、`unchanged`（判定相同）等 |

`ReviewHead` 另提供 `attention_weights(h_full, photos, photo_mask)` 返回 `(logits, valid, weights[B,K])`，便于后续答辩案例解释每张照片的注意力权重。

## F 联调调用示例

```python
import numpy as np
import torch
from welding.review import ReviewHead, read_photo_features
from welding.vision import mean_features

# 1. V1：读取单条焊缝有效照片特征，缺图返回 [0, 512]
feats = read_photo_features(record, cache)
if len(feats) > 0:
    v1_photo_vec = mean_features(feats)  # [512]

# 2. V2：按批次补齐至 [B, K, 512] 与 bool photo_mask [B, K]
review_head = ReviewHead(d_model=128, photo_dim=512, num_heads=4, dropout=0.1)
logits, valid = review_head(h_full, photos, photo_mask)  # [B], bool [B]
loss_mask = valid  # 训练损失与推理评估仅使用 valid=True 的样本
```

## 案例渲染调用示例

```python
from pathlib import Path
from welding.review import render_case

html_path = render_case(
    weld_id="1_good_weld_1_02-09-23_Fe410/04-01-23-0001-00",
    manifest=Path("artifacts/splits/<split_id>/manifest.parquet"),
    decisions=Path("artifacts/runs/<run_id>/test/decisions.parquet"),
    cache=Path("artifacts/cache/vision/<cache_version>"),
    output_dir=Path("artifacts/runs/<run_id>/cases"),
    cohort_id="review_cohort",
    data_root=Path(r"D:\work\大作业\intel_robotic_welding_dataset"),
)
```

## 本地数据集照片核验结果

对本地数据集（`D:\work\大作业\intel_robotic_welding_dataset`）运行 `welding.data.build_manifest` 实际解码核验结果：

- 焊缝总数：`4,040` 条（独立会话 `236` 个；正常 `819` 条，异常 `3,221` 条）。
- 照片可用性：`4,037` 条焊缝均有 `5` 张可正常解码的焊后照片（`photo_status="verified"`），`3` 条焊缝缺失照片（`photo_status="missing"`，`photo_count=0`），无损坏或部分解码失败样本。
- 真实焊缝冒烟验证（`1_good_weld_1_02-09-23_Fe410/04-01-23-0001-00`，使用官方 `ResNet18_Weights.IMAGENET1K_V1`）：成功写入并读回 `(5, 512)` `float32` 有限特征；在含 `0/1/5` 张照片的混合批次中 `ReviewHead` 前向/反向正常且无照片行梯度严格为 `0`；`render_case` 成功输出含内嵌照片缩略图的独立 HTML 与 JSON 案例文件。

## 本地测试

在项目根目录使用 `.venv` 运行：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_vision.py tests/test_review.py -v
```

实测结果：`34 passed in 4.58s`（包含 D 的 25 项视觉测试与 E 的 9 项复检测试）。

## 等待上下游协同事项

1. **全量正式照片缓存**：待 A 冻结 `split_id`、D/F 对齐 `cache_version` 后，调用 `prepare_photo_features` 为全部可用焊缝写入共享照片缓存。
2. **正式复检对比与答辩案例**：待 F 完成 V1/V2 预测且 A 运行 `evaluation.py` 输出 `decisions.parquet` 与 `review_changes.csv` 后，按实际结果筛选纠正漏判/消除误报/新增错误案例并调用 `render_case` 生成最终答辩页面。
