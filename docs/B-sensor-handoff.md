# B · 过程电信号交接

A 在准备清单时确定每条焊缝的起止时间，F 在训练和推理时读取同一份清单。B 的全部接口都在 [welding/sensor.py](../welding/sensor.py)。第一秒示例只需本地 Intel 数据集、NumPy 和 PyTorch；无需预先生成时间表或训练权重。

## A · 把核验结果写入清单

`present_unverified` 表示找到了 CSV。对 `records_for` 返回的每条记录调用一次 `verify_sensor_record`，按完整 `weld_id` 把返回字段写回清单，再用 `save_manifest` 保存。下面可直接接在 `assign_session_split` 之后，使用已有的 `manifest` 和 `data_root`。

```python
import pandas as pd
from welding.data import records_for
from welding.sensor import verify_sensor_record

rows = []
for split in ("train", "val", "test"):
    for record in records_for(manifest, split, data_root):
        rows.append({"weld_id": record["weld_id"], **verify_sensor_record(record)})

checks = pd.DataFrame(rows).set_index("weld_id", verify_integrity=True)
merged = manifest.set_index("weld_id", verify_integrity=True)
merged[checks.columns] = checks  # 按焊缝 ID 对齐，清单内保留原相对路径
manifest = merged.reset_index()
```

核验成功时，`sensor_available` 和 `sensor_verified` 都为 `True`，`sensor_status="ok"`。`sensor_start_s`、`sensor_end_s` 是距 CSV 首行的秒数，取电流 ≥ 10 且电压 ≥ 5 的首、末次观测。失败时保留焊缝行，两项标志为 `False`，起止时间为空；查看 `sensor_status` 和 `sensor_issue` 可定位原因。音频和视频使用各自文件上的起弧偏移。

## F · 从同一条焊缝取两种输入

调用 `read_sensor(record, 1.0)` 取起弧后第一秒，传 `None` 取完整有效过程。返回顺序为 **相对起弧秒数、双通道波形**，通道顺序为电流、电压。

| 路线 | 接到融合模型的输入 | 缺失怎么处理 |
|---|---|---|
| V1 | `sensor_features(times, wave)` 返回 10 维。每个通道依次为均值、标准差、P10、P90、平均绝对相邻差。F 为早期和完整过程分别训练随机森林，取异常类连续分数 | 少于两次观测会得到 10 个 NaN，将该阶段电信号标为不可用 |
| V2 | `sensor_segments` 按 0.4 秒切窗，每通道重采样为 4 点。F 按批补齐后，把波形、窗末秒数、有效掩码传给同一个 `SensorEncoder`，得到 `[批量, 窗数, 128]` | 零个有效窗时标为不可用。掩码 `True` 为有效窗，补齐处为 `False` |

**用一条真实焊缝核对接线。** 在仓库根目录运行下面的 Python 代码。默认数据在 `../data/intel_robotic_welding_dataset`，也可以设置 `INTEL_WELDING_ROOT` 指向自己的数据根目录。

```python
import os
from pathlib import Path
import torch
from welding.sensor import (
    SensorEncoder, read_sensor, sensor_features, sensor_segments, verify_sensor_record,
)

root = Path(os.getenv("INTEL_WELDING_ROOT", "../data/intel_robotic_welding_dataset")).resolve()
weld_id = "1_good_weld_1_02-09-23_Fe410/04-01-23-0001-00"
record = {"weld_id": weld_id, "sensor_path": root / weld_id / "04-01-23-0001-00.csv"}
record.update(verify_sensor_record(record))  # 演示 A 的准备步骤；正式训练直接用核验后的记录
assert record["sensor_available"], (record["sensor_status"], record["sensor_issue"])
times, wave = read_sensor(record, 1.0)
features = sensor_features(times, wave)
windows, ends = sensor_segments(times, wave, {"segment_s": 0.4, "points_per_segment": 4})

mask = torch.ones((1, len(ends)), dtype=torch.bool)  # 单样本示例，所有窗都有效
encoder = SensorEncoder().eval()
with torch.no_grad():
    tokens, _, _ = encoder((torch.from_numpy(windows[None]), torch.from_numpy(ends[None]), mask))
print(record["sensor_start_s"], record["sensor_end_s"])
print(wave.shape, features.shape, windows.shape, tuple(tokens.shape))
```

此例应输出 `5.876 32.124` 和 `(9, 2) (10,) (2, 2, 4) (1, 2, 128)`。两个窗分别结束于起弧后 0.4 秒和 0.8 秒。示例中的编码器用于核对形状；联合训练时由 F 创建并共享同一实例，让早期与完整过程共同更新其参数。
