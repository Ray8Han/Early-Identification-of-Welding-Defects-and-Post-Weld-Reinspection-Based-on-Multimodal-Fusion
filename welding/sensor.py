"""B · 过程电信号。A 准备清单时运行一次，F 从冻结清单读取每条焊缝。

    record.update(verify_sensor_record(record))  # A：record 来自 records_for
    times, wave = read_sensor(record, 1.0)        # F：None 表示完整过程
    features = sensor_features(times, wave)       # V1：10 维
    windows, ends = sensor_segments(times, wave, {"segment_s": 0.4, "points_per_segment": 4})

V2 将窗与结束时刻按批补齐后调用 SensorEncoder()((waves, end_times_s, valid_mask))。
"""

import csv
import logging
from datetime import date, datetime, time
from functools import lru_cache

import numpy as np

# 读取 CSV 和计算 V1 特征只需要 NumPy，V2 编码器使用 PyTorch。
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


CHANNELS = ("Primary Weld Current", "Secondary Weld Voltage")
CURRENT_ON = 10.0
VOLTAGE_ON = 5.0
MAX_ARC_GAP_S = 1.0
FEATURE_NAMES = tuple(f"{channel}/{stat}" for channel in CHANNELS
                      for stat in ("mean", "std", "p10", "p90", "mean_abs_diff"))
_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=256)
def _parse_date(text):
    month, day, year = map(int, text.split("/"))
    return date(year, month, day)


def load_sensor_csv(path, *, through_s=None):
    """读取原始表。时钟原点是首行 Date/Time，文件内跨午夜也保留时差。

    through_s 指定必须覆盖的文件秒数；读到覆盖它的时间戳即停止，
    截止之后的电流、电压不会参与早期数据的校验或计算。
    """
    times, values = [], []
    origin = None
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        header = [name.strip() for name in next(rows, [])]
        required = ("Date", "Time", *CHANNELS)
        if any(header.count(name) != 1 for name in required):
            raise ValueError("CSV 缺少必需列或含重名列")
        day, clock, current, voltage = (header.index(name) for name in required)
        covered = False
        for line, row in enumerate(rows, start=2):
            if not row:
                continue
            try:
                # 部分记录仅有两位小数秒；补成六位以兼容旧版 Python 的 ISO 解析器。
                hms, dot, fraction = row[clock].partition(".")
                clock_text = hms + dot + fraction.ljust(6, "0") if fraction else row[clock]
                stamp = datetime.combine(_parse_date(row[day]), time.fromisoformat(clock_text))
                if origin is None:
                    origin = stamp
                elapsed = (stamp - origin).total_seconds()
                if times and elapsed <= times[-1]:
                    raise ValueError("时间戳重复或倒退")
                # 允许清单浮点序列化的舍入误差（原始时钟分辨率为毫秒）。
                covered = through_s is not None and elapsed >= through_s - 1e-9
                if through_s is not None and elapsed > through_s + 1e-9:
                    break
                values.append((float(row[current]), float(row[voltage])))
                times.append(elapsed)
            except (IndexError, ValueError) as exc:
                raise ValueError(f"CSV 第 {line} 行无效：{exc}") from exc
            if covered:
                break
    if not times:
        raise ValueError("CSV 无测量记录")
    if through_s is not None and not covered:
        raise ValueError("文件未覆盖观察终点")
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("实测通道出现非有限值")
    return np.asarray(times, dtype=np.float64), values


def _locate_sensor_arc(times, values):
    """单条核验与批量审计共用同一套通电区间判定。"""
    hits = np.flatnonzero((values[:, 0] >= CURRENT_ON) & (values[:, 1] >= VOLTAGE_ON))
    if not hits.size:
        return {"sensor_status": "no_arc"}, hits
    first, last = hits[[0, -1]]
    if first == 0 or last == len(times) - 1:
        return {"sensor_status": "unbounded_arc"}, hits
    if first == last:
        return {"sensor_status": "only_one_active_sample"}, hits
    # 两端都在通电区间，中间暂时降到阈值以下的波动保留；长时间丢采样另记。
    max_gap = round(float(np.diff(times[first:last + 1]).max()), 6)
    if max_gap >= MAX_ARC_GAP_S:
        return {"sensor_status": "interrupted_log", "max_dt_s": max_gap,
                "sensor_issue": "通电首末之间记录中断至少 1 秒"}, hits
    return {"sensor_status": "ok", "sensor_start_s": float(times[first]),
            "sensor_end_s": float(times[last]), "max_dt_s": max_gap}, hits


def verify_sensor_record(record):
    """离线核验 A 的一条记录，返回可用于 record.update(...) 的 B 字段。

    sensor_path 来自 A 的 records_for（绝对路径或 None）。仅成功确认
    可用电信号时 verified、available 才为 True；失败时清空起止时刻并给出原因。
    起止时刻从 CSV 首行计秒。早期推理直接读取已冻结的边界。
    """
    path = record.get("sensor_path")
    if path is None or path == "":
        status = record.get("sensor_status")
        state = {"sensor_status": status if status in ("missing", "empty", "ambiguous", "unreadable") else "missing"}
    else:
        try:
            state, _ = _locate_sensor_arc(*load_sensor_csv(path))
        except (OSError, ValueError, csv.Error) as exc:
            state = {"sensor_status": "invalid_csv", "sensor_issue": str(exc)}
    ok = state["sensor_status"] == "ok"
    return {
        "sensor_start_s": state.get("sensor_start_s"), "sensor_end_s": state.get("sensor_end_s"),
        "sensor_available": ok, "sensor_verified": ok, "sensor_status": state["sensor_status"],
        "sensor_issue": state.get("sensor_issue"),
    }


def read_sensor(record, cutoff_s):
    """按清单的文件时间边界读取 [T] 相对起弧秒数和 [T,2] 波形（float32）。"""
    if cutoff_s is not None and (not np.isfinite(cutoff_s) or cutoff_s <= 0):
        raise ValueError("cutoff_s 应为正秒数或 None")
    try:
        start, end = float(record["sensor_start_s"]), float(record["sensor_end_s"])
        if not np.isfinite([start, end]).all() or start < 0 or end < start:
            raise ValueError("起弧或结束边界无效")
        stop = end if cutoff_s is None else start + cutoff_s
        if stop > end + 1e-9:
            raise ValueError("有效过程未覆盖观察终点")
        path = record.get("sensor_path")
        if path is None:
            raise ValueError("缺少 sensor_path")
        times, values = load_sensor_csv(path, through_s=stop)
        keep = times >= start - 1e-9
        if not keep.any():
            raise ValueError("观察区间内无电信号记录")
        return np.maximum(times[keep] - start, 0).astype(np.float32), values[keep]
    except (KeyError, TypeError, ValueError, OSError, csv.Error) as exc:
        _LOG.warning("sensor unavailable [%s] %s", record.get("weld_id", "?"), exc)
        return np.empty(0, np.float32), np.empty((0, len(CHANNELS)), np.float32)


def _sensor_arrays(times, values, dtype):
    times, values = np.asarray(times, dtype=dtype), np.asarray(values, dtype=dtype)
    if times.ndim != 1 or values.shape != (times.size, len(CHANNELS)):
        raise ValueError("期望 times[T] 和 values[T,2]")
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        raise ValueError("时间和测量值必须有限")
    if times.size and (times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("起弧后的时间必须非负且严格递增")
    return times, values


def sensor_features(times, values):
    """逐通道输出均值、总体标准差、P10、P90、平均绝对相邻差（原通道单位）。"""
    times, values = _sensor_arrays(times, values, np.float64)
    if times.size < 2:
        # 相邻差至少需两点；让调用方将此分支标记为不可用。
        return np.full(len(FEATURE_NAMES), np.nan, np.float32)
    p10, p90 = np.percentile(values, [10, 90], axis=0)
    change = np.abs(np.diff(values, axis=0)).mean(axis=0)
    stats = np.column_stack((values.mean(axis=0), values.std(axis=0), p10, p90, change))
    return stats.ravel().astype(np.float32)


def sensor_segments(times, values, cfg):
    """在起弧对齐的固定窗口内重采样，返回 float32 的 [N,2,L] 和窗末秒数。"""
    config = cfg.get("sensor", cfg)
    if tuple(config.get("channels", CHANNELS)) != CHANNELS:
        raise ValueError(f"通道顺序必须是 {CHANNELS}")
    width = float(config["segment_s"])
    length = config["points_per_segment"]
    if not np.isfinite(width) or width <= 0:
        raise ValueError("segment_s 必须是有限正数")
    if not isinstance(length, (int, np.integer)) or length < 2:
        raise ValueError("points_per_segment 必须是至少为 2 的整数")

    times, values = _sensor_arrays(times, values, np.float32)
    segments, ends = [], []
    left_idx = 0
    last_s = times[-1] if times.size else 0.0
    for k in range(1, int(np.ceil(last_s / width)) + 1):
        left, right = np.float32((k - 1) * width), np.float32(k * width)
        if right > last_s:
            break  # 丢掉尚未采完的尾窗，哪怕已经有几个读数。
        right_idx = times.searchsorted(right, side="right")
        t, x = times[left_idx:right_idx], values[left_idx:right_idx]
        left_idx = right_idx
        if t.size < 2:
            continue
        # 检查两端和内部的观测空缺，避免对长时间缺采样的区间作插值。
        if np.diff(np.r_[left, t, right]).max() > width * 0.5 + 1e-6:
            continue
        grid = np.linspace(t[0], t[-1], length)
        segments.append([np.interp(grid, t, channel) for channel in x.T])
        ends.append(right)

    waves = np.asarray(segments, dtype=np.float32).reshape(-1, len(CHANNELS), length)
    return waves, np.asarray(ends, dtype=np.float32)


class SensorEncoder(torch.nn.Module if torch is not None else object):
    """将每个双通道波形窗编码为 128 维，批次内各焊缝可有不同窗数。"""

    def __init__(self):
        if torch is None:
            raise ModuleNotFoundError("SensorEncoder 需要安装 PyTorch")
        super().__init__()
        nn = torch.nn
        self.network = nn.Sequential(
            nn.Conv1d(len(CHANNELS), 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(64, 128),
        )

    def forward(self, stream):
        """输入波形 [B,N,2,L]、结束时刻和有效掩码，原样透传后两项。"""
        waves, end_times_s, valid_mask = stream
        if waves.ndim != 4 or waves.shape[2] != len(CHANNELS):
            raise ValueError("波形形状应为 [B,N,2,L]")
        if end_times_s.shape != waves.shape[:2] or valid_mask.shape != waves.shape[:2]:
            raise ValueError("时间和掩码形状应为 [B,N]")
        if valid_mask.dtype != torch.bool:
            raise ValueError("有效掩码必须是布尔张量")
        tokens = waves.new_zeros((*waves.shape[:2], 128))
        if valid_mask.any():
            # 仅卷积真实窗口，补齐值不会进入编码或对参数梯度产生贡献。
            encoded = self.network(waves[valid_mask])
            tokens[valid_mask] = encoded.to(tokens.dtype)
        return tokens, end_times_s, valid_mask
