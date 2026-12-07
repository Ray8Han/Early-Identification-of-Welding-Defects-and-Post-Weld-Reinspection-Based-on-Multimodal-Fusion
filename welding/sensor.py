"""B · 电信号分支，供 V1 统计分类与 V2 波形编码使用。"""

from torch import nn


def read_sensor(record, cutoff_s):
    """读取可见区间的实测通道，返回相对起弧秒数 [T] 和波形 [T,C]。"""
    raise NotImplementedError


def sensor_features(times, values):
    """为 V1 提取每个通道的五项统计特征，返回 [5*C]。"""
    raise NotImplementedError


def sensor_segments(times, values, cfg):
    """为 V2 构建定长波形片段，返回 [N,C,L] 与片段结束时间 [N]。"""
    raise NotImplementedError


class SensorEncoder(nn.Module):
    """将批量波形编码为 [B,N,128]，透传结束时间和有效掩码。"""

    def forward(self, stream):
        """将批量波形编码为 [B,N,128]，透传结束时间和有效掩码。"""
        raise NotImplementedError
