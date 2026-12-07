"""D · 视频分支与视频、照片共用的视觉特征提取接口。"""

from torch import nn


def encode_images(rgb_images, backbone):
    """用冻结视觉骨干编码 RGB 图像，返回 [K,512] 特征。"""
    raise NotImplementedError


def read_video_features(record, cutoff_s, cache):
    """按时间戳获取可见帧的缓存特征，返回 [N,512] 与帧时间 [N]。"""
    raise NotImplementedError


def mean_features(values):
    """沿观测维度平均非空帧或照片特征，返回 V1 的 512 维向量。"""
    raise NotImplementedError


class VideoEncoder(nn.Module):
    """将缓存帧投影到 [B,N,128]，透传帧时间和有效掩码。"""

    def forward(self, stream):
        """将缓存帧投影到 [B,N,128]，透传帧时间和有效掩码。"""
        raise NotImplementedError
