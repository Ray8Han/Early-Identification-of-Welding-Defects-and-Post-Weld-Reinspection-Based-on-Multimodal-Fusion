"""C · 声音分支，供 V1 音频分类与 V2 频谱编码使用。"""

from torch import nn


def read_audio(record, cutoff_s):
    """解码并截取截至观察点的单声道波形，返回波形与实际采样率。"""
    raise NotImplementedError


def audio_features(wave, sr):
    """提取 20 维 MFCC 的均值和标准差，返回 V1 的 40 维特征。"""
    raise NotImplementedError


def audio_segments(wave, sr, cfg):
    """生成 log-Mel 片段 [N,1,64,W] 和对应的结束时间 [N]。"""
    raise NotImplementedError


class AudioEncoder(nn.Module):
    """将频谱片段编码为 [B,N,128]，透传时间和有效掩码。"""

    def forward(self, stream):
        """将频谱片段编码为 [B,N,128]，透传时间和有效掩码。"""
        raise NotImplementedError
