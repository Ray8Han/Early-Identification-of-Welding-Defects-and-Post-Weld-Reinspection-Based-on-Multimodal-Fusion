"""C · 声音分支，供 V1 音频分类与 V2 频谱编码使用。"""

import logging
import math
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.fft import dct, rfft
from torch import nn

LOGGER = logging.getLogger(__name__)
N_MELS = 64
N_MFCC = 20
WINDOW_MS = 25
HOP_MS = 10
FRAMES_PER_SEGMENT = 32


def read_audio(record, cutoff_s):
    """解码并截取截至观察点的单声道波形，返回波形与实际采样率。"""
    wave, sr, reason = _read_audio(record, cutoff_s)
    if reason:
        LOGGER.debug("音频不可用 %s: %s", record.get("weld_id"), reason)
    return wave, sr


def _read_audio(record, cutoff_s):
    empty = np.empty(0, dtype=np.float32)
    if cutoff_s is not None and (not math.isfinite(cutoff_s) or cutoff_s <= 0):
        raise ValueError("cutoff_s must be a positive finite number or None")
    if not record.get("audio_path"):
        return empty, 0, "missing_audio"

    start = record.get("audio_start_s")
    end = record.get("audio_end_s")
    try:
        with sf.SoundFile(record["audio_path"]) as source:
            sr = source.samplerate
            if any(value is None or not math.isfinite(value) for value in (start, end)):
                return empty, sr, "missing_audio_alignment"
            if not 0 <= start < end:
                return empty, sr, "invalid_audio_alignment"

            # 完整观测的结束秒数与早期秒数都必须落在已覆盖区间内。
            stop = end if cutoff_s is None else start + cutoff_s
            if stop > min(end, source.frames / sr) + 1e-10:
                return empty, sr, "audio_does_not_cover_observation"
            first = math.ceil(math.nextafter(start * sr, -math.inf))
            last = min(source.frames, math.floor(math.nextafter(stop * sr, math.inf)))
            if last <= first:
                return empty, sr, "no_visible_audio_samples"
            source.seek(first)
            pcm = source.read(last - first, dtype="float32", always_2d=True)
    except (OSError, RuntimeError):
        return empty, 0, "audio_decode_error"
    if len(pcm) != last - first or not np.isfinite(pcm).all():
        return empty, sr, "invalid_audio_samples"
    return pcm.mean(axis=1, dtype=np.float32), sr, ""


@lru_cache(maxsize=32)
def _mel_filters(sr, window):
    frequencies = np.fft.rfftfreq(window, 1 / sr)
    max_mel = 2595 * np.log10(1 + (sr / 2) / 700)
    edges = 700 * np.expm1(np.linspace(0, max_mel, N_MELS + 2) * np.log(10) / 2595)
    left, mid, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    filters = np.clip(
        np.minimum(
            (frequencies - left) / (mid - left), (right - frequencies) / (right - mid)
        ),
        0,
        None,
    )
    return filters.astype(np.float32)


def _log_mel(wave, sr, window_ms=WINDOW_MS, hop_ms=HOP_MS):
    if (
        not math.isfinite(window_ms)
        or not math.isfinite(hop_ms)
        or min(window_ms, hop_ms) <= 0
    ):
        raise ValueError("audio window_ms and hop_ms must be positive and finite")
    window = max(2, round(sr * window_ms / 1000))
    hop = max(1, round(sr * hop_ms / 1000))
    if sr <= 0 or len(wave) < window:
        LOGGER.debug("音频不足一个分析窗: %s samples, need %s", len(wave), window)
        return np.empty((0, N_MELS), dtype=np.float32), window, hop
    frames = np.lib.stride_tricks.sliding_window_view(
        np.asarray(wave, dtype=np.float32), window
    )[::hop]
    tapered = frames * np.hanning(window).astype(np.float32)
    power = np.abs(rfft(tapered, axis=1)) ** 2 / window
    mel = power @ _mel_filters(sr, window).T
    return np.log(np.maximum(mel, np.float32(1e-10))), window, hop


def audio_features(wave, sr):
    """提取 20 维 MFCC 的均值和标准差，返回 V1 的 40 维特征。"""
    mel, _, _ = _log_mel(wave, sr)
    if len(mel) == 0:
        return np.empty(0, dtype=np.float32)
    mfcc = dct(mel, type=2, norm="ortho", axis=1)[:, :N_MFCC]
    return np.concatenate((mfcc.mean(axis=0), mfcc.std(axis=0)))


def audio_segments(wave, sr, cfg):
    """生成 log-Mel 片段 [N,1,64,W] 和对应的结束时间 [N]。"""
    settings = cfg.get("audio", cfg)
    width = settings.get("frames_per_segment", FRAMES_PER_SEGMENT)
    if settings.get("n_mels", N_MELS) != N_MELS or type(width) is not int or width < 1:
        raise ValueError(
            "audio requires 64 Mel bins and a positive integer frames_per_segment"
        )
    mel, window, hop = _log_mel(
        wave, sr, settings.get("window_ms", WINDOW_MS), settings.get("hop_ms", HOP_MS)
    )
    count = len(mel) // width
    if count == 0:
        LOGGER.debug("音频不足一个完整频谱片段: %s frames, need %s", len(mel), width)
        return np.empty((0, 1, N_MELS, width), np.float32), np.empty(0, np.float32)
    values = mel[: count * width].reshape(count, width, N_MELS)
    ends = (window + (np.arange(1, count + 1) * width - 1) * hop) / sr
    return np.ascontiguousarray(values.transpose(0, 2, 1)[:, None]), ends.astype(
        np.float32
    )


class AudioEncoder(nn.Module):
    """将频谱片段编码为 [B,N,128]，透传时间和有效掩码。"""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 1)),
            nn.Flatten(),
            nn.Linear(128, 128),
        )

    def forward(self, stream):
        """将频谱片段编码为 [B,N,128]，透传时间和有效掩码。"""
        values, times, valid = stream
        encoded = values.new_zeros((*valid.shape, 128))
        if valid.any():
            tokens = self.encoder(values[valid])
            encoded = encoded.to(tokens.dtype)
            encoded[valid] = tokens
        return encoded, times, valid
