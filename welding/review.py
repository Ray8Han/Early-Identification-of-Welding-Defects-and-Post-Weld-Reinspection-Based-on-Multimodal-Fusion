"""E · 焊后照片、V2 复检与焊缝案例展示。"""

from pathlib import Path

from torch import nn


def read_photo_features(record, cache):
    """调用共用视觉提取器取得有效照片特征 [K,512]，允许 K 为零。"""
    raise NotImplementedError


class ReviewHead(nn.Module):
    """以完整过程特征查询照片，返回复检 logits [B] 与有效标记 [B]。"""

    def forward(self, h_full, photos, photo_mask):
        """以完整过程特征查询照片，返回复检 logits [B] 与有效标记 [B]。"""
        raise NotImplementedError


def render_case(weld_id, manifest, decisions, cache, output_dir: Path) -> Path:
    """导出指定焊缝的三阶段分数、阈值和复检变化，返回案例文件路径。"""
    raise NotImplementedError
