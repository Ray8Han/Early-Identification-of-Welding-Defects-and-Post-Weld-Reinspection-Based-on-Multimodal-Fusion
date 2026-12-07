"""F · V2 训练、检查点选择与推理入口。"""

from pathlib import Path


def train_v2(model, train_loader, val_loader, cfg, output_dir: Path) -> Path:
    """训练模型并按验证集指标保存检查点，返回选定的检查点路径。"""
    raise NotImplementedError


def predict_v2(model, loader, cfg):
    """在推理模式生成有效异常分数，返回与 V1 相同的三阶段预测表。"""
    raise NotImplementedError
