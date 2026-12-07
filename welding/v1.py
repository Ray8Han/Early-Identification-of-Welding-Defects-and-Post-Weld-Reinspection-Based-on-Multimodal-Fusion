"""F · V1 决策级融合的训练和推理入口。"""


def fit_branches(train_records, cfg, cache) -> dict:
    """分别拟合 early/full 过程分类器和照片分类器，按模态与阶段保存。"""
    raise NotImplementedError


def score_branches(models, records, cfg, cache):
    """输出各分支对每条焊缝的异常分数、观察阶段和可用状态。"""
    raise NotImplementedError


def fuse_scores(branch_scores):
    """聚合三路过程分数，再融合完整过程与照片分数，返回三阶段长表。"""
    raise NotImplementedError
