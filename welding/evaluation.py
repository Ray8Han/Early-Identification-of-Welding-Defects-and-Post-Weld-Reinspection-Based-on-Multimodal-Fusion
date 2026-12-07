"""A 工艺对照与评估接口草案。"""

def fit_process_baseline(train_records):
    """仅用 train 的材料、板厚、焊接类型和工艺设定拟合预处理与逻辑回归。
    返回可应用到 val/test 的 Pipeline。路径、会话 ID、类别均不得作为输入特征。
    """
    raise NotImplementedError


def select_thresholds(val_scores, max_fpr: float):
    """仅在验证集上按模型和阶段选满足误报目标、召回最高的阈值。
    同分同时判定；显式支持全部判正常和无法估计两种状态。返回冻结规则表。
    """
    raise NotImplementedError


def evaluate(scores, thresholds, weld_ids: list[str]):
    """核对主键唯一与跨版本样本配对，按冻结阈值在指定集合评估。
    返回逐焊缝判定和含 AP、TP/FP/TN/FN、召回、误报率及会话数的汇总。
    """
    raise NotImplementedError


def compare_review(decisions):
    """同一版本按 weld_id 配对 full 与 post_weld，核对标签一致。
    逐焊缝返回纠正漏判、消除误报、新增漏判、新增误报或未改变。
    """
    raise NotImplementedError
