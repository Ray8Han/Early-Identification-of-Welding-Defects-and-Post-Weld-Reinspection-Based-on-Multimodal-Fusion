"""A1 公共数据准备的接口草案。每个公开函数仅描述约定。"""

from pathlib import Path


def normalize_label(category: str) -> tuple[str, int]:
    """显式映射 Good→(normal, 0) 及 11 种已知缺陷→(defective, 1)。
    上游保留原始 category。空值、拼写错误和未映射标签须报告给 build_manifest。
    """
    raise NotImplementedError


def inspect_weld_files(data_root: Path, sample_dir: str) -> dict:
    """返回各过程文件的相对路径、有效照片列表和逐模态质量标记。
    记录缺失、空文件、候选文件不唯一或读取失败的原因；部分缺失仍保留焊缝。
    起弧与结束时刻由 B/C/D 核验回填，未知值留空，时间单位为秒。
    """
    raise NotImplementedError


def build_manifest(data_root: Path):
    """读官方清单，按 SUBDIRS 建 weld_id、DIRECTORY 建 session_id。
    调用标签映射与文件核验，保留官方划分和工艺字段，返回每焊缝一行的 Frame。
    列出重复 ID、会话与路径冲突、未知标签的源行，处理后再冻结清单。
    """
    raise NotImplementedError


def assign_session_split(manifest, seed: int):
    """返回附 project_split 的副本。按完整会话分组，约 70/15/15。
    固定种子与输入排序；检查会话交集、二类覆盖及原缺陷类型分布。
    官方划分保留为 official_split。无法同时满足硬约束时指出原因。
    """
    raise NotImplementedError


def summarize_manifest(manifest):
    """汇总划分、原类别、焊缝数、独立会话数、模态覆盖与质量原因。
    返回计数表和问题明细表；各模态可用率以对应集合的全部焊缝为分母。
    """
    raise NotImplementedError


def save_manifest(manifest, output_dir: Path) -> None:
    """向产物目录导出 manifest.parquet、manifest_clean.csv、split_counts.csv 和 quality_issues.csv。
    两份清单按 weld_id 对应，CSV 内照片列表用 JSON 表示，保留划分种子。
    """
    raise NotImplementedError


def records_for(manifest, split: str, data_root: Path) -> list[dict]:
    """筛选 train/val/test，解析相对路径和照片列表，按 weld_id 稳定排序。
    返回 V1/V2 共用的记录。路径缺失和时间未知保持显式缺失。
    """
    raise NotImplementedError
