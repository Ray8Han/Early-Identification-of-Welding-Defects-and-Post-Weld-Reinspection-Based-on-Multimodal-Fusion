# F · 两版融合与联合训练交接

本岗位实现位于 welding/v1.py、welding/v2.py、welding/run.py。V1 的七个分类器使用 B–E 的公开特征入口，V2 使用 B 的波形编码器、C 的声音编码器、D 的视频投影和 E 的复检头。

## 输入准备

A 提供已冻结的 splits/<split_id>/manifest.parquet，并回填经 B/C/D 核验的各路起弧与有效结束秒数。D/E 预生成同版本视频和照片缓存。F 的运行入口读取清单与缓存，调用模块时传入由 records_for 解析好的绝对路径。

C 的音频实现已合并，真实 AudioEncoder 接入 F 的联合反向传播检查通过。测试声音编码器仍用于隔离测试。RTX 5060 的准备、配置与缓存说明见 [本地训练文档](local5060-training.md)。

## 依赖与配置

Python 3.10 及以上环境安装 requirements-f.txt，D 的实际视觉提取环境另见 requirements-vision.txt。C 交付声音模块后安装其音频依赖。训练入口运行时无需下载视觉权重，直接使用缓存。

下面的实验配置另存为项目根目录 experiment.json。data_root 使用本机数据路径。split_id、cache_version 必须对应 A 和 D/E 已发布的目录，视觉配置与缓存 config.json 一致。传感器切窗使用 B 的建议初值。音频参数最终由 C 核验。配置文件中相对路径以配置文件所在目录为基准。

```json
{
  "data_root": "C:/Users/we/Desktop/intel_robotic_welding_dataset/intel_robotic_welding_dataset",
  "artifact_root": "artifacts",
  "split_id": "split_v1",
  "run_id": "run_v1",
  "cache_version": "vision_v1",
  "split_seed": 42,
  "t_early_s": 1.0,
  "max_fpr": 0.1,
  "sensor": {
    "channels": ["Primary Weld Current", "Secondary Weld Voltage"],
    "segment_s": 0.4,
    "points_per_segment": 4
  },
  "audio": {
    "n_mels": 64,
    "window_ms": 25,
    "hop_ms": 10,
    "frames_per_segment": 12
  },
  "vision": {
    "fps": 4.0,
    "weights": "ResNet18_Weights.IMAGENET1K_V1",
    "preprocess_version": "torchvision-imagenet1k-v1-rgb"
  },
  "v1": {"n_estimators": 200},
  "training": {
    "device": "cpu",
    "epochs": 30,
    "batch_size": 8,
    "num_workers": 0,
    "lr": 0.0003,
    "grad_clip": 1.0,
    "bf16": false
  }
}
```

在 H200 上可设 device 为 cuda:0，bf16 为 true。四卡可运行不同 run_id 的独立实验。单个 run_id 的发布操作按顺序执行。

## 正常入口

```powershell
python -m pip install -r requirements-f.txt
python -m welding.run --help
python -m welding.run train-v1 --config experiment.json
python -m welding.run train-v2 --config experiment.json
python -m welding.run predict --version v1 --split test --config experiment.json
python -m welding.run predict --version v2 --split test --config experiment.json
```

两次 train 命令分别只在 train 拟合，随后输出 val 预测。V2 按验证集有效 early AP 保存最佳检查点，并重载该检查点再预测。需要正常和异常两类有效 early 验证样本。训练前模型初始化和数据加载器采用 split_seed；若手动创建 WeldModel，先调用 seed_everything。

根配置 config.json 目前只存本机路径，运行训练需提供上述完整实验配置。更改配置后使用新的 run_id。运行入口检查清单会话互斥、划分与种子、缓存权重及预处理版本。阈值选择与正式指标由 A 的 evaluation.py 接收分数表完成。

## 向 A 交付

所有路径相对于 artifact_root。

| 文件 | 内容 |
|---|---|
| runs/<run_id>/config.json | 解析后的实验配置和实际视觉缓存版本配置 |
| runs/<run_id>/models/v1/branches.joblib | 七个分支分类器，逻辑回归分支包含训练集标准化 |
| runs/<run_id>/models/v2/best.pt | 模型及优化器状态、配置、最佳轮次、验证早期 AP、运行库版本 |
| runs/<run_id>/models/v2/history.csv | 各轮损失、有效训练数、跳过批次数与验证 early AP |
| runs/<run_id>/<val或test>/branch_scores.parquet | V1 七个分支的分数与可用状态 |
| runs/<run_id>/<val或test>/predictions.parquet | V1/V2 三阶段统一长表，按模型版本更新 |

预测表使用 README 的六列。每条焊缝三个阶段各保留一行，早期行携带 cutoff_s。必要模态缺失时 available=False、score 为空。无照片的焊缝保留 full 行，post_weld 标为不可用。模型文件仅加载小组可信来源的产物。

## 验收

```powershell
python -m pytest tests/test_f.py -q
```

回归覆盖手算融合、跨焊缝配对、重复主键、单类训练、训练划分检查、缺照片与缺过程流、掩码、各模块梯度、逐焊缝平均损失、无效 NaN 排除、未来输入隔离、检查点重载与预测表合并。测试训练使用合成焊缝和测试声音编码器，B/D/E 使用仓库中的真实模块。
