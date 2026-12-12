# RTX 5060 本地准备与训练

本地配置为 experiment.local5060.json，使用 RTX 5060 8GB、batch_size=2、BF16 和 30 轮训练。V1 在 CPU 上拟合，V2 在 cuda:0 上训练。两版共用 local5060_v1 会话划分和视觉缓存。根 config.json 继续保存用户的数据目录。

## 实际使用的 CUDA 环境

本次使用 Python 3.14、torch 2.14.1+cu130、torchvision 0.29.1+cu130。完整版本记录见 artifacts/preparation/local5060_v1/environment.json。以下命令用于新建同类本地环境，已安装的项目环境可直接使用下一节的准备与训练命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download-r2.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements-f.txt -r requirements-audio.txt av
```

## 可续跑命令

在项目根目录使用项目内的 CUDA Python 环境。

```powershell
.\.venv\Scripts\python.exe -m welding.prepare manifest --config experiment.local5060.json --workers 4
.\.venv\Scripts\python.exe -m welding.prepare cache --config experiment.local5060.json --device cuda:0
.\.venv\Scripts\python.exe -m welding.run train-v1 --config experiment.local5060.json
.\.venv\Scripts\python.exe -m welding.run train-v2 --config experiment.local5060.json
```

清单准备按焊缝保存标定结果，缓存准备按来源与配置判断已完成项，二者可重跑。训练命令会重新训练；best.pt 保留验证集 early AP 最高的轮次。

## 时间标定的含义

电信号使用 B 的通电区间检测。音频复用 C 的电信号参考和局部 RMS 能量跃迁估计，音频结束按电信号有效时长推算。视频按实际帧 PTS 采样亮度，使用最初一秒的亮度中位数加阈值检测活跃区间，并与电信号时长交叉检查。亮度门限、音频跃迁强度、检测方法和失败原因写入 alignment_report.csv。弱信号、缺失文件、未覆盖完整区间或明显时长不一致的模态保留不可用标记。

这些边界由离线规则估计，可能用到后续观测，未经过专家逐条复核。训练与早期评价均是在这些固定边界条件下进行。在线起弧检测延迟和真实缺陷发生时刻需要额外验证。

## 主要产物

- artifacts/splits/local5060_v1/ 保存冻结清单、CSV 副本、划分统计、质量问题和时间标定报告。
- artifacts/preparation/local5060_v1/ 保存基础清单和逐焊缝标定检查点。
- artifacts/cache/vision/local5060_v1/ 保存视频与照片的冻结 ResNet-18 特征。
- artifacts/input-cache/local5060_v1/ 保存 V2 处理后的 CPU 输入，避免每轮重复解码音频和检查原始视频。仅加载小组自身生成的 joblib 文件。
- artifacts/runs/local5060_v1/ 保存实验配置、V1 分类器、V2 最佳检查点、训练曲线与验证预测。

数据、时间边界、特征设置或视觉权重发生变化时使用新 split_id、cache_version、input_cache_dir 和 run_id。缓存面向不可变的数据快照。该配置按需加载 CPU 输入，不将全量频谱驻留内存。

完成模型与阈值选择后，再使用 predict --version v1 或 v2 --split test 生成测试预测，具体命令见 F-handoff.md。
