# D 基础视觉接口交接

当前提交只包含不需要 A 实际上游输入、可以用合成数据独立验证的通用接口与编码器。数据集批处理入口、真实时间核验、正式缓存生成流程和 E/F 联调工具均暂缓提交。

## 当前文件清单

- welding/vision.py：冻结 ResNet-18、V1 均值聚合、V2 视频投影、通用缓存读写函数。
- tests/test_vision.py：合成数据测试，不依赖 A 清单、真实数据或权重下载。
- tests/conftest.py、pytest.ini：独立的项目测试临时目录与缓存配置。
- requirements-vision.txt：运行与测试依赖。
- README.md、本文、.gitignore：接口说明和本地数据排除规则。

prepare_vision.py 及时间核验、证据图、全量交付检查脚本保存在本机被 Git 忽略的 artifacts/deferred/welding/，依赖这些脚本的测试也已拆出。它们不属于本次提交。缓存、权重和本机报告同样不纳入提交。

## 安装与测试

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-vision.txt
.\.venv\Scripts\python -m pytest tests/test_vision.py -q
```

核心测试共 25 项，使用确定性小骨干和生成的无损视频，验证形状、掩码、梯度、时间截断、未来输入隔离、冻结 BatchNorm、图像分批与顺序、缓存往返和来源校验。测试不下载预训练权重，也不需要 A 的数据文件或清单。

## README 约定的四个接口

| 接口 | 契约 |
|---|---|
| encode_images(rgb_images, backbone) | 对 PIL 图像或 uint8 HWC RGB 数组编码，输出 float32 [K,512]；单图保留首维，空输入为 [0,512] |
| read_video_features(record, cutoff_s, cache) | 从已生成缓存获取可见帧，返回 float32 [N,512]、[N]；未知边界、缺失、损坏或未覆盖时返回空数组并记录原因 |
| mean_features(values) | 对非空 [N,512] 沿第 0 维平均为 [512]，供 V1 使用；调用方先判断可用性 |
| VideoEncoder.forward(stream) | 将 [B,N,512] 投影为 [B,N,128]，原样传递 [B,N] 时间与 bool 有效掩码 |

encode_images 兼容原来的两个位置参数，额外支持 batch_size 关键字（默认 32），可分批消费图像列表或生成器，限制每批预处理与推理输入的大小。完整输出矩阵仍占用相应内存。

骨干使用 ResNet18_Weights.IMAGENET1K_V1 及其配套 RGB 预处理，冻结参数并保持 eval；推理采用 inference_mode，不更新 BatchNorm 统计量。图像编码不从项目数据拟合统计量。BGR 图像须由调用方先转为 RGB。

VideoEncoder 保留可训练的 512→128 线性层。valid_mask=True 表示有效，补齐 token 输出为零，空序列保留 [B,0,128]。三个输入必须位于同一设备。时间编码、模态编码和 Transformer 属于 F 的 ProcessFusion；E 的照片投影使用独立参数。

## 独立调用示例

```python
import torch
from welding.vision import VideoEncoder

# 合成输入，用于验证接口；不代表真实焊缝时间或模型效果。
values = torch.randn(2, 3, 512)
times = torch.tensor([[0.0, 0.25, 0.5], [0.0, 0.0, 0.0]])
valid = torch.tensor([[True, True, True], [True, False, False]])
tokens, times, valid = VideoEncoder()((values, times, valid))
assert tokens.shape == (2, 3, 128)
```

load_backbone 可供 D/E 共用。首次加载真实骨干时会获取官方权重，weights_dir 可指向 artifacts 下的本地目录。read_photo_cache 是给 E 的通用只读辅助函数，返回同序的 [K,512] 特征和相对照片路径，不替代 E 的复检模型。

## 通用缓存契约

缓存格式按 README 第 11 节实现，可由合成数据验证：

```text
artifacts/cache/vision/<cache_version>/
  config.json
  video/<weld_id>.npz
  photo/<weld_id>.npz
```

video 保存 float32 values[N,512]、end_times_s[N]，额外保留 float64 exact_times_s 做精确截止过滤。photo 保存 float32 values[K,512] 和同序的相对 image_paths。metadata 为 JSON 字符串，记录来源、配置、文件属性、SHA256 和问题；读取禁用 pickle。

initialize_cache、prepare_video_cache、prepare_photo_cache、read_photo_cache 等属于可独立测试的库函数，供后续上游接入。它们的合成测试通过，不代表真实数据标定或正式缓存交付已经完成。

## 等待上游后再开展

A 提供统一索引、模态路径、会话划分和联调样本 ID 后，再按训练会话核验视频边界，与 B/C 统一口径，交 A 汇总冻结；随后生成正式缓存并与 E/F 联调。

record 中的过程路径应为绝对 Path，video_start_s、video_end_s 使用视频文件时间轴秒数。未知边界保持缺失，不能用文件 0 秒代替起弧；pending/candidate/unverified 状态也不能用于正式读取。读取器始终按相对起弧的 cutoff_s 过滤，None 表示完整有效过程。

本次提交不包含真实数据批处理命令或实际核验结果。



## Windows 测试目录配置

pytest.ini 将测试发现范围设为 tests，并把 pytest 缓存放到 artifacts/pytest-cache。tests/conftest.py 为每次测试分配 artifacts/pytest-tmp/run-* 独立目录，避免共享 Windows 临时目录的权限冲突；显式传入 --basetemp 时仍尊重调用方的选择。

文档中的测试命令保持不变。临时文件和缓存已被 artifacts/ 的 Git 忽略规则覆盖，不纳入提交。当前环境复测结果为 25 passed in 13.44s，无警告或错误。


## 缓存来源校验

视频续跑检查与读取均校验显式提供的 video_source_id。照片输入快照包含文件属性与 SHA256，解码失败的文件也记录摘要；文件修复后即使大小和修改时间不变，也会触发缓存重建。旧照片缓存缺少输入摘要时，续跑检查会要求重新生成。

来源摘要校验需要读取文件内容，会产生额外 I/O；正式数据的吞吐表现待上游输入就绪后测量。
