# 基于多模态融合的机器人焊接缺陷早期识别与焊后复检研究

机器学习与人工智能课程大作业 · 6 人 · 5 个工作日

我们用同一条焊缝回答两个问题：**焊接进行到一个预先指定的时刻，能否识别最终标为异常的焊缝？焊接结束后，再看焊后照片能纠正多少漏判，又会增加多少误报？** 为此，小组将实现两种融合方法，在相同的采集会话划分、观察时刻和测试样本上比较。

本文是开工方案。表中的模型参数是开发起点，测试结果待实验产生。组员先到[岗位认领表](#roles)填写姓名，再到[代码模块与函数接口](#api)找到自己负责的文件、函数签名和使用者。首次交付时间见[五天排期](#schedule)。

领取任务前请读 [A1/A2 交付约定](#module-a) 和 [分模块实现提示词](#prompts)。本仓库当前提供接口草案，函数体由组员实现。

## 1. 研究对象与交付范围

Intel 数据按采集会话组织，每条焊缝关联过程传感器 CSV、音频、过程视频和 5 张焊后照片。官方数据卡描述了 236 个会话，原论文统计了 4,040 条焊缝，其中 819 条标为正常。报告使用本地核验后的实际数量。标签表示实验预设的缺陷类型，缺少逐条专家复核和缺陷出现时刻的标注。因此本项目预测**焊缝级异常标签**，早期识别结果用“起弧后观察多少秒时检出了多少异常焊缝”表达。[Intel Labs 数据卡](https://huggingface.co/datasets/IntelLabs/Intel_Robotic_Welding_Multimodal_Dataset) · [原论文第 2、3 节](https://arxiv.org/html/2409.02290v1)

| 决策点 | 当时允许使用的输入 | 每条焊缝的输出 | 回答的问题 |
|---|---|---|---|
| 早期观察 | 从起弧到固定时刻 `t_early` 的过程信号、声音、视频 | 早期异常分数与判定 | 只看这段时间能识别多少异常？ |
| 完整过程 | 起弧至焊接结束的三路过程数据 | 完整过程分数与判定 | 多看后续过程带来多少收益？ |
| 焊后复检 | 完整过程与该焊缝的有效焊后照片 | 复检分数、最终判定及判定变化 | 照片在哪些焊缝上改变了结论？ |

五天内交付两版模型、工艺参数对照、统一预测与指标表，以及可回放的案例。早期实验固定一个观察点；正式报告同时给出该时刻、覆盖率和相对于完整过程的性能差异。

## 2. 两条技术路线

| 环节 | V1 · 决策级融合 | V2 · 可训练的特征级融合 |
|---|---|---|
| 电信号 | 波形统计特征 → 随机森林 | 波形片段 → 1D-CNN → 带时间的特征 |
| 声音 | MFCC 统计特征 → 逻辑回归 | log-Mel 频谱片段 → 2D-CNN → 带时间的特征 |
| 视频 | 冻结 ResNet-18 → 可见帧特征平均 → 逻辑回归 | 同一批缓存帧特征 → 可训练投影 → 带时间的特征 |
| 过程融合 | 三个独立异常分数等权平均 | 三路特征在 Transformer 中交互，再输出一个异常分数 |
| 焊后复检 | 完整过程分数与照片分类分数平均 | 完整过程特征作为查询，对照片特征做交叉注意力，再分类 |
| 训练 | 各分支分别拟合，融合权重固定 | 用早期、完整过程和复检三项损失联合更新可训练模块 |

### V1 架构图 · 各模态先分类，再融合分数

```mermaid
flowchart TB
    X["一条焊缝"] --> T["按早期时刻或完整过程截取"]
    T --> E["电信号统计特征 → 随机森林"]
    T --> A["MFCC 均值与标准差 → 逻辑回归"]
    T --> V["可见视频帧 → 冻结 ResNet-18 → 平均 → 逻辑回归"]
    X --> I["焊后照片 → 冻结 ResNet-18 → 平均 → 照片分类器"]
    Y["训练集焊缝标签"] -.-> E
    Y -.-> A
    Y -.-> V
    Y -.-> I
    E --> P["三路异常分数等权平均"]
    A --> P
    V --> P
    P --> O["早期判定或完整过程判定"]
    P -->|仅完整过程分数| R["过程与照片分数各占一半"]
    I --> R
    R --> F["焊后复检判定"]
```

虚线表示拟合各分类器时使用焊缝标签。三个观察阶段分别使用验证集确定的阈值。工艺参数对照独立评估。

### V2 架构图 · 模态编码、过程交互与焊后复检联合训练

```mermaid
flowchart TB
    X["一条焊缝：按会话划分"] --> T["按观察时刻截取过程数据"]
    T --> E["电信号片段 → 1D-CNN"]
    T --> A["声音片段 → log-Mel → 2D-CNN"]
    T --> V["带时间戳的视频帧 → ResNet-18 → 线性投影"]
    E --> TOK["128 维特征序列 + 模态编码 + 时间编码"]
    A --> TOK
    V --> TOK
    TOK --> P["过程 Transformer：2 层，4 个注意力头"]
    P --> H["过程表示 h(t)"]
    H --> C1["过程分类头：早期或完整过程 logit"]
    H -->|仅完整过程表示| R["焊后交叉注意力：过程查询照片"]
    X --> I["焊后照片 → 视觉编码器 → 每张一个特征"]
    I --> R
    R --> C2["复检分类头：焊后 logit"]
    C1 --> L["训练：早期、完整过程、复检三项有效损失"]
    C2 --> L
    Y["焊缝级标签"] --> L
```

同一过程网络对早期前缀和完整过程各前向一次。推理时对分类头的 logit 取 sigmoid 得到异常分数。

原论文分别处理声音和视频，再组合异常分数，为 V1 的后融合提供了焊接场景依据。V2 借鉴多模态时间序列通过注意力进行特征交互的思路。三路过程 Transformer、复检结构及其参数是本项目的设计，其收益由实验检验。[Intel 原论文第 3.3 节](https://arxiv.org/html/2409.02290v1#S3.SS3) · [Tsai 等，Multimodal Transformer for Unaligned Multimodal Language Sequences](https://arxiv.org/abs/1906.00295)

## 3. 数据准备与时间边界

1. **核验本地数据。** 成员 A 建立一行一条焊缝的索引。统计每类的焊缝数和独立会话数、各模态可用率、有效时长分布。成员 B 核对 CSV 列名、单位、采样间隔与通道变化范围，区分逐时刻测量值和清单中的工艺设定值。成员 C、D、E 分别核验音频采样率、视频时间戳和实际可读照片数。
2. **冻结监督学习划分。** 以 `Good=0`、其余预设缺陷为 1，保留原始类别供分组分析。按 `session_id` 分组，约按 70% / 15% / 15% 建立训练、验证、测试集，并核对三组均有正常和异常样本。以会话独立和类别覆盖为先，记下实际比例与随机种子。Intel 原论文官方训练集只有正常样本，适用于其无监督实验，本项目另存 `project_split`。[原论文表 4](https://arxiv.org/html/2409.02290v1#S3)
3. **确定早期观察时刻。** B、C、D 在训练会话中抽查起弧标志、声音能量与画面变化，记录各模态起点。根据时长和有效采样密度选择一个固定秒数，例如训练数据支持时取 1 秒。标记起弧无法可靠对齐或不足该时长的样本，记录覆盖率。设备响应可能有偏差，视频应优先使用实际时间戳。[原论文第 2.1 节](https://arxiv.org/html/2409.02290v1#S2.SS1)
4. **先划分、再截取、再提特征。** 同一会话的所有焊缝、照片、视频帧与音频片段跟随同一划分。标准化、填补和特征选择只从训练集学习。早期特征只能使用结束时间不晚于观察点的数据，包括归一化所用的统计量、频谱窗口和视频帧。类别、路径和会话编号只作索引。
5. **冻结比较样本。** 早期与完整过程对照取能够覆盖两种条件的相同焊缝，复检对照取同时具备完整过程与有效照片的相同焊缝。为每个比较集合保存 ID 列表、正常数、异常数和会话数。对各版本采用相同的缺失判定规则。

## 4. 实现与训练

### V1 · 先独立分类，再平均分数

- **电信号。** 对每个有效通道提取均值、标准差、10% 与 90% 分位数、平均绝对一阶差分。用随机森林输出异常类分数。核对不规则时间间隔后再计算变化率。
- **音频。** 按实际采样率提取 20 个 MFCC，对每个系数取窗口内均值与标准差，得到 40 维向量。使用训练集标准化参数和逻辑回归。早期样本先截声音再计算频谱。
- **视觉。** 过程视频按时间抽帧，焊后照片逐张读取。冻结预训练 ResNet-18，按其权重配套的图像预处理输出 512 维特征。视频在可见帧内平均，照片在同一焊缝内平均，再分别训练分类头。视频帧和照片共用编码器与缓存格式。[PyTorch 固定特征提取器教程](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- **融合。** 早期和完整过程分别训练对应观察条件的轻量分类器。令三路异常分数为 (s_E,s_A,s_V)，则过程分数为 `(s_E + s_A + s_V) / 3`，复检分数为 `(完整过程分数 + 照片分数) / 2`。因此照片在复检中占一半权重。各阶段分数用于排序和设阈值。
- **工艺对照。** A 用材料、板厚、焊接类型和核验后的工艺设定值训练逻辑回归。单列结果，检验仅凭采集工况可以预测标签到什么程度。

### V2 · 跨模态特征交互与联合训练

| 模块 | 建议初始实现 | 输出约定 |
|---|---|---|
| 波形编码器 | 两个 Conv1d 块，32、64 通道，归一化与 GELU，段内平均池化，线性投影。片段长度按有效采样密度确定 | 每个有效波形片段一个 128 维向量 |
| 声音编码器 | 64 个 Mel 频带，两个 Conv2d 块，32、64 通道，池化后投影 | 每个频谱片段一个 128 维向量 |
| 视频编码 | 冻结视觉骨干。初试每秒取 4 帧，从缓存的 512 维特征投影到 128 维 | 每帧一个向量，保留相对起弧的秒数 |
| 过程融合 | 每个向量加上模态嵌入和实际时间的正弦编码，拼接三路序列并加入可学习的 `[PROC]`。使用 2 层 Transformer、4 个头、128 维隐藏层、256 维前馈层、0.1 dropout | 对每个观察条件提取 128 维 `h_proc`，线性头输出过程 logit |
| 焊后复检 | 照片使用独立的 512→128 投影。完整过程表示作 Q，照片序列作 K、V，使用 4 头交叉注意力；与原过程表示残差相加，经 LayerNorm 和线性头分类 | 每条有照片的焊缝一个复检 logit |

**一次训练迭代。** 对同一批训练焊缝分别构建早期前缀和完整过程，两者共享过程网络权重；完整过程表示再与照片融合。对早期、完整过程和复检三个输出分别计算二元交叉熵（实现用 `BCEWithLogitsLoss`），每条焊缝平均其有效损失项，再对批次取均值。复检梯度可更新过程融合层和照片投影层。视觉骨干在五天版中冻结，处于推理模式，其余编码器、投影和融合模块参与训练。

**批处理与缺失。** 不同模态可有不同数量的时间片。批次用 padding mask 遮蔽补齐位置，时间戳使用片段结束时间。早期与完整过程分别执行融合。无有效照片时跳过复检，保留过程结果并记录状态；这一样本计入覆盖率统计。

**训练起点。** 使用 AdamW，新增模块学习率从 `3e-4` 起步，单卡批大小从 8–16 条焊缝试跑。先用几十条训练样本检查损失下降与梯度，再扩大数据量。以预先约定的验证集早期 AP 选择检查点，同时保存对应的完整过程和复检结果。记录随机种子、视觉权重版本、配置、单轮耗时及峰值显存。

## 5. 协作接口与联调验收

以下为约定的产物名，随实现生成。所有模块使用相同的焊缝 ID 和观察条件 `early`、`full`、`post_weld`。

| 产物 | 提供者 → 使用者 | 最少内容 |
|---|---|---|
| `manifest.parquet` | A → 全组 | 每行一条焊缝。含 `weld_id, session_id, category, y_binary, official_split, project_split`、各模态路径与质量标记 |
| `branch_scores.parquet` | F 写入，A 读取 | F 调用 B/C/D/E 的内存特征接口后统一生成。每行一个版本、焊缝、模态和观察条件，含分数与可用状态 |
| 过程编码器接口 | B/C/D → F | 批量返回 `tokens[B,N,128], end_times_s[B,N], valid_mask[B,N]`。规定 `valid_mask=True` 表示有效，F 适配框架的 padding 语义 |
| 视觉缓存与复检接口 | D → E；F ↔ E | D 交付每帧或每图 512 维特征及来源 ID。F 提供 `h_full[B,128]`，E 返回复检 logit 和有效标记 |
| `predictions.parquet` → `decisions.parquet` | F 写分数 → A 写判定 → E 读判定 | 前者保存原始异常分数，后者关联标签、冻结阈值与最终判定。第 11 节给出读写位置 |
| `metrics.csv` 与配对错误表 | A → 全组 | 比较集合、样本数、类别与会话数、指标、错误变化方向及对应焊缝 ID |

**第 1 天联调通过的标志。** 对同一条真实焊缝，四个分支能返回约定的数据，F 能执行一次前向、反向并检查可训练分支收到梯度。**第 2 天的时间边界检查**在推理模式下进行：保持早期前缀固定，替换截止时刻之后的观测和焊后照片，早期分数应在浮点误差范围内一致。

<a id="api"></a>

### 5.1 GitHub 文件归属与依赖方向

以下模块已在 `welding/` 中创建。已交付的模块保留对应公共接口，待实现的函数以 `NotImplementedError` 标记。F 的 V1、V2 及运行入口已实现，实验配置、运行命令和验证范围见 [F 交接文档](docs/F-handoff.md)。第 5.4 节给出跨模块调用顺序。

```text
welding/
    data.py        # A：清单、会话划分、样本记录、时间边界
    evaluation.py  # A：工艺对照、阈值、指标、配对误差统计
    sensor.py      # B：过程 CSV、V1 波形特征、V2 波形编码器
    audio.py       # C：音频读取、MFCC、频谱与声音编码器
    vision.py      # D：共用视觉提取器、缓存、视频读取与投影
    review.py      # E：焊后照片特征、复检注意力与案例展示
    v1.py          # F：统一拟合 V1 分类器、分数融合
    v2.py          # F：批处理、过程 Transformer、两阶段前向与损失
    run.py         # F：训练、验证与测试入口，调用 A 的评估函数
```

**合并顺序。** A 先提交数据字段和小批量样本 ID，D 尽早提交视觉缓存约定。B/C/D/E 按下表并行开发，在各自的 PR 中附上一次真实样本调用的形状或分数。F 可以先用同形状张量开发，再用同一批真实焊缝联调。若要改公共函数名、掩码含义或张量轴顺序，在同一 PR 标出受影响的调用方并同步修改示例。

### 5.2 所有模块共用的数据约定

- **样本。** `record` 是清单的一行，含唯一字符串 `weld_id`、`session_id`、标签、划分、工艺字段、四模态路径，以及三路过程文件各自的起弧偏移和有效结束时刻（秒）。路径相对于数据根目录，读取时由 A 解析。各模态读取器用本路偏移将文件时间转为相对起弧时间。
- **观察区间。** `cutoff_s` 为相对起弧的秒数，正数表示早期前缀，`None` 表示完整有效过程。传感器行或视频帧按时间戳选取，音频窗口、波形片段按**结束时刻**选取。若文件缺失、损坏或未覆盖请求时刻，读取器返回约定形状的空数组并记录原因。加载完整文件或缓存后仍执行相同的时间过滤。
- **张量。** `B` 是焊缝数，`N` 是该模态在批内补齐后的片段数，`K` 是照片数。浮点数组用 float32，掩码用 bool。单样本一条过程流用 `(values, end_times_s)` 表示。批处理后用 `(values, end_times_s, valid_mask)`；后两项均为 `[B,N]`，补齐处值为零且 mask 为 False。三个模态允许不同的 `N`。V2 编码器只改变 values 的特征维度。
- **表格。** 模态名固定为 `sensor/audio/video/photo`。阶段键用 `observation`，早期行另存数值 `cutoff_s`。完整过程与焊后行的 `cutoff_s` 为空，因此跨表关联使用字符串阶段键。V1 分数、V2 的 sigmoid 输出以及阈值均在 [0,1]；训练损失接收原始 logit。

### 5.3 公共函数清单

下列签名定义各文件需要暴露的入口。表中 `Frame` 表示 pandas DataFrame，`Array` 表示 NumPy 数组，`Tensor` 表示 PyTorch 张量；关键字参数和输出顺序按表实现。

**A · 数据与评估**

| 文件与签名 | 功能、返回与调用方 |
|---|---|
| `data.build_manifest(data_root: Path) -> Frame` | 扫描官方清单和实际文件，生成每焊缝一行的索引与质量标记。重复 ID 报错并列出冲突路径。供运行入口准备数据。 |
| `data.assign_session_split(manifest: Frame, seed: int) -> Frame` | 新增 `project_split=train/val/test`，保留官方划分，检查三组会话交集和两类标签覆盖。全员读取同一份持久化结果。 |
| `data.records_for(manifest: Frame, split: str, data_root: Path) -> list[dict]` | 筛选划分并解析路径，按焊缝 ID 稳定排序，供 V1、V2 和回放共用。 |
| `evaluation.fit_process_baseline(train_records) -> Pipeline` | 从工艺字段训练编码、标准化与逻辑回归流水线。字段名、顺序与类别编码随模型保存。 |
| `evaluation.select_thresholds(val_scores: Frame, max_fpr: float) -> Frame` | 输入已按焊缝关联标签的验证分数。按版本和阶段选阈值，判定规则为 `score >= threshold`。保留“全部判正常”的候选规则作为达标后备，表中显式记录该规则；无正常或无异常样本时返回无法估计状态。 |
| `evaluation.evaluate(scores: Frame, thresholds: Frame, weld_ids: list[str]) -> (Frame, Frame)` | 在指定比较集合应用冻结规则，返回逐焊缝判定表和 AP、召回率、正常误报率、计数表。重复主键或模型间样本不配对时指出差异。 |
| `evaluation.compare_review(decisions: Frame) -> Frame` | 在同版本内按 ID 配对 `full` 与 `post_weld`，逐条标记纠正漏判、消除误报、新增漏判、新增误报或判定相同，供 E 选案例。 |

**B/C/D/E · 四个模态**

| 文件与签名 | 输入 → 输出与用途 |
|---|---|
| `sensor.read_sensor(record, cutoff_s) -> (times, values)` | 返回相对起弧秒数 `[T]` 和实测通道值 `[T,C]`，依训练时固定的列顺序排列。B 核验 CSV 单位与采样间隔；工艺设定由 A 单独读取。 |
| `sensor.sensor_features(times, values) -> Array` | 对有效输入提取第 4 节的五项逐通道特征，输出 `[5*C]` 给 V1。 |
| `sensor.sensor_segments(times, values, cfg) -> (values, end_times_s)` | 按固定段长切窗，必要时在窗口内重采样至 L 点，返回 `[N,C,L]`、`[N]`。段末未采齐的窗口舍去。 |
| `sensor.SensorEncoder.forward(stream) -> stream` | 批量一维卷积和段内池化，将 `[B,N,C,L]` 编为 `[B,N,128]`，传递原时间和掩码给 F。 |
| `audio.read_audio(record, cutoff_s) -> (wave, sr)` | 解码、对齐和截取，从起弧开始返回单声道 `[S]` 和实际采样率；保持波形和时间一致。 |
| `audio.audio_features(wave, sr) -> Array` | 对有效音频计算 20 个 MFCC 的均值与标准差，输出 `[40]` 给 V1。 |
| `audio.audio_segments(wave, sr, cfg) -> (values, end_times_s)` | 在前缀内计算 log-Mel，按固定帧数 W 切片，返回 `[N,1,64,W]`、`[N]`。记录实际分析窗结束时间。 |
| `audio.AudioEncoder.forward(stream) -> stream` | 二维卷积和池化，将 `[B,N,1,64,W]` 编为 `[B,N,128]`，原样传递时间和掩码。 |
| `vision.encode_images(rgb_images, backbone) -> Array` | D 与 E 共用。按冻结权重的配套预处理批量编码 RGB 图像，返回 `[K,512]`；单图也保留首维。 |
| `vision.read_video_features(record, cutoff_s, cache) -> (values, end_times_s)` | 用实际帧时间戳从起弧后按固定间隔选帧，复用或生成视觉缓存，返回 `[N,512]` 与 `[N]`。缓存键包含来源、抽帧配置、预处理与权重版本。 |
| `vision.mean_features(values: Array) -> Array` | 对非空的帧或照片特征沿第 0 维平均，得到 `[512]`，供 V1 的视频与照片分类器使用。调用方先判断有效性。 |
| `vision.VideoEncoder.forward(stream) -> stream` | 将缓存帧从 `[B,N,512]` 投影为 `[B,N,128]`，保留帧时间和 mask。 |
| `review.read_photo_features(record, cache) -> Array` | 调用 D 的视觉提取器读取有效焊后照片，返回 `[K,512]`；缺图时返回 `[0,512]`。V1 与 V2 共用。 |
| `review.ReviewHead.forward(h_full, photos, photo_mask) -> (logits, valid)` | 输入 `[B,128]`、`[B,K,512]`、`[B,K]`。投影照片后只对有图行执行交叉注意力，返回 `[B]` logit 和 `[B]` 布尔标记。无效行填零，损失与评估均按标记排除。 |
| `review.render_case(weld_id, manifest, decisions, cache, output_dir) -> Path` | 接 A 的判定表和 D 的视觉缓存，生成带时间点、两版分数、阈值、复检变化与标签的案例文件，供答辩使用。 |

**F · V1 分数融合与 V2 联合训练**

| 文件与签名 | 功能、返回与调用约束 |
|---|---|
| `v1.fit_branches(train_records, cfg, cache) -> dict` | 调 B/C/D/E 的读取、特征函数。为三路过程模态分别训练 early/full 分类器，照片训练一个分类器。用 `(modality, observation)` 索引模型及其训练集预处理。 |
| `v1.score_branches(models, records, cfg, cache) -> Frame` | 对每个可用分支取标签 1 的预测分数；每行附 ID、模态、阶段、有效状态。缺失项保留记录，分数为空。 |
| `v1.fuse_scores(branch_scores: Frame) -> Frame` | 按 ID 和阶段配对三路过程分数，对齐后平均。仅用同一焊缝的 full 分数与 photo 分数计算复检。缺失必要分数时该阶段标为不可用。返回统一的三阶段分数表。 |
| `v2.make_sample(record, cfg, cache) -> dict` | 分别构建 early、full 两套过程流及照片矩阵，携带 ID、标签和阶段可用标记。共用同一截止时间规则；早期流只包含可见观测。 |
| `v2.collate_welds(samples) -> dict` | 各模态独立补齐 N 或 K，构造下节的批次结构。相同样本的三阶段始终在相同批次行。 |
| `v2.ProcessFusion.forward(encoded_streams) -> (h_proc, logits)` | 输入三种已编码的批量流。加时间与模态编码，拼接有效片段和 `[PROC]`，执行 Transformer，返回 `[B,128]` 和 `[B]`。PyTorch 的 key padding mask 取有效 mask 的逻辑反值。 |
| `v2.WeldModel.forward(batch) -> dict` | 组装三个过程编码器、共享的 ProcessFusion 与 E 的 ReviewHead。分别计算 early/full，只把 full 表示送往复检头。返回按阶段索引的 `(logits[B], valid[B])`。 |
| `v2.joint_loss(outputs, labels) -> Tensor` | 对有效项计算 logits BCE，先在每条焊缝内平均，再对有有效项的焊缝取均值。返回标量；训练入口跳过整批无有效项的批次。 |
| `run.train_v2(model, train_loader, val_loader, cfg, output_dir) -> Path` | 更新可训练参数，按验证早期 AP 选检查点，保存模型、配置、种子与训练日志，返回检查点路径。 |
| `run.predict_v2(model, loader, cfg) -> Frame` | 推理模式下对有效 logit 取 sigmoid，输出与 `v1.fuse_scores` 相同的表结构，供同一个评估函数使用。 |

### 5.4 第一次跨模块联调

F 负责协调 `cfg` 的共享字段，包括早期截止秒数、各模态切窗参数、视频抽帧率、权重及缓存版本。A 生成划分后按以下约定接线。示例假设已有 `model`、配置和缓存，展示各组 PR 合并后的实际调用顺序。

```python
# V1：训练一次，对固定验证焊缝生成三个阶段的分数
models = v1.fit_branches(train_records, cfg, cache)
branches = v1.score_branches(models, val_records, cfg, cache)
v1_scores = v1.fuse_scores(branches)

# V2：第 1 天用带标签的真实小批量验证数据接口和梯度
samples = [v2.make_sample(row, cfg, cache) for row in train_records[:4]]
batch = v2.collate_welds(samples)
outputs = model(batch)
loss = v2.joint_loss(outputs, batch["labels"])
loss.backward()
```

`batch` 的公共键为 `weld_ids`、`labels`（float32，形状 `[B]`）、`early`、`full`、`photos`、`photo_mask` 和 `stage_valid`。其中 `batch["early"]["sensor"]` 等过程流遵循 5.2 的三元组；`stage_valid` 为按阶段索引的布尔向量，主对照要求三路过程都有效，复检还要求至少一张有效照片。

V1 和 V2 统一交出长表，主键为 `(weld_id, model_version, observation)`，另含 `score, available, cutoff_s`。A 按 ID 关联标签，先在验证集调用 `select_thresholds`，再将冻结的阈值和同一比较 ID 列表传给 `evaluate`。E 用判定表调用 `compare_review` 和 `render_case`。每个版本对同一完整样本应各有 early、full、post_weld 三行。

**PR 联调时使用三种样本。** 完整焊缝用于验证三个阶段的输出和梯度。缺照片的焊缝应有完整过程分数且复检不可用。将一条完整焊缝截止时刻之后的信号与帧替换后，推理模式下的早期分数应与原值一致。三项分别检查模块接线、缺失掩码和未来信息泄漏。

<a id="roles"></a>

## 6. 岗位认领表

每人认领一项主责并填写姓名。可按“希望在答辩中讲清楚什么”来选。岗位 A 负责最终统计，E 负责演示，F 负责训练集成，三项均有独立负责人。

| 岗位 | 姓名 | 适合兴趣 | 你负责回答的问题 | 首次交接与最终交付 |
|---|---|---|---|---|
| **A · 数据与评估** | 汤明森 | 数据分析、实验设计、统计 | 两版是否在相同焊缝上比较？只用工况能预测到什么程度？ | 第 1 天上午给全组联调样本、索引与划分版本。接 F 的预测，交工艺基线、比较集合、最终指标表与数据章节 |
| **B · 过程电信号** | 曹弘涛 | 信号处理、特征工程、1D-CNN | 电流电压的水平与波动各提供什么信息？ | 给 C/D 起弧与时间轴约定，给 F 波形 tokens 和 V1 分数。交波形基线、编码器及正确或失败案例 |
| **C · 声音建模** | 廖毕城 | 音频、频谱、CNN | 哪些过程中声音提供了电信号遗漏的证据？ | 接 B 的时间约定，给 F 声音 tokens 和 V1 分数。交 MFCC 基线、声音编码器及带频谱的分歧案例 |
| **D · 视频与早期观察** | 李露 | 计算机视觉、视频处理 | 在固定早期时刻能从画面和过程数据获得多少判别信息？ | 第 1 天给 E 共用视觉提取器，给 F 带时间戳的帧特征。交视频基线、时间边界检查和早期对照图 |
| **E · 照片与复检** | 陈磊 | 视觉、注意力、案例展示 | 复检究竟纠正和引入了哪些错误？ | 接 D 的视觉特征和 F 的完整过程表示，给 F 两版复检模块。交配对案例，以及回放页面或三阶段静态演示 |
| **F · 融合与训练** | 韩铭佳 | PyTorch、Transformer、模型调试 | 两种融合方式怎样训练，在哪些焊缝上给出不同判断？ | 第 1 天定接口并接 B–E 的真实样本。交 V1 融合、V2 训练入口、冻结配置与检查点，给 A 完整预测表 |

<a id="schedule"></a>

## 7. 五天排期与算力安排

| 日期 | 数据与分支工作 | 集成与实验 | 当日验收 |
|---|---|---|---|
| **第 1 天** | A 核验划分，B/C/D 确定时间轴和早期时刻，D/E 开始缓存 | F 对接各分支，先用小批量真实数据贯通两阶段 | 交付索引、接口和一条焊缝的三阶段输出。V2 能反向传播 |
| **第 2 天** | B–E 完成各自 V1 分类器与 V2 编码器，A 检查覆盖率 | F 完成 V1，并让 V2 至少完成一轮训练和验证 | 两版均有验证预测表。时间边界检查通过 |
| **第 3 天** | B/C/D 排查错例，E 汇总复检变化，A 选阈值 | F 选择主检查点。有余量时跑固定编码器融合对照 | 当天结束前冻结模型、阈值、比较集合与测试脚本 |
| **第 4 天** | A 统一执行测试，B–E 各自核对波形、频谱、画面和照片 | F 核验模型版本与预测可复现性，E 完成回放 | 输出主表、两种方法的复检错误变化表、一条成功与一条失败案例（按实际结果选择） |
| **第 5 天** | 每人提交各自方法、图和结论，A 汇总指标，E 整理演示 | F 汇总架构与训练说明，全组按同一条焊缝串讲 | 提交可复现代码及配置、报告、答辩材料和演示 |

**资源。** 若申请到 4 张 H200，先共享一份视觉缓存，其余卡按任务就绪情况分配给声音与波形分支、V2 联调和对照实验。先测读盘、解码和一轮训练耗时，再决定并行度。单次模型训练可优先用一张卡，其余卡运行独立实验。

**延期取舍。** 若第 2 天结束时两版尚未生成验证预测，优先完成主训练和两阶段测试，案例演示采用静态三阶段图。额外随机种子、学习率搜索、视觉骨干微调和更多观察时刻留给扩展实验。

## 8. 评价协议与答辩产物

| 实验 | 比较方式 | 交付 |
|---|---|---|
| **早期与完整过程** | 对同一批焊缝分别运行 V1/V2 的早期与完整过程模型。报告异常类平均精确率（AP）、召回率、正常误报率和原始计数 | 两版 × 两个观察条件的主表，附观察秒数、覆盖率和异常占比 |
| **焊后复检** | 每个版本内部比较完整过程与复检判定，再比较 V1/V2。使用相同焊缝与同一验证误报目标 | 各自纠正的漏判、消除的误报、新增的漏判、新增的误报，以及对应焊缝 ID |
| **融合机制对照（有余量时）** | 取同一组已训练的模态编码器并冻结，用训练集分别拟合单模态头做分数平均，以及 Transformer 融合头。保持输入、数据和观察点一致 | 分析固定编码器后，特征交互是否带来收益。仅完成 V1/V2 时，结论限定为整套系统的差异 |

**阈值与口径。** 第 3 天在验证集上为每个模型、每个阶段分别选阈值，使用同一预设正常误报目标，例如 10%。可取满足该目标时召回率最高的阈值并保存。测试只应用冻结阈值，报告实际正常误报条数与比例。AP 使用连续分数计算。五天版只设一个早期报警点，因此该点的正常误报数就是早期误报焊缝数。

**交付检查。**

- [ ] 训练、验证、测试的会话无交集，每个实验都记录了可用焊缝数。
- [ ] V1 和 V2 均能对指定焊缝输出早期、完整过程、焊后复检三阶段结果。
- [ ] 保存样本划分、特征配置、随机种子、模型权重、阈值及真实运行命令。
- [ ] 可从保存的逐焊缝预测表重新生成主表和配对错误表。
- [ ] 报告区分数据集事实、工程选择和实测结论，并列出标签与观察时刻的局限。
- [ ] 六位成员各能解释一个设计决定、一项交付结果，以及一个模型判断正确或失败的实际案例。


<a id="module-a"></a>

## 9. A1 公共清洗与 A2 基线的交付约定

A1 是所有模型的数据入口，A2 是使用这份清单的第一个实验。成员 A 负责清单、划分、工艺对照与评估，B–E 交付四路特征，F 在 `v1.py` 组装 A2。依赖顺序为 **官方清单 → A1 → A2/V2 → 同一套评估**。各项均为待实现需求。

| A1 函数（data.py） | 输入 → 负责交付的内容 | 验收例 |
|---|---|---|
| `normalize_label(category)` | 原始类别 → 人类可读标签和整数标签，原始类别另存 | Good 得到 normal/0，Porosity 得到 defective/1，空字符串或未映射名称报告源行 |
| `inspect_weld_files(data_root, sample_dir)` | 单条焊缝目录 → sensor_path、audio_path、video_path、image_paths、photo_count 和逐模态问题 | 记录未发现、重复候选、空文件与已确认的解码失败；只检查过存在性的文件标为待验证。缺照片仍可参加过程评估 |
| `build_manifest(data_root)` | 官方 manifest.csv → 每条焊缝一行的 Frame | DIRECTORY 为 session_id，规范化相对 SUBDIRS 为 weld_id；识别重复路径、身份冲突与未知类别，保留 SPLIT 和工艺字段 |
| `assign_session_split(manifest, seed)` | 已核验清单 → 附 project_split、split_seed 的新表 | 同种子重排输入后仍得到相同分配；三个集合的会话互斥，均有正反两类。报告实际比例和细类覆盖 |
| `summarize_manifest(manifest)` | 清单 → 计数表、逐焊缝问题表 | 各划分焊缝数可加回总数；同一会话内的多行只算一个独立会话 |
| `save_manifest(manifest, output_dir)` | 清单 → manifest.parquet、manifest_clean.csv、split_counts.csv、quality_issues.csv | 两种格式重读后 ID、标签和划分一致，照片相对路径列表可还原 |
| `records_for(manifest, split, data_root)` | 清单、目标划分、数据根目录 → 稳定排序的样本字典列表 | 更换数据根目录即可定位文件；未知时间保持缺失，早期样本资格要等时间核验 |

**本地标签字典。** 正常类只有 `Good`。异常类为 `Burnthrough`、`Crater_Cracks`、`Excessive_Convexity`、`Excessive_Penetration`、`Lack_of_Fusion`、`Overlap`、`Porosity`、`Porosity_w_Excessive_Penetration`、`Spatter`、`Undercut`、`Warping`。原始清单核对基数为 4,040 条、236 个会话，其中 Good 819 条。以 CATEGORY 为标签来源；清洗后的增减必须能追溯到焊缝和原因。波形突变可能是缺陷证据，仅凭幅度异常不能删样本。

**清单约定。** 共同身份字段为 `weld_id, session_id, category, quality_label, y_binary, official_split, project_split, split_seed`。工艺字段沿用官方列名的小写形式。过程路径按上表命名，每路使用 `<modality>_start_s`、`<modality>_end_s` 保存文件时间轴上的起弧与有效结束时刻，供 B/C/D 核验回填。照片列表在 CSV 中采用 JSON。工艺参数、模态可用性和问题明细分别记录。缺少标签需核查，缺少单模态按实验筛选。A 保存固定比较集合的焊缝 ID，所有派生帧和窗口继承原焊缝划分。

<a id="prompts"></a>

## 10. 可直接交给开发助手的岗位提示词

每位成员复制下方公共约束，再复制自己负责的条目。各条目沿用第 5.3 节的公共签名。交付时给出修改文件、一个可复现的调用、实际输出形状或表头，以及边界用例的检查结果。

> **公共约束**　请先读 README 第 3、5、9 节、[第 11 节的配置与文件契约](#io-contract)及本岗位文件。按第 11 节指定的对象类型、路径、主键和写入方交付。训练阶段只从 train 拟合统计量；按会话划分，按焊缝预测。所有过程输入按相对起弧时间截取；缺失、未覆盖和补齐值通过有效标记传递。真实数据的单位、时间偏移和可用性需要核验并记录。

### A · 数据与评估

> **data.py**　请按第 9 节依次实现七个函数，保留输入清单与问题行的对应关系。用显式白名单映射 12 个类别，输出可迁移的相对路径。按实际焊缝数量尽量接近 70/15/15，以会话完整为硬约束；检查标签覆盖并记录种子。列出清洗前后计数、独立会话数与每类排除原因。用未知类别、重复 SUBDIRS、缺照片、相同种子重新运行四个用例验收。向全组交付清单、读入示例及一条可联调样本 ID。
>
> **evaluation.py**　请实现第 5.3 节的四个函数。fit_process_baseline 只读取 train 的工艺字段，对材料和焊接类型编码，对数值处理缺失并标准化。select_thresholds 读取关联标签的验证分数，按版本和阶段选阈值，明确同分、无双类及全部判正常时的处理。evaluate 在相同 ID 集合应用冻结规则，交付逐条判定、混淆计数和 AP。compare_review 配对完整过程和复检。用手算的小表覆盖四种判定变化、分数并列和不配对 ID，核对汇总与明细。

### B · 过程电信号

> **sensor.py**　请实现 read_sensor、sensor_features、sensor_segments 和 SensorEncoder.forward。核验实际 CSV 中 Date/Time、Primary Weld Current、Secondary Weld Voltage 的解析、单位、顺序和间隔；训练时固定通道清单。输出时间序列、V1 的每通道五项统计量、V2 的片段及结束时刻。编码器向 F 返回 [B,N,128] 和原掩码。用一个有效片段、时间不足、截止时刻之后的极端值三个用例验收。将对齐依据和有效时长交给 A。

### C · 声音建模

> **audio.py**　请实现 read_audio、audio_features、audio_segments 和 AudioEncoder.forward。读取 FLAC 的实际采样率，按已核验起点先截波形，再计算 MFCC 与 log-Mel。V1 交付 40 维特征，V2 交付 [N,1,64,W] 的片段及结束秒数；编码后返回 [B,N,128]。记录不足一个分析窗的原因。验收时固定前缀，替换其后的声音，比较早期特征是否一致；向 F 提供一次真实音频的各级形状。

### D · 视频与共享视觉骨干

> **vision.py**　请实现 encode_images、read_video_features、mean_features 和 VideoEncoder.forward。向 E 提供冻结 ResNet-18 的统一 RGB 预处理及每图 512 维输出。按真实时间戳选取可见帧，缓存来源、权重版本、抽帧配置和时刻。V1 聚合可见帧，V2 返回投影后的序列及掩码。用单帧、空前缀和缓存重读验证形状及截止时间，确认只改变未来帧时早期输出一致。

### E · 焊后照片与案例

> **review.py**　请实现 read_photo_features、ReviewHead.forward、render_case。调用 D 的编码器，为每条焊缝返回 [K,512]。只用 F 提供的完整过程表示查询有效照片，返回逐样本 logit 和有效标志。用同一批次中 0、1、多张照片检查掩码及有限数值。读取 A 的配对判定表输出案例，可回查 ID、过程与复检分数、阈值和错误变化。无照片时保留过程判定并显示复检不可用。

### F · 两版模型集成与训练

> **v1.py**　请实现 fit_branches、score_branches、fuse_scores。用训练记录调用 B/C/D/E 的特征函数，分别拟合 early/full 的三个分支和焊后照片分类器。保留预处理与类别 1 对应的分数列。三路有效时平均过程分数，完整过程再与照片各占一半。向 A 交付第 5 节定义的长表。用手算分数验证融合，并覆盖必要模态缺失、重复键和跨焊缝错误配对。
>
> **v2.py**　请实现 make_sample、collate_welds、ProcessFusion.forward、WeldModel.forward、joint_loss。早期与完整过程共享参数，分开构造可见序列；按各模态独立补齐并传递布尔掩码，仅将 h_full 送往 E。对每条焊缝的有效阶段平均损失，再对有效样本平均。用小批量检查可训练编码器的梯度、缺照片样本和整批无有效项，并验证修改未来观测或照片时早期推理结果一致。
>
> **run.py**　请实现 train_v2、predict_v2。接 A 的固定划分和 V2 的批次契约，只在 train 更新参数，按验证早期 AP 选检查点。保存模型、配置、种子及视觉权重版本。预测入口使用推理模式，对有效 logit 取 sigmoid，与 V1 保持同一表结构。验收时重载检查点重算同一批焊缝，并让 A 的 evaluate 直接读取两版结果。

<a id="io-contract"></a>

## 11. 六个模块共用的配置、目录与读写契约

本节约定未来实现使用的接口。F 负责在入口组装配置，A 负责冻结数据清单。每个实验保存一份配置快照，以便另一位成员能复现相同的输入、划分和权重。

### 11.1 路径和配置从哪里来

项目根目录的 [config.json](config.json) 保存开发环境路径。组员修改 `data_root` 为自己机器上**直接包含 manifest.csv** 的目录，`artifact_root` 为产物目录，可填写绝对路径或相对配置文件所在目录的路径。Windows 路径建议使用 `/` 分隔。

当前本机下载目录为 `C:/Users/we/Desktop/intel_robotic_welding_dataset`，其内还有一层同名文件夹，配置因此使用内层目录。开发环境路径配置与实验目录的 `runs/<run_id>/config.json` 分别承担本机路径和实验复现的职责；F 在实验快照中记录实际采用的路径与参数。

调用入口统一先读取配置，再将解析后的路径传给现有函数。以下示例从项目根目录运行，生成内存清单；写出产物时将同一 `artifact_root` 下的划分目录传给 `save_manifest`。

```python
import json
from pathlib import Path
from welding.data import build_manifest

config_path = Path("config.json").resolve()
paths = json.loads(config_path.read_text(encoding="utf-8"))
data_root = Path(paths["data_root"]).expanduser()
artifact_root = Path(paths["artifact_root"]).expanduser()
if not data_root.is_absolute():
    data_root = config_path.parent / data_root
if not artifact_root.is_absolute():
    artifact_root = config_path.parent / artifact_root
data_root = data_root.resolve()
artifact_root = artifact_root.resolve()
manifest = build_manifest(data_root)
```

| 参数 | 类型及来源 | 交给模块时的含义 |
|---|---|---|
| `data_root` | 根目录 `config.json` 提供，入口解析为绝对 `Path` | 直接含官方 `manifest.csv` 的目录。计算节点填写其挂载路径 |
| `artifact_root` | 根目录 `config.json` 提供，入口解析为绝对 `Path` | 保存清单、缓存与实验产物。相对路径以配置文件所在目录为基准 |
| `cfg` | 入口传入 `dict`，各岗位按键读取 | 公共键为 `split_id, run_id, split_seed, t_early_s, max_fpr, sensor, audio, vision`。后三项为子字典，分别含 `channels/segment_s/points_per_segment`、`n_mels/window_ms/hop_ms/frames_per_segment`、`fps/weights/preprocess_version`。F 将 B/C/D 核验后的具体值写进快照，所有时刻使用同一 `t_early_s` |
| `cache` | 传给 D、E、F 的绝对目录 `Path` | 指向下表同一份已确定版本的视觉缓存。D 负责共用缓存格式与编码函数，E 调用它处理照片。F 在运行前协调 D/E 预生成；训练和评估期间按键只读，缺项列出来源 ID 交回 D/E |
| `output_dir` | 调用方传入目标目录 `Path` | 调用 `save_manifest` 时指向划分目录，调用 `train_v2` 时指向 V2 模型目录，调用 `render_case` 时指向案例目录 |

清单内所有文件路径相对 `data_root`、以 `/` 分隔。A 的 `records_for` 统一将其转为绝对 `Path` 或 `None`，照片转为 `list[Path]`，缺图为空列表；B–F 直接读取这些值。同一划分优先读取 Parquet；CSV 用于人工核查和交换。成员在另一台机器上复用已冻结的清单，以本机的 `data_root` 解析。Git 已忽略 `artifacts/`，跨机协作需挂载同一个共享产物目录或复制相应的版本目录。

### 11.2 文件由谁写、谁读

下表路径均相对 `artifact_root`。`S = splits/<split_id>/`，`R = runs/<run_id>/`；两版模型的同轮对照共用 S 和 R。调整清洗、时间边界或划分时分配新 split_id；变更实验配置时分配新 run_id。

| 位置 | 写入方 → 读取方 | 内容与用途 |
|---|---|---|
| `S/manifest.parquet`、`S/manifest_clean.csv`、`S/split_counts.csv`、`S/quality_issues.csv` | A → 全员 | 第 9 节规定的冻结数据，含 B/C/D 提供的时间字段 |
| `cache/vision/<cache_version>/<video或photo>/<weld_id>.npz` | D/E 共用 D 的格式 → E、F | 每条焊缝一个模态文件。video 含 float32 的 `values[N,512]`、`end_times_s[N]`；photo 含 `values[K,512]` 和同序的相对 `image_paths[K]`。版本标识覆盖数据快照、时间标定、权重、视觉预处理及抽帧率，weld_id 内的 / 保留为子目录 |
| `R/config.json`、`R/models/v1/branches.joblib`、`R/models/v2/best.pt` | F → F、A | 配置快照含 split_id、cache_version、权重与训练配置。V1 保存分类器及预处理，V2 保存选定检查点 |
| `R/<val或test>/branch_scores.parquet`、`R/<val或test>/predictions.parquet` | F → A | 前者为 V1 分支结果；后者合并 V1/V2 三阶段分数 |
| `R/thresholds.parquet`、`R/<val或test>/cohorts/<cohort_id>.csv` | A → A、E | 验证集冻结的判定规则；每个比较集合的唯一 weld_id 列表 |
| `R/<val或test>/decisions.parquet`、`metrics.csv`、`review_changes.csv`（均在该划分目录内） | A → E、全组 | 带标签的判定、分组指标、复检变化；每行保留比较集合 cohort_id |
| `R/cases/` | E → 全组 | 回放或静态案例，依据同一 run_id 的判定和配置生成 |

### 11.3 评估表与交接验收

在单次运行、单个划分内，F 的分支表主键为 `(model_version,weld_id,observation,modality)`，融合预测主键为 `(model_version,weld_id,observation)`。两表都提供 `score,available,cutoff_s`。分数为浮点，可用状态为布尔；不可用时分数为空。照片分支使用 `modality=photo, observation=post_weld`。A 用 weld_id 从冻结清单关联 y_binary、session_id、project_split，并校验每条预测只匹配一条样本。阈值表按 `(model_version,observation)` 关联，含 `rule,threshold`；rule 取 `threshold/all_normal/unavailable`。仅 threshold 规则使用数值阈值。A 输出的 decisions 增加 cohort_id、标签、实际阈值规则及 decision；E 先选同一 cohort_id 再配对 full 与 post_weld。

**一次交接验收**：A 发给 B–F 一个 split_id 和 weld_id；各人换成本机 data_root 后，从同一清单找到该焊缝。D/E 写入的缓存由 F 重读，视频时间和照片路径顺序逐项对应。F 给 A 一个 run_id，A 据此读取验证分数、冻结阈值、读取测试分数并生成判定。E 仅凭 run_id、cohort_id 与 weld_id 找到同一条焊缝的判定和案例输入。任一步需要组员手工猜目录、重做划分或重命名文件，就记录为交接未通过。

## 12. C 岗声音建模交接

```powershell
python -m pip install -r requirements-audio.txt
python -m unittest discover -s tests -v
python -m welding.audio_experiment --data-root "C:/0-Room4Brycen/dataset/intel_robotic_welding_dataset" --output artifacts/audio_c_final --cutoff 1 --seed 42 --workers 8
```

`welding.audio` 直接使用 `record` 中的绝对 `audio_path` 和文件时间轴上的 `audio_start_s`、`audio_end_s`。声音按 FLAC 的实际采样率解码并混合为单声道。前缀从起弧开始，先切波形，再计算频谱。默认 25 ms Hann 窗、10 ms 帧移、64 个 Mel 频带，无居中补齐。音频缺失、时间未对齐、请求时刻未覆盖时返回空波形。少于一个完整分析窗时 MFCC 为空，少于 32 个完整频谱帧时默认没有 token。独立实验在 `audio_alignment.csv` 记录不可用原因。

- **V1** 对 20 个 MFCC 分别计算跨帧均值和标准差，拼接为 40 维焊缝特征。训练集拟合标准化和逻辑回归，early 和 full 各自训练。F 可读取 `branch_scores.csv` 的 `modality=audio` 行，或从 `audio_models.joblib` 按 `early/full` 加载模型，将 `audio_features(wave, sr)[None]` 传入 `predict_proba`，取 `classes_ == 1` 对应的列。空特征对应 `available=False`。
- **V2** 调用 `audio_segments(wave, sr, cfg)`，按 W 个完整频谱帧分段，时间为相对起弧的分析窗结束秒数。批处理得到 `(values, end_times_s, valid_mask)` 后交给 `AudioEncoder`。CNN 输出 `[B,N,128]`，补齐处为零，时间和布尔掩码原样返回。CNN 参数由 F 在联合训练中更新。
- **真实样本** `burnthrough_weld_5_10-16-22_Butt_Joint/10-16-22-0080-02` 的试验音频起点为 4.75 s。1 s 输入为 16,000 采样点，MFCC 为 `[40]`，频谱为 `[3,1,64,32]`，结束时刻约 0.335、0.655、0.975 s，编码结果为 `[1,3,128]`。固定时间字段并替换后续波形后，早期特征逐元素一致。真实样本的 CNN 反传产生了非零梯度。

独立实验使用 `DIRECTORY` 分组，并按缺陷类别划分训练、验证、测试会话。给定团队的 `--split-manifest` 后，直接读取其 `weld_id` 和 `project_split`，有 `audio_start_s`、`audio_end_s` 列时也使用其时间字段。当前试跑基于 CSV 电流活动和 FLAC 的局部能量上升估计起弧，以电流活动时长估计音频结束。具体做法是在电信号起点前 3 s 到后 1 s 范围内，搜索 50 ms RMS 窗的显著能量跃迁。跨设备时钟未独立标定，且离线对齐可能查看截止点后的观测。试跑结论适用于固定离线边界，实时结果需要经 B 的起弧规则复验。

`metrics.csv` 包含单分支 AP、阈值、TP、FN、FP、TN。各阶段各模型的阈值只在验证集选择，目标正常误报率上限为 10%。`config.json` 中的 `paired_test` 在两路均有效的同一测试焊缝上计算 AP 和判定计数。`cases.csv` 索引四种分歧的代表案例及其 log-Mel、电流、电压对照图。测试案例使用焊缝级标签，可观察频谱与波形的差异，缺陷发生时刻未经标注。

本次分组得到 2,826 条训练、577 条验证、637 条测试焊缝，分别来自 165、35、36 个互斥会话。4,040 个 FLAC 文件头均为 16 kHz。90 条的声音起弧跃迁低于本实验阈值，7 条缺可用电信号参考，另有 5 条的声音未覆盖估计的完整过程。1 s 声音覆盖率为 97.6%（3,943/4,040），完整过程为 97.5%（3,938/4,040）。

| 双路均有效的测试阶段 | 焊缝数 | 声音 AP | 电信号 AP |
| --- | ---: | ---: | ---: |
| 起弧后 1 s | 613 | 0.847 | 0.931 |
| 完整过程 | 613 | 0.863 | 0.940 |

在 1 s 测试点，495 条异常焊缝中，声音单独检出 73 条，电信号单独检出 129 条。118 条正常焊缝中，声音单独误报 16 条，电信号单独误报 7 条。声音总体 AP 较低，分歧仍为多模态融合提供了可检验的样本。

- **烧穿 `10-16-22-0080-02`**（`case_1.png`）。声音异常分数 0.992，电信号分数 0.340。早期频谱可见多次短促的宽带能量增强。电流与电压在 1 s 内各约十个采样点，电信号基线也只使用这些点的统计量。
- **飞溅 `09-23-22-0022-09`**（`case_3.png`）。声音分数 0.194，电信号分数 1.000。早期电流先接近零、再上升，电压随后下降。该样本由电信号基线检出。
