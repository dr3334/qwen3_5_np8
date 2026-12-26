---
name: mtk-llm-sdk342
description: 在 MediaTek MTK LLM SDK 3.4.2 中新增、移植或优化语言与图文模型，配套 NP8 ncc-tflite 和 llm_cmdline_tool 1.9.2 uSDK。用于模型注册、权重映射、W4A16、Prefill 与 Decode 定形、缓存和 CLI runtime 联调、合图及板测。适用于新架构以及 LFM2.5、Qwen3.5 Dense 的扩展。
---

# MTK LLM SDK 3.4.2 模型扩展

先根据真实权重、算子与状态决定需要扩展的层次。对新模型先建立最小可运行路径，再逐项优化。已有模型按具体故障进入对应步骤。只要求复盘或文档时读取源码和已有记录，避免重编译或启动板测。

## 1. 判断改动范围

| 看到的情况 | 先做什么 | 何时继续扩展 |
|---|---|---|
| SDK 已有同结构实现 | 对照计算顺序、权重键、位置编码、缓存和 tokenizer，尝试复用 | 数值或接口确有差异时只覆盖差异部分 |
| 新结构仍能用标准 K/V | 实现配置、建模与注册，保留通用 PTQ、定形和 CLI | 按最早失败的步骤补映射或端口处理 |
| 有因果卷积、滑动窗口 | 推导每层必须跨步保存的值和顺序，检查现有缓存是否装得下 | 如能无损映射，保留通用运行时。否则新增状态端口 |
| 有独立递归状态、异构层 | 分开定义每种状态的读写者和更新规则，先做可对照的 CPU / DLA 分段 | 通用定形或 CLI 无法表示时扩展相应入口 |
| 有视觉或其他编码器 | 先验纯文本。用参考特征隔离语言侧，再接真实编码器 | 预处理、位置、特征合并和注入分别验证 |

### 适配前记录

- 本项目默认 Converter 8.16.0，来自 NP8 8.0.11 build20260211 发行包的 offline_tool。8.13.0 只作历史对照。核实 SDK 3.4.2 发行 wheel、实际导入位置、Converter、NP8、NCC、CLI 1.9.2、目标芯片和 ABI。基于发行包新建独立 overlay。保留原始 SDK、虚拟环境、设备部署和已有实验。独立参考实现与 SDK 依赖分开。
- 记录模型仓库、修订、配置和权重哈希。单文件核对张量键，分片核对索引、实际文件、重复或缺失的键。区分原始 `model_type`、SDK 注册标识、Python 文件名和部署名称。配置差异写到工作副本。
- 读顶层及嵌套配置，检查层序、Dense / MoE、隐藏宽度、Q/K/V 头数和独立头维、归一化与 epsilon、门控、RoPE、卷积、共享词表和有效词表范围。遇到专家路由单独设计，禁止靠修改标识把 MoE 送进 Dense 路径。
- 每种状态列一行，写清 `层号 / 语义 / 输入输出序号 / 形状与轴序 / 类型与量化 / 实际字节和步幅 / 有效长度 / reset / 跨图传递`。静态块宽记为 T，上下文容量记为 C。按目标选择，案例用了 128t、1t、1024c。

## 2. 在 SDK 中接入

以下相对路径从 `mtk_llm_sdk/` 开始。新架构优先核对四个核心文件，已有支持只改必要部分。扩展点按实际差异另列。

| 文件 | 具体实现 |
|---|---|
| `models/llm/configuration_<model>.py` | 直接继承 `BaseLLMConfig` 或经 `CommonConfig` 继承。从 kwargs 解析并检查形状和层序。定义 `fc_names` 的 attn、mlp、tail，设置 `norm_names`、`embedding_key` 及特殊层的投影名。 |
| `models/llm/modeling_<model>.py` | 按真实结构实现或继承 Attention、替代算子、MLP、Decoder、Chunk、Tail 的初始化和 forward。Chunk、Tail 分别满足 `BaseModelChunk`、`BaseModelTail` 接口。保留全局层偏移、残差顺序和最后有效行。 |
| `utils/const.py` | 注册 `SUPPORTED_LLMS`。仅在引入新 tokenizer 时扩展 `SUPPORTED_TOKENIZERS`。 |
| `utils/utils.py` | 逐一打通 `get_normalized_config`、`resolve_llm_class`、`resolve_tail_class`。核对 `get_tokenizer`，优先复用兼容实现，确需新增则在 `tokenizers/` 实现并注册。 |

1. 权重名不同就检查 `_generate_default_state_dict_mapping`，按 `{诊断名: {模块参数键: 原始权重键}}` 建表。优先精确命中，后缀匹配须唯一。核对张量形状、转置、打包顺序、共享 embedding、可选 bias 及未消费权重。
2. Chunk 和 Tail 都要实现或继承 `get_jit_trace_inputs` 与 `get_ptq_inputs`。前者返回与 forward 顺序、形状和 dtype 一致的张量元组。后者返回 `(input_shapes, input_value_ranges, calibration_data_generator, evaluation_data_generator)`。按调用点提供可重复取批的生成器，范围可逐输入指定或用 `None` 由校准估计。实际读取校准和评估各一批。
3. 通过 SDK 入口解析模型，核对类名。用同一聊天模板核对中文、英文、换行、特殊标记、BOS/EOS、停止 ID 和图像占位。出现分词器类名警告时对比实际 ID，防止重复加 BOS 或模板。

### 注册自检

在 SDK Python 3.10 的新进程里执行。`SDK_OVERLAY` 指包含 `mtk_llm_sdk` 的目录，放在 `PYTHONPATH` 首位。`SDK_CONFIG` 指已适配的 JSON，`SDK_ID` 为预期注册标识。使用普通 Python 模式以启用断言。代码检查默认 Tail 路径，特殊 Tail 按实际配置传参。注册通过后继续验证权重与数值。

~~~python
import inspect
import json
import os
from pathlib import Path
import mtk_llm_sdk as sdk
from mtk_llm_sdk.models.configuration_base import BaseLLMConfig
from mtk_llm_sdk.models.modeling_base import BaseModelChunk, BaseModelTail
from mtk_llm_sdk.utils.const import SUPPORTED_LLMS
from mtk_llm_sdk.utils.utils import get_normalized_config, resolve_llm_class, resolve_tail_class

overlay = Path(os.environ["SDK_OVERLAY"]).resolve()
cfg = json.loads(Path(os.environ["SDK_CONFIG"]).read_text(encoding="utf-8-sig"))
key = os.environ["SDK_ID"]
assert sdk.__version__ == "3.4.2" and Path(sdk.__file__).resolve().is_relative_to(overlay)
assert key in SUPPORTED_LLMS and cfg["model_type"] == key
config = get_normalized_config(cfg, "llm", verbose=False)
chunk = resolve_llm_class(config)
tail = resolve_tail_class(None, config)[1]
assert config.model_type == key and isinstance(config, BaseLLMConfig)
for cls, base in ((chunk, BaseModelChunk), (tail, BaseModelTail)):
    assert issubclass(cls, base) and not inspect.isabstract(cls)
    assert all(callable(getattr(cls, m, None)) for m in ("forward", "get_jit_trace_inputs", "get_ptq_inputs"))
print(key, type(config).__name__, chunk.__name__, tail.__name__, sdk.__file__)
~~~

## 3. 先验浮点与缓存

- 选覆盖每种层和层间交界的最短 Chunk，再测 Tail 和整模。使用相同 token 与位置对照独立 FP32 参考、SDK eager 和 JIT。检查中间输出、状态、最后有效行 logits、最大绝对误差、相对 L2、余弦及 top-1。检查非有限值。记录阈值来源。
- 用同一序列做整段参考与分块 Prefill 加多步 1t，包含非零初始状态、短首块、跨块、切换后的第二步和重置。按容量选 `1、T−1、T、T+1、C−1` 等边界，给生成留空间。补位行不更新状态。对有衰减的递归，补位必须保持原状态。
- 先固定相同历史定位数值误差，再独立自由生成验证任务质量。首个分叉记录位置、前两名 ID 和分差。单个输出相同不能证明状态正确，回归 ID 相同也不能证明答案正确。

## 4. W4A16、定形和 NP8 编译

更换转换器时，先隔离 Python 环境并记录 wheel 和依赖。用相同权重、校准集和目标分别做一次重新量化，再固定 W4 参数重做合图。区分重新量化、合图和运行库的影响。记录首处分叉，检查 SiLU 周围的量化与反量化。复编 DLA 可能有不同哈希，按上板清单发布。

1. 用真实输入采集投影激活，覆盖短长上下文、任务语言和非零缓存。图文模式另覆盖图像。校准、选层和留出评估分开。优先 W4A16，归一化、Softmax、衰减、累加、状态或敏感投影按误差做 FP16、FP32 或局部 W8 对照。
2. 先走 SDK 的浮点推理、校准数据、`ptq.py` 和 `shape_fixer.py`。有异构状态时明确哪些步骤需特化。尽量从同一量化结果导出 Prefill 和 Decode。逐张量核对 W4 打包、量化轴、尺度、零点、偏置及状态。直接复用的整数缓存须在生产端与消费端有一致的数值解释，差异需显式转换并复验。
3. 核对导出的 TFLite 输入输出和量化元数据。通过 NP8 `ncc-tflite` 分别编译，按目标检查 `--show-io-info`、`--show-exec-plan`，验证纯 MDLA 图时用 `--disallow-bridge`。保存完整命令、计划、目标、步骤、哈希、编译耗时和体积。诊断失败先拆到最小节点，保留输入和正确对照。
4. 用 uSDK 查询端口的真实字节、对齐及步幅。尤其检查 `--suppress-input`、`--suppress-output` 后的小维度。先回放真实单层输入，再运行整模。NCC 的步骤数、DLA 文件数、每次请求的提交数分开统计。

## 5. CLI 1.9.2 和性能优化

- 优先保留发行版 `main` 和通用运行时。核对 YAML、分词器、embedding、形状、缓存类型、补位方向、mask、DLA 路径、`libmtk_llm.so`、`libneuron_adapter.8.so`。使用匹配的 uSDK 构建和 `NeuronUsdkExecutor`，核对库来源、ABI 与设备包指纹。
- 需要分派时查 `cli192/jni/prebuilt/src/mtk_llm.cpp`。校验模型标识和端口清单，分别处理 init、推理、形状切换、缓存长度、reset 和 release。避免只凭隐藏宽度选择模型。明确区分原版 main、扩展库、修改过的入口和诊断程序。
- 从提交日志画出 CPU 必须读取或改写的边界。先融合连续投影、残差、归一化与 MLP，再尝试跨层连接。分开测算子替换、合图、缓冲共享、重校准和性能窗口。只要状态读写有重叠风险，先用独立输入输出作对照，逐步比较复制、双缓冲交换和固定回连。
- 若有视觉，关闭时跳过视觉加载、编译与推理。开启时核对像素、缩放、归一化、patch 顺序、空间合并、投影、位置和 embedding 注入。同一问题按图片 A、B、A 回放，选预期答案不同的图片，核对特征、答案及重置。每个请求按真实编码次数计时。

## 6. 两条已走通的路线

以下数字只适用于该样机与对应部署。新型号重新从配置和图清单推导。

### LFM2.5-230M　从通用缓存到紧凑缓存

- 原权重标识 `lfm2`。核对层序和维度后，工作副本 `sdk342/scripts/lfm25_eval.json` 使用 `lfm2.5`，更新副本的 `weight_dir`。配置与建模文件后缀为 `lfm25`。注意外部 `out_proj`、`feed_forward.w1/w3/w2` 到内部 o、gate/up/down 的映射。使用 `pretrained_fast`。
- 14 层中 8 层 ShortConv、6 层 GQA。`Lfm25ShortConv.forward` 将输入投影拆成 B、C、x，保存的是 `B*x`。三抽头因果卷积读取最后两帧，再乘门控 C 并输出投影。导出路径把 1024 通道按 512+512 拆成两组 8×64，借用该层 K/V 槽位。核对实际 JIT 分支和返回值，避免误读旧注释。用 `sdk342/scripts/check.py` 对照一次 138t 与 128t 加十步 1t。
- `ptq.py` 为不足两帧的历史左补零。`shape_fixer.py` 用实际 Attention 层补齐卷积未使用的共享输入类型与尺度。`utils/quantized_model_utils.py` 沿切片和拼接对齐缓存量化参数，到乘法停止。案例里首个 Attention 在下标 2，项目在该分支只为 LFM2.5、Converter 8.16.0、NP8 放行新定形路径。PTQ 入口使用单独的版本预检和 --skip_check --np_compat 8，避免将此兼容做法推广到其他模型。配置同级需能读取权重和 embedding_fp16.bin。
- `cli192/config.yaml` 配合 INT16 cache、split mask 和右补位。`neuron_usdk_executor.cpp` 使用 DMA 分配器。保留通用 `mtk_llm.cpp` 和 main。`cli192/tools/board_np8.py` 的五组回归读取已有 token ID，能复核执行结果，另测原始文本分词与回答质量。

#### 将可验证的优化迁移到新模型

1. 先固定调度和测量区间。对每种 CPU 掩码分别比较独占、共享权重。用 NP8 的 `extract-shared -e intersection` 成对提取 Prefill 与 Decode 的静态数据，检查新端口、哈希与配置。重编译后重新配对。对持续测试逐段记录 PowerHAL 申请、续期和释放回调。Titan 1 的 `taskset f0` 对应性能核 4 至 7，本次测试申请 30000 ms、每 25000 ms 续期。其他设备先核对拓扑与授权。
2. 在 CLI 1.9.2 的独立构建目录比较 debug 和 Release。分别计量 `NeuronExecution_compute`、偏移输入绑定、缓存追加、选词、分词和形状切换。compute 的时间包含等待。直接扫描未缓存 DMA 内存时先做真机对照。LFM 的 NEON 直读比原选词慢，未采用。
3. 给只读短历史的卷积保留实际窗口，注意力单独使用环形缓冲区。每个缓存分别核对轴序、量化尺度、分配尺寸、有效写入长度和 reset。LFM 的快速版将 16 路历史紧缩为两帧，将 12 路注意力保留为 1024c。地址偏移绑定从 28 次降至 12 次。每步计算仍提交一次。CPU 更新短历史有成本，单独记录。
4. 只要最后有效行时，可在最终归一化与词表投影之前选行。右补齐需运行时给出有效位置。LFM 案例把 INT16 选择向量附在 cos 尾部，图内先切出完整 cos，再做单行选择。验证 1、T−1、T、T+1、跨块及满窗。区分已处理数量可等于 C 和绝对位置只能到 C−1。
5. 仅对贪心生成尝试图内选词。先裁掉对齐词表项，用最小子图确认 MDLA 的轴长和结果类型。单次 ArgMax 遇到 8192 上限时，本机将 64402 项连续分为 26×2477。先做组内 ArgMax、ReduceMax，再对各组最高分做 ArgMax，输出 27 个 INT32。CPU 只读组号与组内偏移。对全最小值、跨组平分、末项和填充区污染做差分验证。需要采样或完整分数时保留原路径。
6. 此例为 LFM2.5-230M、8.16.0、W4A16、128t/1t、1024c 的独立 CLI 扩展。原版 main 与完整分数包配套，快速入口与紧凑缓存、索引输出及共享权重配套。项目内见 `lfm2.5` 分支 `FAST.md` 和 LFM-007 至 LFM-016。逐次使用隔离临时目录，先归档源码指纹、端口、原始日志、清单及复算结果，回收本轮中间图、编译副本和板端临时目录。

7. 先确认每阶段的计算提交次数，再拆开量首段输出、切入和回切。可以先输出 Prefill 的首 ID，再切入 Decode。每个 uSDK 执行对象独立保存有效绑定，验证多轮请求和 reset。LFM 的 1024c 流式版作为低延迟选项，现有吞吐路径保持默认。
8. 输入和生成预算较小时，可用同一 PTQ 定形较短缓存。成对编译并重新核对 W4、缓存量化、真实端口及运行库容量。用相同运行策略比较长短包，另测满窗、零步和超窗拒绝。上下文预算包含聊天模板和已消费位置。

### Qwen3.5-0.8B Dense　显式管理异构状态

- 在 128t → 1t 定形中，8.16.0 全连接层可能直接保留三维输出。检查 keep_dims、input_axis=-1、批量与时间维，只有存在 Reshape 时才改其形状输入，禁止按内容盲改常量。
- 注册 `qwen3_5`，解析顶层和 `text_config`，避免误用内层标识。配置与建模文件后缀为 `qwen35`。核对 Q/K 归一化、部分 RoPE、门控、RMSNorm 权重偏移及词表绑定。`inference_float.py` 与 `ptq.py` 有本模型专用分派。
- 18 层 Linear 各持有三帧原始 QKV 历史和一份 `[16,128,128]` 状态矩阵，6 层 Full Attention 各持有 K/V。`cli192/runtime/cache.h` 分别处理。`q35_fusion.py` 把卷积展开为切片、乘加与 SiLU，再合并输出投影、残差和 MLP。`q35_chain.py` 跨层合并至 CPU 递归边界。
- `q35_recurrent.py` 将逐步更新放入 Decode 图。对实际首层同时比输出和下一步状态。历史双向广播外积出现数值错误，矩阵乘法作对照，正式路径显式 Tile 后单向广播。`v21` 是先衰减再联合读取 K/Q，仅有首层回放。`paired_raw` 先读原始 S 再缩放投影，仍待验证。代数等价不能证明硬件访存次数。
- `q35_prefill.py` 用分块下三角求解并对照逐 token 递归。隔离已知溢出的高次幂旧图。`prefill.h` 和 `recurrent.h` 分别校验实际端口。当前 128t 图 55 入 53 出，1t 图 53 入 53 出。每块一次与每步一次仍含 CPU 缓存管理、输入准备及采样。
- 视觉经 `q35_vision.py`、`vision/src/run.py`、`cli192/runtime/vision.h` 验证。此例 RGB 256×256，经 256 个 patch 合为 64 个图像位置，物理 KV 长度增加 64，MRoPE 网格推进 8。精度异常时逐段复用相同输入，先查 Merger 半精度平方溢出再做混合精度消融。

## 7. 验收、归档和下一次优化

- 板测前确认目标设备、可用空间、包清单和独立目录。固定输入、生成上限、采样、预热和重复次数。出现驱动超时先保留失败日志并隔离最小复现，用同机基线复查。性能窗口与热状态分开记录，保持设备策略不变。
- Prefill 速率用有效输入位置除以对应阶段秒数，列明文本、模板和图像位置。Decode 速率用实际解码步数除以对应秒数，首 ID 若由 Prefill 产生则单列，按实际 EOS 截止。另报编译、加载、预处理、视觉推理、首 ID 的起止点、切图和首步 Decode。持续吞吐用总 token 除以总秒数，同时给出分段结果。模型常驻减少的切换时间单列。
- 区分主机、编译、板端单层、整模、固定历史和持续运行。每次优化写一篇 Markdown，包含问题、基线、逐文件和函数改动、原理、命令、输入、精度与时延、日志路径、采用或回退理由及下一步。新工件重新验收，缺少数据时标明待验证。
- 本项目用 Windows Git 管理 `D:\qwen3_5_np8`。以 `changes/base.json` 中的发行指纹 为发行基线。每个新模型或约定系列独立分支，分开提交核心注册、额外 SDK、CLI 和验收资料。确认后合并并保留分支。Ubuntu-22.04-D 在 `/mnt/d/qwen3_5_np8` 读管理仓库，`/qwen3_5_np8` 保存隔离工作目录。
- 本仓已登记 `lfm2.5` 和 `qwen3.5-dense`。新会话先读 `outputs/session/<分支>/latest.md`，确认提交与该模型工作树一致，再查 `branches/<分支>/experiments/README.md`。分别看最近实验、当前实测方案和待验证项。对照结果或单层测试不能自动成为默认部署。没有本仓工具时按上面的 SDK 接口和证据要求独立记录。
- WSL 用 `python3 environment/study.py status --model 分支名` 查看进度，`query 关键词 --model 分支名` 查单课。更新 `experiments/records` 和证据，推荐方案有变再改 `course.json`。本仓提交前按暂存记录同步教材，提交后按分支更新交接。主分支提交同步本机单文件 Skill。PowerShell 用 `.\environment\sync-guides.ps1 -Check` 核对，保留本机私改。操作细节在 `environment/WORKFLOW.md`。
- PowerShell 用 `.\environment\check-model.ps1 -Model 分支名 -Level all` 离线验收。L3 读原始日志复算，查看本次 `[RUN]` 下的 `manifest.json` 和报告。真实板测另选 `-Level L3 -Device` 并指定串号。按同一批次登记来源和输入指纹，分开统计首预测、真实解码和可选的整段重读。缺失、重复或时长与计数不符时停止验收。
- LFM 的 2048c 校准对照先用 `python3 environment/ptq_registry.py --list` 查登记。旧五组用 `-Variant ptq2048`，同批 32 条、128 条和 FP32 用 `-Variant hessian128-2048`，见 `environment/PTQ2048.md`。真机默认 fast。只回收归属、证据和占用检查通过的工作目录，保留失败现场。新模型需另行登记路径和实测来源。
