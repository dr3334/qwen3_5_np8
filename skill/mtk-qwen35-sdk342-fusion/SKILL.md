---
name: mtk-qwen35-sdk342-fusion
description: Port or optimize Qwen3.5 Dense on MediaTek LLM SDK 3.4.2 with NP8 ncc-tflite and llm_cmdline_tool 1.9.2 uSDK. Use for W4A16 text and single-image vision, calibration, Merger overflow, DeltaNet single-graph prefill and decode, PowerHAL renewal, and Titan 1 prefill/decode diagnosis.
---

# Qwen3.5 Dense 在 MTK 上的 W4A16 融合优化

使用指定 SDK、原版 CLI 入口和实际 APU 执行计划，以能复现的速度、精度和状态证据交付。案例为官方 `Qwen/Qwen3.5-0.8B`、Titan 1（MT8792 / mt6897，双核 MDLA5.0）、LLM SDK 3.4.2、Converter 8.13.0、NP8 8.0.11 build20260211 / NCC 8.2.31、llm_cmdline_tool 1.9.2。以下文件名用于定位已有项目源码。Skill 本身无需 SDK、CLI、权重或板子即可阅读。

## 先核对已有实验

在管理根目录用 WSL 运行 `python3 environment/study.py query v21` 或按 `paired`、`paired_raw`、`tile` 搜索。没有工程时仍可独立阅读以下步骤。记录要区分编译、首层、整模、持续运行和固定历史。

v21 先生成 A=αS，再联合投影 K、Q，使用 Tile 写回。同批首层中位数 1.133231 ms，v40 为 1.152077 ms。v21 没有完整 18 层测速记录，历史未继续采用的原因未知。先读原始 S 再在向量上乘 α 的 paired_raw 仍是提案，访存次数没有硬件证据。

每次优化在模型分支 experiments/records 写清原因、修改文件、验证、局限和复测条件，再执行 study.py render 和 check，按模型提交。只交付 Skill 时仅复制这一个文件，保留开发目录。

## 教学目录

1. 核对模型与工具链，注册 Dense、跑浮点和 W4A16。
2. 保留 CLI 1.9.2 主程序，移入 Full Attention，76→70 次。
3. 拆 Conv1D、合两种残差和 MLP，70→46 次。
4. 按 CPU DeltaNet 递归切图，46→20→19 次，优化状态与缓冲区。
5. 分开验证合图、W4 重校准与生成质量。
6. 从 CLI 日志重算 Prefill、Decode 和持续性能。
7. 接入可切换单图视觉，定位 Merger 精度异常并独立重校准 W4。
8. 在 CLI 1.9.2 管理 PowerHAL，递归状态入图，Decode 19→1 次。
9. 用分块下三角求解将 128t Prefill 降为一次，验证视觉时延和缓存边界。
10. 根据持续性能、内存与精度选择下一轮实验。

当前工程在 Windows 的 `D:\qwen3_5_np8` 与 Ubuntu-22.04-D 的 `/qwen3_5_np8`。Windows Git 管理分支 `qwen3.5-dense`，模型源在 `branches/qwen3.5-dense`，设备包和日志在 `outputs/Vision192`。按模型保留独立分支。SDK 核心四文件以 `changes/base.json` 中的发行指纹 为比较基线，Qwen 核心提交 `56af6de`。额外的 PTQ、运行时、验证和教程按功能提交，得到确认后再合并，保留原开发分支。

下文 W4、Attention、Fusion、CLI192 是早期阶段目录。现行代码按职责归入 `sdk342/mtk_llm_sdk`、`sdk342/scripts`、`cli192/runtime`、`cli192/tools` 和 `vision/src`。实际构建使用现行目录。仅总结或复盘时读现有证据。只有任务包含实际开发或实测时才启动构建与板测。实施前确认权重来源、本机工具版本、WSL VHD 所在盘与真实余量、设备串号和板端空间。用独立 overlay、构建目录和板端临时目录。保留原 SDK、原部署和设备策略。

## 01 · 模型与 W4A16 基线

先读官方 `config.json` 的 `text_config`、`layer_types`、权重索引及哈希。0.8B 有 24 层，其中 18 Linear + 6 Full，Full 层下标 3、7、11、15、19、23。Linear 为 16 个 Q/K 头与 16 个 V 头，头维 128，卷积 4 tap。Full 为 8 Q / 2 K/V，头维 256，RoPE 只旋转 64 维。模型输出 248320 行，案例的有效 tokenizer 词表比较范围为 248070 行。其他 Dense 型号重新读取这些参数，尤其核对头数、V 与 K 头的比例、词表绑定、视觉和实际权重分片。

| 案例文件 | 改动与检查 |
|---|---|
| `W4/src/configuration_qwen35.py` | 新增 `Qwen35Config`，经 `CommonConfig` 继承 `BaseLLMConfig`。补 `fc_names`、`norm_names`、`delta_names`、`embedding_key` 和输入结构检查。 |
| `W4/src/modeling_qwen35.py` | 新增 Dense 权重装载、Attention、DeltaNet、MLP、Decoder、`BaseModelChunk` 与 `BaseModelTail` 的 Qwen3.5 实现。严格映射全权重名，补 `get_jit_trace_inputs`、`get_ptq_inputs` 与两类状态。 |
| `W4/src/install.py`、`sdk342.patch` | 只改 overlay。注册 `SUPPORTED_LLMS`、配置/Chunk/Tail 解析、已有 fast tokenizer，以及 `inference_float.py`、`ptq.py` 专用入口。 |
| `W4/src/q35_float.py`、`reference.py` | 用独立官方 Torch FP32 参考对齐 eager、1t 混合层短 Chunk 的 JIT、Tail 和多步位置。检查 PTQ 的校准与评估生成器。 |
| `W4/src/q35.py`、`ptq.sh` | `convert` 量化投影。`specialize` 修改投影 token 轴得到 128t/1t，保留 W4 参数。`run_ncc` 调用 NP8。生产 PTQ 走专用分段图。 |
| `W4/src/modeling_qwen35.py`、`vision.h`、`runner.cpp` | vision=off 跳过视觉权重、DLA 和运行。vision=on 做 RGB/patch/位置、2×2 合并与 embedding 注入。案例用固定 256×256 RGB，256 patch 合并为 64 图像 token。 |

教程验收先验证模型注册、权重装载、JIT 和浮点，然后做 PTQ。通用 `shape_fixer` 与统一 KV 形状不能直接描述 Linear 递归状态，生产路径单独固定图形状。早期视觉用专用 runner 验证两张真实图片影响输出。19 次语言调用的 CLI 现已在同一运行库验证纯文本和单图，详见第 07 节。

## 02 · 原版 CLI 与 Full Attention DLA

初版每层 3 次调用，`24×3+4=76`，其中 4 是词表分片。原版 CLI 只负责实际已有的入口、分词器、YAML 解析及生成循环，Qwen3.5 的混合执行由扩展库完成。

| 文件 | 改动 |
|---|---|
| `CLI192/src/hook.py`、`cli192.patch`、`build.sh` | 只在构建副本为 `mtk_llm.cpp` 的 init、inference、swap、reset、release 等加专用分派。使用 CLI 1.9.2 的静态库构建 `libmtk_llm.so`，保留原 `main` 并验证 SHA256。 |
| `CLI192/src/q35_cli.h`、`backend.h`、`prepare.py` | 使用原 `NeuronUsdkExecutor` 装图。生成 `qwen35.yaml` 和 `graphs`，匹配两种静态形状、尺度与执行顺序。 |
| `Attention/src/fuse.py` | `GQA` / `join` 串起原 W4 QKV、Q/K RMSNorm、部分 RoPE、分组 QK、因果 mask、Softmax、乘 V、门控和 W4 输出投影。6 层各省一次调用，MLP 此时独立。 |
| `Attention/src/cache.h`、`hybrid.h`、`q35_cli.h` | 单独持有 Linear 与 Full 缓存，按位置准备 mask/RoPE。Full 的历史 FP16 `[2,1024-t,256]`，每层输出当前块 K/V，按有效位置追加。128t 与 1t 历史容量为 896 与 1023，Prefill 溢出尾部在首步 Decode 时补入。 |

结果为 `18×3+6×2+4=70`。原始 CLI 依赖漏装时，查 ABI 与依赖路径。案例曾缺 `libre2.so`。编译须看 NP8 的 `--disallow-bridge`、`--show-exec-plan` 和实际目标。`--suppress-input` / `--suppress-output` 之后逐端口校验实际字节数。DLL/so 可加载、NCC 输出成功和单 execution step MDLA 分别是不同验收项。

## 03 · 三项层内融合

`Fusion/src/install.py`、`sdk342_fusion.patch` 从 W4 overlay 扩展 `ptq qwen3_5 --fuse-runtime`。`q35_fusion.py` 用 `core` 转新浮点节点，`link` 把子图接上原 NRP，`bridge` 对接 Quantize / Dequantize，导出 NP8 TFLite 和 DLA。保留原 W4 常量与尺度做消融。

| 变更 | 图内实现 | 运行时与文件 |
|---|---|---|
| Linear C，输入投影 + Conv1D + SiLU | `q35_fusion.py` 的 `lin_in` 和 `Conv.forward` 新增历史输入。3 帧原始 INT16 QKV 与本块拼接，四次 Slice/Mul、三次 Add，再做 SiLU。0.8B 的投影包 8224 列，QKV / Conv 输出 6144 列。 | `cache.h` 的 `LinearCache.bind/append` 写最后三个有效行，pad 行不进历史。`hybrid.h` 的 `Block::from_conv` 消费图输出，递归留在 CPU。 |
| Linear P，输出投影 + residual + RMSNorm + MLP | `q35_fusion.py` 的 `tail` 接末残差和原 W4 gate/up/down。保留 `master` 将两支 INT16 交 CPU FP32 累加作精度对照。 | `hybrid.h` 的 `Block::forward` 读融合残差。18 层各少一调，单独实现后为 52 次。 |
| Full F，GQA + residual + RMSNorm + MLP | 同一 `tail` 使用 02 的完整 Full 图，保留该层新 K/V。 | `hybrid.h` 继续按层追加 K/V。6 层各少一调，单独实现后为 64 次。 |
| 分组实验 | `prepare.py` 建 `fusion_c`、`fusion_p`、`fusion_f` 和组合 `graphs`/YAML。`align.py` 对照独立 CPU 卷积、未融合 W4 子图及短块、多步。 | 同库只合 C 仍 70 次。三项全部实现为 `18×2+6+4=46`。 |

本例消融中只合 C 的 Prefill 为 188.09→232.03 token/s，Decode 基本持平。只合 P / F 的 Decode 为 26.74 / 23.67，三项为 28.57。消融数据和正式测速分开。缓存契约必须核对 128t/1t 原始 QKV 与历史尺度相同。

## 04 · 20/19 次跨层图与状态优化

在 19 图基线中，CPU 先从当前 Linear 的 C 结果更新 FP32 递归，再把输出送进 P。P、其后的可选 Full F、下一 Linear 的归一化及 C 可以连续放进同一张图。18 个 CPU 递归边界下，当前实现为首张 C 加 18 个 DLA 段。20 次版加一张独立 LM Head，19 次版把最终归一化和词表放进最后一个段。19 是原有切分的实测调用数，新版 Decode 见第 08 节。

| 文件 | 具体改动 |
|---|---|
| `Fusion/src/q35_chain.py` 的 `segment`、`append_block` | 拼接 P、可选 F、下一 C。`gated_input`/`Gate` 将按头 RMSNorm、SiLU(z) 和乘法迁入图，递归输出按 16 倍送入 FP16，eps 按 256 倍修正。 |
| `q35_chain.py` 的 `head`、`final`，`prepare_chain.py` | 20 次版用一张四片共享词表头。19 次版末图先用 one-hot 选有效的 n−1 行，再接词表头。非末尾 Prefill 块也执行该头，128t 和 1t 各带一份词表。 |
| `chain.h`、`q35_cli.h` | 按 `graphs`/YAML 顺序执行，选择形状和正确 logits 端口，原版 main 做 argmax。两种形状常驻，首步 Decode 导入缓存。 |
| `cache.h` | 18 份 Linear FP32 `[16,128,128]` 递归状态各 1 MiB，绑定三行卷积历史。6 层 Full K/V 另持有 FP16 各自历史与有效长度。换形状与 reset 时按状态类型分别处理。 |
| `state.h`、`pool.h` | 递归用 FP32 NEON。每次 32 列、约 16 KiB 工作集，把衰减和外积合并写回。独立 head 并行，单 head 内 token 正序。128t 多有效行默认 8 线程，Decode 和单有效行用 1。 |
| `backend.h`、`q35_cli.h`、`opt.sh` | `Q35_SHARED` 调 `reserveInputBuffer` 和 `setModelInput(IOBuffer)` 借用 34 处 residual、30 处 mask/RoPE，KV 逐层隔离，消费者先释放。`Q35_TILE` / `Q35_EIGHT` / `Q35_FINAL` 分组比较。 |

46 / 20 / 19 次分别对应 88 / 39 / 38 个 DLA。19 次版的 DLA 比 20 次版多 129,669,118 B（约 123.66 MiB）。比较同组的 opt19/opt20 或 tuned19/opttuned 才能隔离末段合图。共享中间缓冲指 IOBuffer 借用，模型静态权重共享是另一项实验。

## 05 · 分开验证合图与重校准

- `audit.py` 检查两种 shape 的实际端口、W4 常量与尺度、范围、INT16 零点、bias 尺度和 NP8 执行计划。案例每完整步 124 个 W4 矩阵，每个 DLA 单步 MDLA_5_0。`align.py` 对照新旧分图共 168 组。复编先比 TFLite、执行计划和输出，NCC DLA 文件哈希可能发生变化。
- `cache_test.cpp`、`pool_test.cpp`、`host_test.py` 覆盖状态、线程和 reset。建议测 1、127、128、129/131、896/897、1016+8、1023+1，用真实的非满输入、首步转存和多次重置。宿主解释器与板端需要分别保留结果。
- `calibration.py`、`load_fp.py` 采集 32 组独立中英校准输入共 2218 token。`q35_calibrate.py` 的 `channel_grid`、`covariance`、`optimize` 以激活统计做逐通道 W4 裁剪、阻尼和误差补偿。`update` 更新码、量化尺度、零点和匹配的全零 bias 尺度，保持 INT16 激活及缓存接口。`tuned19.sh` 复用重校准跨层图，仅重编两个含词表的末段。
- `reference.py`、`teacher.sh`、`teacher.py` 用同一 token 历史保存原始 logits，后控制下一步。对有效词表比较 top-1、KL、余弦和分差。正常 CLI 自由生成另测。重校准 19 次版对 FP32 的长题与 8 短题从 104/129、25/39 升到 121/129、33/39，长题最低余弦仍有下降。该数据衡量数值一致性，任务质量要看独立留出集。
- 经验顺序是保留原 W4 对齐图改动，再做重校准，最后比较质量与成本。自由生成遇到 EOS 应保留真实停止位置，诊断强制回放和正式测速不得混用。

## 06 · 从原版 CLI 重算性能

由 `bench.sh`、`extra.sh`、`window.sh` 跑固定提示并保留原始日志。`q35_cli.h` 记录 `Q35_STATS`。`report.py` 重算各阶段，`audit.py` 区分编译时间与运行时间。

- 在两种形状段数相同的旧基线上，令 N 为每形状完整步调用数，H 为独立头图数，B 为 ceil(有效输入 / 128)。本案例 Prefill 调用为 `B(N−H)+H`，Decode 为 `N×实际步数`，物理图数为 `2N−H`。例如 19 次版 1016+8 的 Prefill / Decode 各 152 次，20 次版是 153 / 160 次。
- 分母用真实阶段耗时，分子用实际有效 token。原版 Prompt Mode 可能按静态补齐计数。`-m 32` 在首 ID 后最多执行 32 步。报告初始化、Prefill、首 ID、切换、首次 Decode、稳态 Decode、同步 uSDK 和 CPU DeltaNet。首 ID 未计分词、反分词和打印，不能直接当作完整用户 TTFT。KV 转存已含在首个 Decode。
- 短测相同提示，交错进程顺序，每版四进程各一轮预热再三轮正式。持续每轮同一负载，单列总 token / 总时间与后段中位数。同步 uSDK wall time包含等待，不等同于 MDLA 硬件执行周期。

| Titan 1 历史纯文本 128+32 正式短测 | 调用/步 | Prefill token/s | Decode token/s |
|---|---:|---:|---:|
| GQA 原基线 | 70 | 175.50 | 22.09 |
| 三项层内融合 | 46 | 246.49 | 28.38 |
| 原 W4 跨层 | 19 | 789.77 | 44.91 |
| 重校准 20 次 | 20 | 779.73 | 44.07 |
| 重校准 19 次 | 19 | 780.63 | 44.90 |

重校准 19 次版的 40 轮持续测试全程加权为 629.76 / 27.81，末 6 轮为 356.02 / 11.23 token/s。1016+8 为 778.86 / 43.12，到达 1024c。44.90 是短测。降速与原版 CLI `ScopePerformancer` 默认 30 秒窗口相符，温度和调度未独立排除。原有 SDK、CLI 和设备策略均保持。如果变更目标是长期吞吐，按持续场景选择版本。

## 07 · 可切换单图视觉与 W4 重新校准

先在 Ubuntu-22.04-D 使用独立设备目录。准备好工程里的发布包，在同一台 Titan 1 上顺序执行下列命令。仅复查证据时直接读 `vision/evidence/summary.json` 与 `vision/BOARD.md`。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
python3 "$S/run.py" --backend device --vision off --suite
python3 "$S/run.py" --backend device --vision on --precision cal4 --image "$E/images/dog.jpg" --steps 4
~~~

| 顺序 | 文件和修改 | 复核要点 |
|---|---|---|
| 1. 独立开关 | `vision/src/build.sh text` 和 `package.py --text-only` 仅组装语言包。`run.py` 选相应包，`cli192/runtime/vision.h` 读取 Q35_VISION。 | off 无视觉图、不读图、不加载视觉权重。on 需要占位和图像。用相同问题按狗、人、狗输入，同一进程必须得到 dog、person、dog，首尾生成 ID 一致。 |
| 2. 处理图像 | `run.py` 将 JPG 转 RGB 并双三次缩放到 256×256。`vision.h` 做归一化、双帧复制、按 2×2 分组。`q35_vision.py` 连接 Patch、位置、12 层二维 RoPE 注意力、MLP 和 Merger。 | 一张图 256 个 patch，合并为 64×1024。注入 64 个图像位置，物理 KV 推进 64，MRoPE 网格推进 8。1016+8 到物理 1024、逻辑 968。跨 128t 分块不能重复编码。 |
| 3. 排查图像无效 | `diagnose_device.py stages` 导出 14 段真实输入输出，用 `compare_stages.py` 逐段把相同输入喂给 SDK 解释器。 | 先核对 RGB、patch 和位置。案例中 W8 把狗和人都判成人。Merger 中心化峰值达 2374 和 1674，FP16 直接平方溢出。提交 `d9d2fb5` 在该处先除 32，再把均方乘 1024，epsilon 保留 1e-6。两图同输入余弦从 0.8730 / 0.9309 升至 0.9999 / 0.9999。 |
| 4. 核对合图 | `q35_vision.py` 提供 14 / 4 / 1 图。`vision.h` 在分段时借用前段 DMA 输出，逆序释放。 | 每种精度用相同图片比较三种切分的完整 logits 和视觉特征。单图包含 51 个 Conv2D、24 个 BatchMatMul、12 个 SoftMax，NCC 计划显示单步 MDLA_5_0。cal4 为 54.03 / 47.61 / 45.31 ms，单图只增加一次 uSDK 调用。 |
| 5. 单独重校准 | `vision_calibration.py` 仅加载官方视觉权重，采 12 图、各自翻转和 4 个纯色块。`q35_vision_calibrate.py` 以 0.05 阻尼和激活二阶矩拟合 51 个 W4 投影，逐行保留更低的校准误差。 | 保持输入输出 INT16 尺度。按输入尺度乘逐通道新权重尺度重新编码非零偏置，重读 TFLite 核对。准备样例后用 `bash "$S/reproduce.sh" cal4` 重建。校准、敏感度选层和留出测试分开。 |
| 6. 分开验收 | `holdout.py` 以官方 FP32 和 8 张独立样图对照。`host.py` 固定相同 token 历史。`bench_device.py` 单独测速。`collect.py` 核对日志、清单、编译计划和特征。 | 原 w4 和 cal4 单图均为 52,282,983 字节。8 图特征平均余弦 0.814851 → 0.933373，固定八选一均 8/8。主机参考 Top-1 为 12/17 → 11/17。保留 w4 默认值，按需显式选择 cal4。mix 只在 0、2、10、11 层保留 W8，W8 全视觉投影用于高精度对照。 |

2026-12-25 的 CLI 1.9.2 板测采用固定 128 个物理位置，每进程一次预热、三次正式，四进程共 12 个正式请求，32 步 Decode 另算首 ID。图文中 64 个位置用于图像，其余含模板。首 ID 含视觉，排除加载、主机预处理和传输。Decode 时间以实际步数除以 CLI 速率反推。

| 模式 | 视觉 ms | Prefill / Decode，token/s | 首 ID ms | 连续 40 轮加权 Decode | 末 6 轮 Decode 中位数 |
|---|---:|---:|---:|---:|---:|
| 纯文本 | 0 | 793.14 / 44.99 | 161.85 | 25.70 | 10.89 |
| w4 单图 | 45.51 | 793.42 / 44.71 | 208.27 | 25.42 | 10.52 |
| cal4 单图 | 45.31 | 801.50 / 44.68 | 207.45 | 25.25 | 11.95 |

短测和持续速率分开看。四种视觉精度共享同一语言图和运行库。当前实测为 0.8B、batch 1、单图、固定分辨率、单轮贪心、1024c 的 CPU 与 MDLA 混合执行。未验证视频、多图、动态尺寸或其他 Dense 型号。遇到 APU 邮箱超时时，先检查文本路径和设备日志，排除故障轮次，按设备管理权限处理重启。

## 08 · P0 测量 30 秒窗口，P4 将 Decode 从 19 次压到 1 次

同一台 Titan 1 的 0.8B 实测只覆盖 128t Prefill、1t Decode、1024c、W4A16 和可选单图 cal4。`outputs/PowerDelta192` 是这一阶段的产物和原始日志。保留 `outputs/Vision192` 里的 19+19 基线。

**先分离窗口因素**。检查 `jni/main/main.cpp` 的 `ScopePerformancer` 申请时刻和时长。CLI 1.9.2 的 30000 ms 从入口开始，包括读取输入和加载。等 33 秒再输入，以 30、120、120、30 秒对照，使用原 19 图的 Decode 中位为 9.95 与 38.24 token/s。只在用户同意的测试窗口内使用 PowerHAL。通过 `cli192/tools/power_main.py` 核对发行源码，生成 `main_power`，保留原 `main`。`runtime/power_window.h` 用单调时钟在请求、Prefill 块及每 8 个 Decode 步检查。超时前先释放旧句柄再申请，记录 `Q35_HAL`、`Q35_POWER` 和 `Q35_RELEASE`。默认 30 秒，不续期。不能用温控、频率或权限改动替代调度诊断。

**再打通递归**。按以下顺序缩小错误范围。

1. 在 `sdk342/mtk_llm_sdk/ptq.py` 的专用入口挂 `q35_recurrent.py`。从 tuned19 的 1t TFLite 读回量化图，把 q/k 归一化、dt 衰减、k 预测、beta 校正、外积、q 读出和门控接到下一段。保留 124 个 W4 常量，检查量化尺度、完整输出和单步 MDLA_5_0 计划。18 个 Linear 层接入一图，6 个 Full Attention、卷积、MLP 和四片词表头一起执行。
2. 在本目标板实测外积。两个方向同时广播的 Mul 虽能编译，首层状态余弦只有 0.38054。对列方向显式 Tile 后单向广播达到 0.99999989。把 K=1 BatchMatMul 作为正确性对照。此处原生 softplus 转换受限，以 `t=sigmoid(-abs(u)-log(2))`、`relu(u)+2*atanh(t)` 的 11 阶展开替代，160001 点 FP32 最大误差 4.77e-7。
3. `cli192/runtime/chain.h`、`q35_cli.h` 和 `recurrent.h` 分别验证 128t 的 19 段与 1t 的 53 入 53 出。Prefill 保留 CPU FP32，第一次 Decode 把 18 份 [16,128,128] 矩阵从 NEON 布局转换为 FP16，共 9 MiB。CPU 管理矩阵生命周期、独立的 6 层 KV、卷积历史和采样。不能报纯 NPU。
4. `backend.h` 的 link 使用 1.9.2 的 `linkModelIO` 固定矩阵，稳态不重绑。swap 每次同步计算后交换 IOBuffer，下一步重登 18 对端口。两者都是每步一次 `NeuronExecution_compute`。三帧历史原位切片拼接会覆盖旧数据，第二步 logits 就有偏差。正式 tile 由 CPU 追加历史，tile_history 必须使用独立输出。`pool.h` 复用 Prefill 工作线程，用 `append_ms`、`read_head_ms` 和 `feedback_ms` 对照线程数。
5. 依次用 `align_recurrent.py`、`host.py`、`teacher_delta.py`、`bench_delta.py` 和 `report_delta.py` 验算。随机 FP16 状态回灌 1024 步，最低余弦 0.99999779。固定历史 185 个位置，19 图与单图 top-1 全同，对官方 FP32 命中 165/185，完整 logits 只有 14 份逐字节相同。自由生成首个差异在第 9 个 ID。量化质量、相同历史与自由回答分别验收。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
# 现成的增量在 outputs/PowerDelta192/artifacts/recurrent/tile/d1
# 更换板子时去掉 --base-run，确认剩余空间足够上传完整包
base=20261225_111542_146974
python3 "$S/bench_delta.py" --base-run "$base" --calls 1 --kernel tile --io swap \
    --settings 30000,25000,0 --rounds 72
python3 "$S/bench_delta.py" --base-run "$base" --calls 1 --kernel tile --io link \
    --copy-threads 4 --settings 0,0,0 --vision on --also-text --smoke --boundary --rounds 3
~~~

`--settings` 依次填写窗口毫秒、续期间隔毫秒、输入等待秒，`0,0,0` 使用原版入口。自选文本用 `--prompt`，自选图片再加 `--vision on --image`。需要重建时先用 `cli192/tools/build_power.sh` 分别构建 main_power、main_teacher，指定新的 `Q35_DELTA_WORK` 和 `Q35_DELTA_OUT`，再用 `bash "$S/build_delta.sh" tile 1`。新 DLA 必须重新验板，输入 TFLite 相同也可能生成不同哈希。测试脚本使用诊断程序时禁止并入速度。

纯文本各 1 预热 + 72 正式，swap、1 个读取线程、128+32。在 30 秒锁不续期和每 25 秒按需续期两组里，30 秒后各 34 轮加权 Decode 从 31.09 到 54.66。续期版全程 Prefill 800.62、Decode 54.69 token/s。锁在 25.073 和 50.119 秒续期，末端 SKIN 达 50.054 °C、状态 2。只说明约 56 秒的结果。若更看重零重绑，link 采用 4 个读取线程，两组 40 轮加权 Decode 52.35，Prefill 710.06。下一步按可接受的热预算做等温对照，分别优化 DMA 读取和 128t 短首块状态，优先验证有效行与跨块传递。

## 09 · 128t Prefill 单图与视觉计时

1. 先保留 `--prefill 19 --calls 1` 对照。旧版每层 CPU FP32 递归都需要前图输出，首张 C 加 18 段共 19 次。单图把 18 层递归计算移到 MDLA。`sdk342/mtk_llm_sdk/q35_prefill.py` 用二维下三角矩阵处理块内依赖，从 2 行逐级合并至 128 行，补位不写状态、不衰减。对照逐 token FP32，覆盖短块、跨块、重复 K。早期高次幂图曾在 13 号输出达到 5.54e11，禁止部署。分块版 7 组最大误差低于 6.64e-7。
2. `q35_recurrent.py` 合并 124 个 W4 矩阵，`package_prefill.py` 要求 block_triangular 和单步 MDLA 计划。`cli192/runtime/prefill.h` 校验 55 入 53 出，53 号输入实机 1024 字节，按 `valid[4*i]` 写。54 号 256 字节，用 one-hot 选最后有效行。分别维护 18 个 FP16 矩阵、三帧卷积和六组 Full K/V。CPU 仍管理 embedding、首归一化、mask、MRoPE、缓存和采样。
3. 用下面命令切到已复验的 1+1 部署。只在对应的 Titan 1 已保留基准目录时使用该 base-run。纯文本独立包用 `--vision off` 并去掉 `--also-text`。发行版 main 用 `--settings 0,0,0`。要复算归档，运行 `check_prefill.py`，它需要原始 11 组运行目录及 FP32 参考。

~~~bash
source /mnt/d/qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
export Q35_BENCH_OUT="$R/outputs/PrefillRecheck192"
export Q35_DELTA_OUT="$Q35_BENCH_OUT/artifacts/recurrent"
export Q35_BLOCK_OUT="$Q35_BENCH_OUT/artifacts/prefill"
python3 "$S/bench_delta.py" --base-run 20261225_133315_419475 --prefill 1 --calls 1 \
    --kernel tile --io swap --settings 30000,25000,0 --vision on --also-text --rounds 5
python3 "$S/check_prefill.py" "$Q35_BENCH_OUT" "$Q35_BENCH_OUT/index.json"
~~~

4. 2026-12-25 复验，128+32 首 ID 另计，1 次预热及 5 次正式中位数。纯文本 Prefill 809.06→1239.93，Decode 54.91→54.69 token/s，首 ID 158.87→103.63 ms。图文 Prefill 809.20→1238.85，Decode 55.25→54.34，首 ID 204.06→149.20 ms。图像单独加一次视觉提交。图文 1016+8 到 1024c，每个 128t 块一次，共 8 次 Prefill。持续纯文本 56 轮中，30 秒后 15 轮加权 Decode 54.37 token/s。
5. `run.py` 记录原图尺寸、像素、RGB 哈希与主机操作。固定 256×256 共 65,536 像素、196,608 字节，256×1536 合并为 64 个图像位置。`metrics.py` 和 `report_prefill.py` 区分固定 RGB 板端前处理 0.401 ms、编码器 44.371 ms 与视觉总计 45.506 ms。主机自选 dog.jpg 1546×1213 单次解码、缩放和写盘共 28.525 ms，单列。
6. `--compare` 记录自由生成和边界。20 种长度重复两轮，配对 40/40 结果一致。`teacher_delta.py` 固定历史回放，`check_prefill.py` 从原始词表和参考重算。两版 183/185 个位置 top-1 相同，各命中 FP32 165/185。图文 33 个 ID 相同，文本第 29 个 ID 的 279 和 1141 排序互换。保留 19+1，优先用更多长文和图文定位近分候选的精度误差。

## 10 · 其他优化选项

按用户目标选一个实验，冻结其他变量。以下是后续建议，未上板完成的提案勿计入现有收益。

| 优先 | 实施起点 | 判定与回退 |
|---|---|---|
| P1 · 优先省空间 | 直接用 opttuned 作为稳妥 20 次参考。继续查共享权重时从 `extract.py`、`static.patch` 和单对 DLA 的一个静态输入着手。验证 I/O 索引、长度、分配器类型、句柄归属和两种 shape 的绑定。 | 当时 NP8 提取后图加共享权重 385.45 MB。显式预加载会触发 adapter 重复设置路径，另一条路径出现 fd=-1、注册 API 4、compute API 11。观察到 AHWB / FD 处理有区别，根因仍需单对验证。成功标准是正确 logits、无 API 错误、反复加载释放和 128t/1t 切换都过。失败继续用独立图。 |
| P2 · 减少跨边界搬运 | 若数据表明确复制造成开销，先试从 `q35_chain.py::final` 移除运行时未消费的末段残差外部输出，同步改 `prepare_chain.py` 和 `chain.h` 的端口映射。再评估把卷积历史与 z/门控数据拆为专门端口以复用缓冲。 | 保持 19 次切图和 CPU FP32 递归。核对静态端口和实际搬运下降、全词表与历史不变。若 NCC 规划或持续延迟回退，恢复原图。 |
| P3 · 减少短上下文的静态 GQA 工作 | 用 1t 代表图对比 256/512/1024c。修改 Full 图的 K/V/mask、`cache.h` 和形状选择时保留 1024c 路径，验证阈值切换和有效尾部。 | 测相同 token 历史和 1024 走满。把新增加载与内存、过阈值迁移、短时与持续收益一起算。 |
| 精度 · 提高 W4 生成质量 | 扩充独立评估集，做逐层/词表敏感性扫描。如果目标允许，验证少量敏感矩阵混合精度，保持其余 W4。 | 同历史 logits 与实际任务分数一起验收，记录 DLA、首 ID、Decode 差别。 |

交付前说清每一步改了哪个文件与函数、量化和缓存界面是否变化、原版入口保留到什么程度、哪些型号和模式真正验证、哪些结果来自失败或未完成实验。附文件或额外资料只在用户要求时提供。
