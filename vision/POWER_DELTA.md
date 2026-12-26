# Titan 1 上的 Qwen3.5-0.8B 单图 Decode 与持续吞吐

2026-12-25。分支 `qwen3.5-dense`，原 19 图基线 `ff68608`。模型为官方 Qwen/Qwen3.5-0.8B Dense。环境限定 LLM SDK 3.4.2、Converter 8.13.0、NP8 8.0.11 build20260211、NCC 8.2.31、CLI 1.9.2 uSDK、NDK r28b API 31。实测设备 Titan 1，MT8792 / mt6897，双核 MDLA 5.0。

## 1. 先选要运行的版本

| 目标 | 设置 | 真机结果 |
|---|---|---|
| 最高持续吞吐 | `tile`、`swap`、1 个读取线程、30000 ms 窗口，每 25000 ms 按需续期 | 纯文本 72 轮加权 Prefill 800.62、Decode 54.69 token/s，末六轮 Decode 中位 54.61 |
| 尽量少调 uSDK 接口 | `tile`、`link`、4 个读取线程 | 单次 Decode 只提交一次计算，递归矩阵无逐步拷贝和重绑。两组 40 轮合计加权 Decode 52.35 token/s |
| 保留原始主程序 | `--settings 0,0,0` | 原厂 main + 新运行库。独立重建的 swap 版短测文本 54.05、图文 54.27 token/s，仍有原厂 30 秒窗口 |
| 保留原始语言图 | `--calls 19` | CPU FP32 递归，128t 和 1t 均为 19 次。可单独调整窗口，隔离 P0 收益 |

每个 128t Prefill 块都保留 19 次语言推理，CPU 用 FP32 计算 18 层 DeltaNet。每步 1t Decode 串入 18 个递归更新、6 个 Full Attention、门控、残差、MLP、卷积和词表头。DLA 状态接口为 FP16。CPU 仍负责 embedding、首个归一化、位置与 mask、KV 追加、三帧历史、状态生命周期、读取 logits 和贪心采样。视觉开启时另外执行一次 cal4 编码。属于 CPU 与 MDLA 混合推理。

本页的“调用”统计 `NeuronExecution_compute`。例子中 32 步由 608 次降到 32 次，每步少 94.74%。`swap` 从第二步开始交换 18 对 IOBuffer，并调用一次 `registerRuntimeIO` 重新登记变动的输入和输出。32 步合计交换 558 对，不能把一次计算等同于所有 API 仅调用一次。`link` 在初始化时借用 `Executor::linkModelIO`，稳定阶段无递归矩阵端口重绑。如果考核指标是所有 uSDK API 交互，优先选择 link。

## 2. 用现有包执行

在 Ubuntu-22.04-D 执行。D 盘项目根目录为 `D:\qwen3_5_np8`，Linux 项目根目录为 `/qwen3_5_np8`。所有板测在新的 `/data/local/tmp/q35_192_<时间>` 下运行，先核对设备平台、基础包、增量文件和 SHA-256。下例复用本次已部署且包含视觉的同哈希文件，若换板或原目录不存在，去掉 `--base-run "$base"` 并预留完整模型包空间。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
base=20261225_111542_146974
bench=(python3 "$S/bench_delta.py" --base-run "$base" --prefill 19 --calls 1 --kernel tile --io swap --copy-threads 1)
# 纯文本。无视觉 DLA，不读图片，不执行视觉图。
"${bench[@]}" --settings 30000,25000,0 --prompt '只回答城市名称，法国的首都是哪里？' --steps 8
# 单张真实 JPG。主机生成 256×256 RGB，CLI 端编码并注入 64 个图像 token。
"${bench[@]}" --settings 30000,25000,0 --vision on --image "$E/images/dog.jpg" \
    --prompt 'Is the photo of a dog or a person? Answer with a single word: dog or person.' --steps 4
# 包含 1 轮预热和 72 轮正式请求，固定 128 个位置和 32 步生成
"${bench[@]}" --settings 30000,25000,0 --rounds 72
# 同一个包，关闭续期，另跑文本 1016+8 边界
"${bench[@]}" --settings 30000,0,0 --rounds 72 --boundary
# 同一运行库使用发行版 main，做文本、换图、1024c 和短测
"${bench[@]}" --settings 0,0,0 --vision on --also-text --smoke --boundary --rounds 3
# 固定递归端口，禁止动态重绑，用 120 秒窗口测 40 轮
python3 "$S/bench_delta.py" --base-run "$base" --prefill 19 --calls 1 --kernel tile --io link \
    --copy-threads 4 --settings 120000,0,0 --rounds 40
~~~

脚本最终调用 CLI 1.9.2。若在本次纯文本测速部署里直接执行，使用下列命令。`-m 32` 产生 Prefill 的首个 ID，随后最多再跑 32 个 Decode 步。一般问题可能提前输出 EOS。

~~~bash
cd /data/local/tmp/q35_192_20261225_112730_286413
LD_LIBRARY_PATH=. Q35_VISION=off Q35_STATE_IO=swap Q35_COPY_THREADS=1 \
 Q35_POWERHAL_MS=30000 Q35_POWERHAL_RENEW_MS=25000 \
 ./main_power qwen35.yaml -i b1_30000_25000_0_run.ids --one-prompt-per-line --read-tokens -m 32
~~~

`--settings` 是“窗口毫秒,续期间隔毫秒,输入前等待秒”。测试副本 `main_power` 默认 30000 ms，默认关闭续期。单次时长允许 1000 至 120000 ms，非零续期间隔至少 1000 ms 且小于时长。原厂 `main` 不解析新增变量。`main_teacher` 只用于相同 token 历史回放，严禁把诊断过程纳入吞吐。

## 3. 如何改动和定位

| 步骤 | 改动位置 | 原因、做法和验收 |
|---|---|---|
| 1. 定位 P0 | `cli192/tools/power_main.py`、`build_power.sh`、`runtime/power_window.h`、`tools/power_window_test.cpp`，提交 `2e1d2a6` | 原版 `ScopePerformancer` 在读取提示之前按 30000 ms 申请。校验原版源码哈希后，只在构建目录生成入口副本。使用单调时钟，在请求、Prefill 块、每 8 个 Decode 步检查。续期先释放再申请，退出析构释放，不建后台保活线程。验证非法值、伪时钟和实际 handle / release。 |
| 2. 接 SDK | `sdk342/mtk_llm_sdk/ptq.py`、`q35_recurrent.py`，提交 `775cc16` | 原四文件模型注册、加载、JIT 和 PTQ 接口沿用 `56af6de`。专用后处理从重校准的 19 张 1t TFLite 串图，逐层接入实际 A_log、dt_bias 和状态。保持 124 份 W4 常量、激活尺度和四片词表输出。没有重跑整套语言校准。 |
| 3. 加入递归 | `q35_recurrent.py::DeltaStep`、`softplus`、`group` | 先归一化 q/k，按 dt 衰减旧状态，计算 k 的预测误差及 beta 校正，外积后读出 q。延续原门控的 16 倍缩放与 256e-6 补偿。首版双向广播在板上算错，改显式 Tile 后只做单向广播。 |
| 4. 接 CLI | `cli192/runtime/backend.h`、`recurrent.h`、`chain.h`、`q35_cli.h`，提交 `4804557` | 从 YAML 分别读取 128t 和 1t 图数。启动时核验 53 入 53 出、图顺序和缓存尺寸。将每层 NEON 分块 FP32 状态导入 [16,128,128] FP16，每层 512 KiB，共 9 MiB。后续按 copy、swap、link 选择反馈方式。6 层 Full KV、18 份递归状态和三帧历史独立管理。 |
| 5. 处理 CPU 收尾 | `pool.h`、`pool_test.cpp`、`recurrent_test.cpp`、`host.cpp`、`host_io.h`、`vision/src/build.sh`、`unit.sh` | 复用 Prefill 线程池，在同步推理完成后并行收尾。每个线程处理独立层或词表分片，等待全部完成再推进下一步。link 用 4 个读取线程，swap 用 1 个线程。主机模拟端口别名，测试真实状态布局、线程切换和分组索引。 |
| 6. 做对照 | `vision/src/build_delta.sh`、`recurrent_package.py`、`run.py`、`bench_delta.py`、`metrics.py`，提交 `ae107ec` | 独立 overlay，增量包只替换 1t DLA、graphs、YAML 和运行库。真实统计调用数、上下文、ID、首步、切换、每请求历时和热状态。保留原包校验。 |
| 7. 做诊断 | `cli192/tools/build_probe.sh`、`replay_delta.cpp`、`vision/src/probe_delta.py`、`align_recurrent.py`、`host.py`、`teacher_delta.py`、`report_delta.py` | 首层相同输入回放、主机解释器、独立 FP32 递归、固定历史真机 logits 及原始日志复算分开。摘要在 `vision/evidence/power_delta`，提交 `a8edc71`。 |

依照用户提供的 SDK 3.4.2 移植教程，原 `configuration_qwen35.py`、`modeling_qwen35.py`、`utils/const.py`、`utils/utils.py` 负责模型定义与注册。此次新增部分在既有 PTQ 和 CLI 后端，通用 KV 形状接口不能直接表达 18 份矩阵和卷积历史，使用专用静态图拼接与运行时。原 SDK、发行 CLI、LFM2.5 分支、驱动和设备频率策略均未改动。

## 4. 逐项实测

以下测速都在同一块 Titan 1 上运行。每个测速进程先预热一次。正式请求固定 128 个物理位置，每请求由 Prefill 产生首 ID，再运行 32 步 Decode。Prefill 与 Decode 吞吐按总 token 除以该阶段总时长，Decode 总时长由 CLI 报出的每轮速率反推。首 ID 从请求开始算起，图文包含视觉编码，排除加载、主机分词、JPG 转 RGB 和 ADB。P95 按每请求耗时排序取最近秩。首 ID、热切换与阶段时间存在包含关系，不重复相加。

### P0 同图同负载的 72 轮

| 单图 swap、1 个读取线程 | 30 秒单次 | 30 秒窗口、25 秒按需续期 |
|---|---:|---:|
| 运行 ID | 20261225_113153_917081 | 20261225_112730_286413 |
| 正式 Prefill / Decode token | 9216 / 2304 | 9216 / 2304 |
| Prefill / Decode 总耗时 ms | 19682 / 57579 | 11511 / 42125 |
| 加权 Prefill token/s | 468.24 | 800.62 |
| 加权 Decode token/s | 40.01 | 54.69 |
| 30 秒前启动的 38 轮 Decode token/s | 53.85 | 54.73 |
| 30 秒起启动的 34 轮 Decode token/s | 31.09 | 54.66 |
| 末六轮 Decode 中位 token/s | 30.78 | 54.61 |
| 单次 32 步 Decode 耗时 P95 ms | 1055.86 | 596.74 |
| 平均 Prefill + Decode ms | 1073.08 | 744.94 |
| HAL 的 SKIN 起止值 °C | 41.675 → 44.437 | 36.355 → 50.054 |

相同输入和生成 ID。以首次申请后的单调时钟划段，跨过 30 秒的请求按开始时间归组。续期在 25073、50119 ms 两次发生，原锁释放后重新申请耗时约 10.79、10.87 ms。三次句柄 590、591、592 均记录释放成功。30 秒后这组 Decode 提高 75.8%，全程提高 36.7%。此测试持续约 56 秒，温度与调度存在差异，续期组末端 SKIN 状态 2，无法据此保证无限时长稳态或忽略设备热保护。开发机未修改温控或频率。实际应用需要根据可接受的功耗、外壳温度和用户活动决定是否续期。

**原 19 图隔离验证**。单独保持 19 图与原库，在 `20261225_102302_698078` 分别运行 40 轮。30000/0、120000/0、30000/25000 三组全程加权 Decode 为 29.53、44.01、42.14，末六轮中位为 14.28、44.73、44.59。另在 `20261225_104714_437701` 先等待 33 秒才输入同样内容，30、120、120、30 秒各一进程，双方各 6 次正式样本。两种窗口的 Decode 中位为 9.95 和 38.24 token/s，等待时间未计入语言吞吐。USB 中断的 `20261225_103018_053412` 整组排除。

### P4 在相同 120 秒窗口对照

| 版本 | 正式请求 | 加权 Prefill | 加权 Decode | Decode 中位 | 平均 Prefill + Decode ms |
|---|---:|---:|---:|---:|---:|
| 原 19 图、CPU FP32 状态 | 80 | 799.04 | 38.87 | 44.91 | 983.42 |
| 单图 link、4 线程读取 | 80 | 710.06 | 52.35 | 52.36 | 791.54 |
| 单图 swap、1 线程读取，独立追加 | 40 | 800.09 | 54.98 | 55.03 | 742.02 |

前两行按 1、19、19、1 的顺序各 40 轮，运行 ID 依次为 `111905_860336`、`112044_397758`、`112230_402220`、`112353_767558`，均带 `20261225_` 前缀。静态回连的 Decode 加权提升 34.7%，中位提升 16.6%。19 图有慢轮，不能把整个加权差额归因于单个算子。link 的 Prefill 下降 11.1%，CPU 递归时间中位从 70.83 到 87.46 ms，Prefill 图本身保持不变。不能把阶段切换或模型共存当成稳态提速。

最后一行 `20261225_112557_508436` 用 swap，实测窗口是单次 120 秒，测量过程约 32 秒。其后独立 72 轮以 30 秒锁续期测得 54.69。优先选 swap 做吞吐对照。若目标侧重减少所有 API 交互，link 不用逐步更新登记。各自独立的设备调度和温度会影响结果，不能把一次最好的短测作为稳态。

### 速度拆分、视觉与上下文

| 负载 | 加载 ms | 视觉 ms | Prefill ms | 请求至首 ID ms | Decode 32 步 ms | Prefill / Decode token/s |
|---|---:|---:|---:|---:|---:|---:|
| swap 纯文本 128，72 轮续期 | 695.48 | 0 | 159.13 | 159.66 | 584.30 | 804.37 / 54.77 |
| swap 纯文本 128，短测 | 715.06 | 0 | 159.52 | 159.96 | 586.09 | 802.39 / 54.60 |
| swap 的 64 非图像 + 64 图像，短测 | 744.42 | 47.12 | 160.04 | 207.80 | 587.83 | 799.81 / 54.44 |

本表为中位数，加载仅每进程一次。短测为 `20261225_111631_096092` 第一种设置的每模式 3 轮。72 轮版的第一次 Decode 用时中位 18.20 ms，内含首次状态导入约 1.06 ms。后续单步库内时间中位约 17.85 ms，排除采样。平均每步 uSDK 计算约 16.10 ms。一次请求的两次形状切换中位分别为 0.072 和 0.077 ms。`Q35_RECURRENT` 单列矩阵反馈、历史与 KV 追加、词表读取，`copied_bytes` 只统计递归矩阵反馈。形状切换后的首次 K/V 迁移和状态导入发生在首个 Decode 步。

真实 JPG 自选输入 `20261225_113358_245651` 返回 dog，中文自选文本 `20261225_113338_180171` 返回巴黎。另用狗、人、狗和相同问题连续处理，返回 dog、person、dog，首尾 token 一致。文本和图文均以 1016+8 走满物理缓存 1024，图文逻辑位置为 968。图文只支持单张 256×256 图片、固定 64 图像 token、batch 1、单轮重置和贪心生成。未验证视频、多图、动态尺寸或其他 Dense 型号。

## 5. 正确性和容易踩的坑

1. **先验证单层端口**。原生 softplus 无法直接转换，本图中的 Log 路径又触发 NCC 的 Reshape 校验。令 `t=sigmoid(-abs(u)-log(2))`，用 `relu(u)+2*atanh(t)` 的 11 阶奇次级数逼近。160001 点 FP32 最大绝对误差 4.77e-7。显式 Tile 避免 [16,128,1] × [16,1,128] 双向广播的板端误差，按相同 DMA 数据复放首层，状态余弦由 0.380540 恢复至 0.99999989。K=1 BatchMatMul 外积也正确，但整机短测只有约 23.87 token/s。
2. **把状态和历史分开**。矩阵回连在当前指纹上验证有效。三帧历史做重叠的切片与拼接时，原位回连在第二个 Decode 步已经改变 logits，第五个输出 ID 开始偏离。测试 `20261225_110640_777482` 判为失败。正式 tile 保持 CPU 移位，可选 tile_history 使用独立输出，完成后再回写，禁止历史原位反馈。
3. **先对齐同一历史，再考虑自由生成**。独立 1024 步随机输入、FP16 回灌相对 FP32，状态最低余弦 0.99999779，读出最低 0.99999723。主机 SDK 解释器经 C++ 执行固定 128+8，19 图与单图共 9 份输出的 top-1 全同，最低余弦 0.99999828。以上均为数值测试。
4. **核对真机全词表**。按 248070 个有效词条比较。19 图 `110136_150043`、link `110024_035385` 和最终 swap `112918_406911` 同历史长题命中 121/129、8 个短题 33/39、视觉 11/17。19 图与单图逐位置 top-1 相同 185/185，完整 logits 字节相同 14/185。两种单图策略的 logits 相同 185/185。相对 FP32，长题平均 KL 从 0.11224 升至 0.11464，最低余弦从 0.80367 降到 0.78853。固定 128t 文本自由生成的第 9 个输出 ID 从 11 变到 421。保留此精度风险，不将 165/185 解释为开放问答准确率。
5. **区分构建和运行**。两次重建均得到相同 TFLite、libmtk_llm.so、graphs 和 YAML。NP8 `--disallow-bridge` 编译计划均为一个 MDLA_5_0 执行步骤，大小 385775622 B。原图拼接及编译耗时 42.19 和 18.30 秒，重建为 42.20 和 23.03 秒。两份 DLA 哈希前缀分别为 `d37a57e4` 和 `fc4498dd`，未实现二进制逐字节可复现。`20261225_113026_983533` 上板重测后，文本、图文分别 9/9 份 logits 与原图相同。完整 SHA 和结果在 `power_delta.json`。

## 6. 重建和复算

已有实测增量在 `D:\qwen3_5_np8\outputs\PowerDelta192\artifacts\recurrent\tile\d1`。还需要 `outputs/Vision192/device/text` 中的基础包，视觉可选 `device/vision1-cal4`。`bench_delta.py` 会按 `changes.json` 移除原 19 张 Decode 图的映射，加载新 DLA、运行库、graphs、YAML 和独立测试入口。`artifacts/d1` 与 `artifacts/recurrent/d1` 等早期阶段文件不作为发布版本。

使用本机归档的 `artifacts/tuned19` 和 WSL `artifacts/vision-inputs/fusion192/tuned19/fixed`。不要将重建目录指向原始 SDK、原部署或原测量目录。新的输出目录应位于 Windows 管理根目录内，以便 adb.exe 读取。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
export Q35_WORK="$U/work/q35-p0p4"
bash "$Q/cli192/tools/build_power.sh" main_power
bash "$Q/cli192/tools/build_power.sh" main_teacher
bash "$Q/cli192/tools/build_probe.sh"
# 给此次重建单独分配目录，保留原板测图的哈希
tag=$(date +%Y%m%d_%H%M%S)
export Q35_DELTA_WORK="$U/work/recheck-$tag"
export Q35_DELTA_OUT="$R/outputs/PowerDelta192/recheck-$tag"
bash "$S/build_delta.sh" tile 1
# 在已有 cal4 视觉清单的机器上运行完整缓存、线程、视觉和布局测试
Q35_RECURRENT=1 Q35_WORK="$Q35_DELTA_WORK/outer_tile/profiles/d1" bash "$S/unit.sh"
# 校验新建图。保留 Q35_DELTA_OUT 选择重建版本
python3 "$S/bench_delta.py" --base-run 20261225_111542_146974 --prefill 19 --calls 1 --kernel tile \
    --io swap --settings 0,0,0 --vision on --also-text --smoke --boundary --rounds 3
# 恢复选择已实测版本
unset Q35_DELTA_OUT Q35_DELTA_WORK
python3 "$S/teacher_delta.py" --base-run 20261225_111542_146974 --prefill 19 --calls 1 --kernel tile --io swap
python3 "$S/report_delta.py"
~~~

实际 SDK 入口是 `python -m mtk_llm_sdk.ptq qwen3_5 --fuse-runtime --recurrent --kernel tile --count 18 --groups 1 --probe`。构建脚本在专用解释器和隔离 overlay 中调用该入口。首个 Linear 层可选 `tile 18`，每三层分组可选 `tile 6`，完整合图选 `tile 1`。命令第二个值是每步调用次数。2 和 3 次只有布局测试，不计入整机成绩。主机固定历史与单步数值测试用下列命令。

~~~bash
(
 export Q35_WORK=/qwen3_5_np8/work/q35-p0p4/outer_tile
 source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
 "$PY" -u "$S/align_recurrent.py" --steps 1024
 cd profiles/d1
 Q35_STATE_IO=link Q35_COPY_THREADS=4 "$PY" -u "$S/host.py" --mode request --decode-calls 1 \
    --ids "$E/cases/text128.ids" --force-ids "$B/stage/text128.force" --steps 8 --save-logits --out logs/forced8.json
)
~~~

`report_delta.py` 只读取登记的实验和参考，不启动板测。新增对照可传 `--run 名称 时间目录`。重算需要保留原始 runs、主机工作目录和重建输入。汇总程序验收 41 组、628 次正式请求，覆盖不同消融和多种模式，禁止直接把这些组混成一个速度。D 盘 `outputs/PowerDelta192/results` 下 `power_delta.json` 为分组、精度与构建证据，`power_delta.csv` 为每组统计，`power_delta_trials.csv` 含预热标记及逐轮数据。`logs/build` 保存计划、构建、状态测试和单测日志。`runs` 各时间目录保留 CLI 日志、输入、清单和温度记录。原始日志和权重不进 Git。

## 7. 下一步

- 先评估热预算。72 轮续期的末端 SKIN 读数为 50.054 °C，不能用几分钟内的吞吐推断长期功耗或可接受的产品温度。下一次对照统一起始温度、分组交错，端上采集只读热状态并保持原厂热保护。
- 再尝试让 link 版本少读 DMA。分别统计 `append_ms`、`read_head_ms` 与 `pre_delta_ms`，验证能否同时保住 800 token/s 量级的 Prefill 和零重绑。保留 swap 作为同图对照。
- 128t 仍需处理 18 处 CPU 递归。先验证一层的有效行、短首块、跨块递归和卷积历史，再考虑分块图化。不能把 1t 循环直接复制 128 份后宣称可编译。
- 对更多独立的长文本和图文样本复核第一个分叉位置、KL 和任务准确率。若退化集中在特定层，再比较少量敏感层的混合精度。
