# Qwen3.5 Dense · NP8 · LLM SDK 3.4.2 · CLI 1.9.2

> **公开分支**　请从 [装配指南](SETUP.md) 开始。模型新增文件直接提供，原版接口的改动在 [changes](changes/) 中。下方原开发提交号、标签及本机归档路径用于追溯实验，完整安装包和板测文件需自行准备。设备编号已替换，运行前请显式指定实际序列号。

[学习目录](experiments/README.md) · [决策记录](experiments/decisions.md) · [本轮改动](experiments/CHANGES.md)

当前验证对象是官方 Qwen/Qwen3.5-0.8B Dense，单分片，1,746,942,600 字节，488 个张量。原始权重和索引在 D 盘 models/Qwen3.5-0.8B。来源与哈希在 artifacts/qwen3.5-dense/weights.json。其他 Dense 型号需要重新核对静态布局和量化，当前图、运行时与视觉形状只覆盖 0.8B。

## 默认转换器 8.16.0

从管理根执行 `bash environment/prepare.sh qwen3.5-dense`。原权重分段 PTQ 用 `bash branches/qwen3.5-dense/sdk342/scripts/ptq.sh on`。已验收权重的合图用 `bash branches/qwen3.5-dense/sdk342/scripts/build_merged.sh on`，两处参数均可独立改为 off。CLI 真机默认包位于 `outputs/Converter816/qwen3.5-dense/device`，使用单图 Prefill、单图 Decode 及可选 cal4。逐文件说明见 `experiments/lessons/CVT-816.md`。

原版 1.9.2 main 实测 128t 加 32 步，预热一次、五次中位数。文本 1225.82 / 53.71 token/s，图文 1225.30 / 54.57 token/s。板测为 tuned19 和 cal4 参数重建合图，另行从原权重验证 199 张分段图。早期 19 图设备回放用 `run.py --legacy`。旧的 W4、W8、mix 和多图配置仍按历史包复核。

## 早期 8.13 单图 Prefill 和 Decode 复验

2026-12-25，使用同一 CLI 1.9.2 扩展运行库、tuned19 W4A16 和 1t 单图，测得每个 128t 块的语言提交从 19 次降至 1 次。固定 128+32 各 1 次预热、5 次正式。纯文本 Prefill 从 809.06 升至 1239.93 token/s，图文从 809.20 升至 1238.85 token/s。单图版 Decode 分别为 54.69 和 54.34 token/s。图文包含 64 个图像位置，板端视觉用时 45.51 ms，另计一次编码。原版 main 也已单独实测。

在 `vision/PREFILL_VISION.md` 的环境配置下显式使用 `--prefill 1 --calls 1 --kernel tile --io swap --settings 30000,25000,0`。固定历史下两版 top-1 相同 183/185，纯文本自由生成第 29 个 ID 有差异。保留 19+1 回退。时间口径、视觉像素、复现步骤及限制见该教程，精简证据在 `vision/evidence/prefill_recheck`，原始数据在 `outputs/PrefillRecheck192`。

## 19+1 基线与 PowerHAL 续期

新增实测和逐文件教程见 `vision/POWER_DELTA.md`，汇总在 `vision/evidence/power_delta`。这一阶段的纯文本吞吐设置是 `--prefill 19 --calls 1 --kernel tile --io swap --copy-threads 1 --settings 30000,25000,0`。Titan 1 连续 72 轮加权 Prefill 800.62、Decode 54.69 token/s，末六轮 Decode 中位 54.61。每个 128t Prefill 块保留 19 次，1t Decode 变为一次计算提交。swap 还有矩阵端口重绑，追求零动态重绑可用 link 和 4 个读取线程。正式主程序未覆盖，单独的 main_power 使用原 1.9.2 的 PowerHAL 接口。

下列内容为原 19 图和视觉基线。本分支已在 Titan 1 实测纯文本和单图视觉。完整教程、同文换图、校准数据、短测和 40 轮持续性能见 vision/BOARD.md。独立的单文件教学 Skill 在 skill/mtk-qwen35-sdk342-fusion/SKILL.md。精简证据在 vision/evidence，原始日志在 D:\qwen3_5_np8\outputs\Vision192\runs。发行版 main 保持原样，使用分支内的 CLI 1.9.2 uSDK 运行库。

## 教学目录与提交

| 步骤 | 文件 | 修改与边界 |
|---|---|---|
| 1. SDK 模型接入 | sdk342/mtk_llm_sdk/models/llm/configuration_qwen35.py、modeling_qwen35.py | 解析 text_config、层序、门控、部分 RoPE 和 Dense 权重名。实现 Attention、DeltaNet、MLP、Decoder、Chunk 和 Tail。复用 CommonConfig，Chunk/Tail 提供 JIT 与 PTQ 输入。 |
| 2. 注册 | sdk342/mtk_llm_sdk/utils/const.py、utils/utils.py | 在 SUPPORTED_LLMS 加 qwen3_5，配置、Chunk、Tail 解析及 fast tokenizer 分派。前两步合为相对发行 wheel 的独立四文件提交 56af6de。 |
| 3. 浮点与量化 | inference_float.py、q35_float.py、ptq.py、q35.py、q35_calibrate.py | 复用 SDK tokenizer，独立 FP32 参考、多步缓存、短 Chunk 与 Tail JIT，按实际激活校准。W4A16 语言采用已有 tuned19，复用 38 张 DLA。使用专用静态分段定形，通用 shape_fixer 的统一 KV 接口无法描述两类状态。 |
| 4. 融合 | q35_fusion.py、q35_chain.py、cli192/runtime/chain.h、cache.h、state.h、pool.h | Linear 四抽头卷积展开后随投影入图。输出投影、残差、MLP、可选完整 GQA、下一层输入投影合图。18 处 CPU FP32 递归边界。每个 Prefill 块及每次 Decode 各 19 次。独立管理 3 帧 INT16 卷积历史、FP32 递归和 6 层 FP16 K/V。 |
| 5. 视觉 | sdk342/mtk_llm_sdk/q35_vision.py、ptq.py，提交 b91e0ad | 原有投影量化参数配合 SDK NRP 图接口，接入 Patch、位置、12 层视觉 Transformer 和 Merger。NP8 ncc-tflite 单图、4 图、14 图。只支持单幅 256×256 RGB，256 patch 合并成 64×1024。 |
| 6. CLI | cli192/jni/prebuilt/src/mtk_llm.cpp、executor/neuron_usdk_executor.cpp、runtime/vision.h、q35_cli.h、hybrid.h | 基于 08e9cbb 纯文本分支点，4431309 接入可选图像。原版 main，DMA、右补位、两种形状常驻。hint_num_prompt_tokens 每请求只编码一次。物理 KV 计数与 MRoPE 网格坐标分开。只支持单实例贪心、单轮重置。 |
| 7. 验证 | vision/src/host.py、verify_encoder.py、unit.sh、check_cli.py、run.py、metrics.py | 真实 RGB、同文换图和重入、边界缓存、物理 mask、异常占位、日志解析及分阶段统计。 |
| 8. 设备纠偏 | q35_vision.py、vision.h、diagnose_device.py、compare_stages.py | 提交 d9d2fb5 修复 Merger 归约中的 FP16 平方溢出。82e27a7 复用分段 DMA 并提供诊断。16b3c5e 通过逐层消融保留四个可选 W8 block。 |
| 9. 重新校准 | vision_calibration.py、q35_vision_calibrate.py、reproduce.sh | 提交 5f58d5b 与 1aa0c56 新增 cal4。独立采集 28 个样本，重新拟合 51 个投影并更新非零偏置，保留 INT16 接口。 |
| 10. 板测归档 | bench_device.py、holdout.py、device_report.py、collect.py | 核对 13 组、37 份诊断、8 张独立样图及 30 秒窗口对照。每项结果可追溯到 runs 目录。 |
| 11. 递归合图 | q35_recurrent.py、recurrent.h、power_window.h | 1t 用 tile 外积，18 份 FP16 状态单独回灌，CLI 扩展按需续期。 |
| 12. 单图 Prefill | q35_prefill.py、prefill.h、package_prefill.py、bench_delta.py、check_prefill.py | 分块求解替代高次幂，实测有效行和独立状态，重算板端及 FP32 词表，验证 19+1 和 1+1。 |

## 在 Ubuntu-22.04-D 运行

从任意目录执行。设备命令使用固定平台 mt6897、默认序列号 YOUR_ADB_SERIAL，可传 --serial。每次新建独立目录，核验文件哈希，不覆盖原部署。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
# 纯文本主机检查
python3 "$S/run.py" --backend host --vision off --prompt '法国的首都是什么？' --steps 4
# 真实 JPG 转 RGB 与图像占位，使用解释器做主机检查
python3 "$S/run.py" --backend host --vision on --image "$E/images/dog.jpg" --steps 4
# 仅传语言包，经 1.9.2 执行 128+32，一轮预热三轮正式
python3 "$S/run.py" --backend device --vision off --suite
# 传语言及单张视觉 DLA，含同文换图、文本、图文、同文本去图和 1016+8
python3 "$S/run.py" --backend device --vision on --suite
# 自选样图。建议显式选用重校准 W4，默认切分为 1 图，也可用 --profile 4 或 14
python3 "$S/run.py" --backend device --vision on --precision cal4 --image "$E/images/portrait.jpg" --steps 4
~~~

原版命令行位于各独立设备目录。比如已放好 dog.rgb 和 class_dog.ids，可用下列命令。

~~~bash
LD_LIBRARY_PATH=. Q35_VISION=off ./main qwen35.yaml -i test.ids --read-tokens -m 8
LD_LIBRARY_PATH=. Q35_VISION=on Q35_IMAGE=dog.rgb ./main qwen35.yaml -i class_dog.ids --read-tokens -m 4
~~~

仅用环境变量开视觉还需要合法占位，示例脚本自动生成。Q35_IMAGE_LIST 每个请求对应一行，和 Q35_IMAGE 二选一。图像用 bicubic 固定缩放，时间轴复制两帧。8×8 网格比物理长度少推进 56 个位置。不能直接输入视频、多图或动态分辨率。

## 从归档固定输入重建

~~~bash
bash /mnt/d/qwen3_5_np8/environment/prepare.sh qwen3.5-dense
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
bash "$S/reproduce.sh" build
bash "$S/reproduce.sh" float
bash "$S/reproduce.sh" host
# 重建改良版前先按 vision/BOARD.md 准备校准样例
bash "$S/reproduce.sh" cal4
# 仅需纯文本时，独立使用下列两步，无需生成视觉图
bash "$S/build.sh" text
python3 "$S/package.py" --text-only
~~~

依赖本机归档在 /qwen3_5_np8/artifacts/vision-inputs 的 W8/W4 视觉投影、语言 TFLite 及 FP32 参考，D 盘 artifacts/tuned19 的 W4 语言 DLA 和分词器。本次未从原始权重重跑整套语言 PTQ。单次推理输出在 outputs/Vision192/runs 的独立时间目录。vision/src/collect.py 从固定清单核对本轮四种精度的编译、主机及真机数据，必须保留对应的 work/q35-device-*、work/vision-check 和板测文件。

## 原 19 图基线结果与判断

| Titan 1 负载 | 视觉 ms | Prefill token/s | Decode token/s | 请求至首 ID ms | 连续 40 轮加权 Decode token/s |
|---|---:|---:|---:|---:|---:|
| 纯文本 128 | 0 | 793.14 | 44.99 | 161.85 | 25.70 |
| 默认 w4，64 非图像 + 64 图像 | 45.51 | 793.42 | 44.71 | 208.27 | 25.42 |
| 推荐 cal4，64 非图像 + 64 图像 | 45.31 | 801.50 | 44.68 | 207.45 | 25.25 |

短测以 4 个独立进程各预热 1 次，再各取 3 个样本，报告各列中位数。每个请求由 Prefill 产生首 ID，再运行 32 步 Decode。首 ID 含视觉，不含初始化、主机预处理及传输。语言图相同，图文与纯文本的微小 Decode 差别不构成提速证据。长期吞吐请同时参考 40 轮加权值与末六轮，详情见 vision/BOARD.md。

视觉主路径每次请求 1 次 uSDK。语言每 128t 块或 1t 步执行 19 次 uSDK，DeltaNet 递归保留在 CPU FP32，采用 CPU 与 MDLA 混合执行。cal4 与原 w4 单图同为 52,282,983 字节，8 张独立图片对 FP32 特征的平均余弦从 0.814851 提高到 0.933373。两者固定八选一均为 8/8。主机固定历史逐 ID 命中由 12/17 变为 11/17，不能据此宣称生成质量整体提升。两种模式都走到 1024 个物理位置。
