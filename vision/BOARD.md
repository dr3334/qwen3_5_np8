# Titan 1 上的 Qwen3.5-0.8B 单图视觉与纯文本

2026-12-25 实测，MT8792 / mt6897，双核 MDLA 5.0，Android API 36。模型分支 qwen3.5-dense。SDK 3.4.2、Converter 8.13.0、NP8 8.0.11 build20260211、NCC 8.2.31。CLI 1.9.2 保留原版 main，通过本分支 libmtk_llm.so 调 uSDK。默认语言和视觉的线性投影都使用 W4A16。归一化、注意力部分浮点运算和状态的精度单列。

## 1. 先选择运行模式

Ubuntu-22.04-D 已有本次设备包时，直接执行下列命令。每次创建独立目录。若本地和设备上都还保有同一份完整的 runs 目录，可加 --base-run 20261225_083133_091380 来复用哈希相同的文件。新板首次运行省略该参数。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
python3 "$S/run.py" --backend device --vision off --suite
python3 "$S/run.py" --backend device --vision on --precision w4 --suite
python3 "$S/run.py" --backend device --vision on --precision cal4 --image "$E/images/dog.jpg" --steps 4
python3 "$S/run.py" --backend device --vision on --precision mix --image "$E/images/dog.jpg" --steps 4
python3 "$S/run.py" --backend device --vision on --precision w8 --profile 1 --image "$E/images/portrait.jpg" --steps 4
~~~

纯文本只部署 device/text。图文额外选择 vision1-w4、vision1-cal4、vision1-mix 或 vision1，最后一个对应 W8。建议显式选择 cal4，默认 w4 保留原始量化基线。传入 4 或 14 切分时使用匹配的清单。只有 256×256 RGB 单帧，batch=1，单轮贪心。脚本用 bicubic 缩放，主机读 JPG、转码、分词和传输在独立阶段进行。设备读取原始 RGB，按双帧复制和 2×2 合并次序产生 256 个 patch，生成 64×1024 embedding。视觉只在请求开始时计算一次。换图需同时给出正确的图像占位符。只发文字请求时不会读图、加载视觉权重或运行视觉 DLA。

## 2. 核对实际切分和调用

| 文件或提交 | 做法与原因 | 验证方法 |
|---|---|---|
| SDK 四文件 56af6de | 按 text_config 注册 Dense、Chunk、Tail 和 tokenizer。18 个 Linear 与 6 个 Full 使用实际层序。 | 对 sdk342-cli192-vendor 检查四个文件的差异。拒绝 MoE。 |
| q35.py、q35_calibrate.py、q35_fusion.py、q35_chain.py | 量化投影并定形。Linear Conv1D 展成四组切片、乘法、加法和激活。将输出投影、残差、MLP、可选 Full Attention 整层和下一 Linear 输入侧合并。 | tuned19 语言 DLA 复用已校准的 128t/1t 版本。每个形状 19 张，末段含词表头。只统计每个真实 Prefill 块和 Decode 步。 |
| cli192/runtime 下的 cache.h、state.h、pool.h、chain.h | 18 份 CPU FP32 DeltaNet 递归状态按头更新，另存 3 帧 INT16 卷积历史，6 层 GQA 独立管理 FP16 K/V。两形状常驻，首个 Decode 包含缓存转存。 | 128+32 语言调用 19+608。1016+8 是 152+152。形状切换时间与稳态 Decode 单列。 |
| q35_vision.py、ptq.py | 原有视觉投影配合 SDK 的图接口补入 Patch、位置、归一化、二维旋转、注意力、MLP 和 Merger。单图包含 51 个 Conv2D、24 个 BatchMatMul、12 个 SoftMax。 | 每种精度分别编译 1、4、14 张图。四种精度合计 76 份视觉编译计划全部单步 MDLA_5_0，按 TFLite、DLA 哈希核对。 |
| vision.h、q35_cli.h、hybrid.h | 物理 cache 逐 token 推进。图像使用 8×8 网格，逻辑位置仅推进 8。分段复用前段 DMA 输出，最后一段 FP16 批量转 FP32 再查有限值。 | 测试 70 种跨块切分、异常图像和重复输入。4/14 图每条边省去 384 KiB 显式复制。 |
| run.py、metrics.py、bench_device.py | 使用 CLI 的 --read-tokens 和 --one-prompt-per-line，每个输入先读再汇总，修复同文去图重复计数。 | 按实际长度重算，逐行拒绝缺失、错误版本、错误图数、异常调用数和缓存位置。 |

### 对照 SDK 3.4.2 教程

- configuration_qwen35.py 定义 Qwen35Config，通过 CommonConfig 继承 BaseLLMConfig。解析 text_config、层序、头维与卷积宽度，按实际键名定义 fc_names、delta_names、norm_names 和 embedding_key。拒绝 MoE。
- modeling_qwen35.py 提供 Attention、DeltaNet、MLP、Decoder、Chunk 与 Tail。Chunk 和 Tail 继承对应基类，实现 forward、get_jit_trace_inputs、权重映射，并由 SDKInputs 提供 get_ptq_inputs 的形状、数值范围、校准及评估生成器。
- utils/const.py 与 utils/utils.py 完成模型注册，解析配置、Chunk、Tail 并复用已有 fast tokenizer。没有新建重复的分词器。inference_float.py 和 q35_float.py 的归档结果在官方视觉 embedding 条件下对齐语言浮点输出，38 个位置的 Top-1 全部相同。
- 本项目在通用流程之后加入专用定形和跨层合图。统一 KV 描述不足以表示卷积历史与 FP32 递归状态，故 128t 和 1t 由 q35.py、q35_fusion.py、q35_chain.py 专门处理。语言沿用已校准的 38 张 tuned19 图，本轮没有重新跑整套语言 PTQ。CLI 保留发行版 main，扩展分支的 libmtk_llm.so 执行混合状态调度。

## 3. 定位精度下降，再决定保留哪些高精度层

首次尝试 W8，狗图被判成人。用 diagnose_device.py stages 导出输入和 14 段真实缓冲，用 compare_stages.py 把同一份输入交回 SDK 解释器。像素整数逐项相等，第 11 层输出累计余弦为 0.999922 / 0.999931。到 Merger 才出现偏差。狗图和人像的峰值达 2374 / 1674，直接用 FP16 求平方有溢出风险。

提交 d9d2fb5 仅修改 Merger 的方差归约。中心化后先除 32，求均方再乘 1024，原始 epsilon 保留 1e-6。同输入余弦从 0.873022 / 0.930892 提升到 0.999915 / 0.999916。修正前后的原始记录见 results/alignment.csv。提交 82e27a7 增加专用诊断及分段 DMA 共享。开启 Q35_DUMP_STAGES、Q35_DUMP_VIS 或 Q35_DUMP_LOGITS 时只做检查。

sensitivity.py 用 14 图单独替换 Patch、各 block、Merger 共 19 种组合。第 10 层单独恢复 W8 收益最大。提交 16b3c5e 提供 mix，保留 0、2、10、11 四层的 QKV、输出和 MLP 投影为 W8。其他视觉投影沿用 W4。两张照片的翻转版参与过初次视觉校准，选层本身也使用这两张图，故另设 8 张独立样本。

### 重新校准 W4 视觉投影

提交 5f58d5b 和 1aa0c56 将新配置命名为 cal4。vision/src/vision_calibration.py 用系统 Python 加载官方视觉部分，以 12 张不同的图、12 张水平翻转图和 4 个纯色块采集 28 组输入。记录 Patch、12 层各四个投影以及两个 Merger 投影。每个前段投影 7168 行，Merger 每个投影 1792 行。新校准不含狗图、人像和以下独立八图。旧 W4 的激活尺度与原投影仍作为接口和对照保留。

sdk342/mtk_llm_sdk/q35_vision_calibrate.py 复用 q35_calibrate.py 的 GPTQ 权重拟合，按激活二阶矩和 0.05 阻尼做逐通道 W4 裁剪与误差补偿。用同一校准集逐行比较误差，87808 个输出通道中有 1 行保留原权重编码。输入、输出 INT16 参数保持原样。非零偏置按原输入尺度与新逐行权重尺度之积重新编码为 INT32。导出后重读并比较数据与量化参数。q35_vision.py 仅在显式选择 cal4 时读取这批投影。

| 视觉配置 | 单图字节 | 单图 NCC 编译秒 | 板端与 FP32 特征余弦，狗 / 人 | 另 8 图平均余弦 | 八选一严格匹配 |
|---|---:|---:|---:|---:|---:|
| W4 默认 | 52,282,983 | 3.966 | 0.826256 / 0.830645 | 0.814851 | 8/8 |
| cal4 重校准 W4 | 52,282,983 | 4.640 | 0.944953 / 0.958198 | 0.933373 | 8/8 |
| mix | 66,143,271 | 4.636 | 0.901392 / 0.895122 | 0.896114 | 8/8 |
| W8 | 100,691,421 | 3.066 | 0.994192 / 0.998283 | 0.997865 | 8/8 |

12 个视觉组合各自在同一进程以相同问题输入狗、人、狗，都返回 dog、person、dog，首尾生成 ID 相同。人像量化首 ID 为 8716，FP32 为带前导空格的 1637，逐 ID 评分保留这个差异。独立样本包括猫、咖啡、马、火箭、摩托车、宇航员、硬币、草地，官方 FP32 也是 8/8。独立评估使用固定 112 个输入位置，在返回文本去掉首尾空白后比较。cal4 最低的马剪影特征余弦为 0.824702。小样本不能代表开放域正确率。图文描述也可能误判人物、品种和细节。W4 图文去掉图像后仍会生成虚构的场景，不能用文本描述流畅度替代视觉检查。

### 正确性与诊断的统计范围

设备主清单含 1 个纯文本组合和 12 个视觉组合，共 387 条请求，含 40 条预热和 37 条诊断，另有独立评估与计时窗口对照。37 份诊断的 165 个位置均读出完整 248320 行 logits，在 248070 个有效词表位置上重算 argmax，与 CLI 输出逐项相同。四种视觉精度各检查三个输入，1、4、14 图的视觉特征与完整 logits 在每组内逐字节相同。这里验证切分和取词的一致性。

主机使用 SDK PyInterpreter 与同一 C++ 状态逻辑。纯文本 128+8 的 logits 与原 tuned19 主机基线逐字节相同。图文自由生成和强制参考历史分别记录。按固定历史逐位置与官方 FP32 比较，数据见下表。

| 主机图文回放 | Top-1 相同位置 | 平均 logits 余弦 | 最低 logits 余弦 |
|---|---:|---:|---:|
| w4 | 12/17 | 0.947126 | 0.890276 |
| cal4 | 11/17 | 0.948407 | 0.874280 |
| mix | 11/17 | 0.945689 | 0.859426 |
| w8 | 11/17 | 0.951091 | 0.870949 |

cal4 的视觉特征明显更接近 FP32，逐 ID 匹配少一个位置。差异出现在 image128 的第 6 个预测，参考与 w4 为带前导空格的 white，cal4 为逗号。17 个位置含终止符，其中两处人像回答受前导空格影响。建议在相同体积下优先评估 cal4，保留 w4 默认值以便重现对照。

## 4. 读速度记录

主表采用 4 个独立进程，每进程 1 轮预热和 3 轮正式，共 12 个正式样本。各列独立取中位数。纯文本为 128 个文本 token。图文为 64 个非图像位置含模板控制符、64 个图像位置。固定输入跑满 32 步 Decode，另有第一个由 Prefill 产生的 ID。每个阶段用自己的 token 数及时间计算。

| 模式 | 加载 ms | 视觉 ms | Prefill ms | Prefill token/s | Decode ms 估算 | Decode token/s | 请求至首 ID ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 纯文本 | 741.81 | 0 | 161.39 | 793.14 | 711.27 | 44.99 | 161.85 |
| W4 单图 | 799.07 | 45.51 | 161.33 | 793.42 | 715.77 | 44.71 | 208.27 |
| cal4 单图 | 780.07 | 45.31 | 159.70 | 801.50 | 716.24 | 44.68 | 207.45 |
| mix 单图 | 809.31 | 44.83 | 159.89 | 800.59 | 713.29 | 44.86 | 205.99 |
| W8 单图 | 805.10 | 44.97 | 159.96 | 800.19 | 708.62 | 45.16 | 206.02 |

- 加载包括视觉初始化，w4 为 25.33 ms，cal4 为 23.80 ms。首 ID 从运行库接收请求起算，含图像读取、patch、视觉、注入和取首 ID，排除加载、主机预处理、传输、反分词和打印。cal4 的视觉同步 uSDK 为 44.23 ms。1 / 4 / 14 图视觉耗时为 45.31 / 47.61 / 54.03 ms。w4 对应 45.51 / 48.67 / 54.64 ms。4 图和 14 图各 3 轮，仅作切分参考。各精度使用同一套语言图，短测微小差异不足以推断 Decode 提速。
- CLI 的 Prompt Mode 在未填满静态块时可能使用补齐长度。报告采用实际长度除以 Done analyzing prompt 时间。去掉图像及两枚起止标记后相同文本实际 62 个 token，cal4 测试中的同文去图对照 Prefill 为 460.28 token/s，Decode 为 44.95 token/s。此时只执行纯文本。CLI 只打印生成速率，Decode 累计时间用实际步数反推。库内计时另列。
- 纯文本 / cal4 图文向 Decode 切换为 0.073 / 0.071 ms，首次 Decode 为 22.65 / 22.71 ms，剔除首步的库内每步为 21.77 / 21.96 ms。形状常驻主要节省切换时间。同步 uSDK 的测量含等待。
- 1016+8 共 1024 物理位置，纯文本逻辑 1024，图文逻辑 968。3 次正式中位数，纯文本为 807.08 / 44.46 token/s，w4 图文为 799.38 / 44.14 token/s，cal4 图文为 779.67 / 44.00 token/s。另测文本 1/2/3/127/129/130/256/896/897/1023，图文 129/151/196/197/897/1023。

## 5. 复现长期降速

| 40 轮单进程 | 全程加权 Prefill / Decode，token/s | 末 6 轮中位数，token/s | Decode 每步同步 uSDK，首 6 到末 6，ms | CPU DeltaNet 每步，首 6 到末 6，ms |
|---|---:|---:|---:|---:|
| 纯文本 | 621.40 / 25.70 | 385.30 / 10.89 | 19.46 → 57.68 | 1.81 → 18.47 |
| W4 单图 | 626.29 / 25.42 | 407.19 / 10.52 | 19.52 → 58.67 | 1.80 → 19.40 |
| cal4 单图 | 608.80 / 25.25 | 332.70 / 11.95 | 19.59 → 54.47 | 1.83 → 16.37 |

全程含首轮，每组 5120 个输入位置及 1280 个 Decode 步，各自用总 token 除以累计阶段时间。第 31 轮附近三组都开始持续下降。CLI 的 jni/main/main.cpp 在读输入前构造 ScopePerformancer，jni/utils/NPUWareUtilsLib.h 默认 30000 ms。diagnose_device.py window 用同一条管道按立即、等 33 秒、等 33 秒、立即的顺序送入相同的纯文本，各进程预热一次。两组各 6 次正式，立即组 Decode 中位数 45.14，等待组 11.39，生成 ID 完全相同。等待时间没有计入 Prefill 或 Decode。空等也能复现，与默认窗口吻合，未独立排除调度和其他电源管理因素。全程未改驱动、频率或系统策略。

## 6. 复建与复查

### 6.1 复用已保存的固定输入

本机工作目录已有样例 wheel，仅用于读取图片。需要补齐时在 Ubuntu-22.04-D 的系统 Python 3.10 执行下面的下载命令。脚本校验 wheel 的 SHA256。官方浮点参考采用系统 Transformers 5.16.1。reference 子目录只为该进程提供 Jinja2 和 MarkupSafe，避免改动系统 Python 或 SDK 虚拟环境。

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
base="$U/work/vision-check"
mkdir -p "$base/data" "$base/reference"
# 本机文件已在时跳过下载
python3 -m pip download --no-cache-dir --no-deps --only-binary=:all: --dest "$base/data" scikit-image==0.24.0
for name in jinja2 markupsafe; do
  test -e "$base/reference/$name" || ln -s "$U/environment/sdk342-venv/lib/python3.10/site-packages/$name" "$base/reference/$name"
done
python3 "$S/holdout.py" prepare --wheel "$base"/data/scikit_image-0.24.0-cp310-*.whl
PYTHONPATH="$base/reference" python3 "$S/holdout.py" reference
# 需要重新拟合与编译时执行，已有包可直接跳到设备测量
bash "$S/reproduce.sh" cal4
python3 "$S/holdout.py" measure --precision cal4
~~~

重建会写入对应工作目录和设备包，请先保留要比较的发布记录。完整重建需要分支 README 所列固定输入。w4、mix、w8 可分别设置 VISION_PRECISION 后执行 reproduce.sh build。主机回放按精度分别执行 VISION_PRECISION=cal4 bash "$S/reproduce.sh" host 等命令。本次按组件运行校准、量化、编译、打包及主机检查。合并后的复现脚本已做语法检查。

### 6.2 单测、设备和结果校验

~~~bash
source /qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
bash "$S/unit.sh"
python3 "$S/check_cli.py"
python3 "$S/bench_device.py" --precision off --rounds 4 --extended --diagnostics --sustained 40
python3 "$S/bench_device.py" --precision w4 --rounds 4 --extended --diagnostics --sustained 40
python3 "$S/bench_device.py" --precision cal4 --rounds 4 --extended --diagnostics --sustained 40
python3 "$S/diagnose_device.py" window
python3 "$S/diagnose_device.py" stages
# 此处使用已归档的 stages 目录名。对新测数据改成实际目录名
export VISION_PRECISION=w8
source "$S/env.sh"
"$PY" "$S/compare_stages.py" "$E/runs/20261225_091347_362153"
python3 "$S/device_report.py" "$Q/vision/evidence/measured_runs.json"
python3 "$S/collect.py"
~~~

同一台板顺序执行。对 mix、w8 单图沿用 --rounds 4 --extended --diagnostics。四种精度的 4 和 14 分段另用 --profile 4 或 14、--diagnostics。重新实测后将新目录名写入独立的 JSON 清单，再给 collect.py 传 --manifest。原清单绑定本次发布包哈希，重编后若图文件变化应重测。

使用分支完整源码时，collect.py 默认读取 vision/evidence/measured_runs.json。单独使用导出的代码补丁时，需保留本机归档，并用 python3 "$S/collect.py" --manifest "$E/results/measured_runs.json" 指定清单。重汇总会覆盖 results 中的同名表。原始数据在 outputs/Vision192/runs。results/device.csv、trials.csv、quality.csv、holdout.csv、window.csv、compile.csv 分别记录分组、逐轮、输出检查、独立样本、时序对照与编译。早期主机和旧运行库归档在 archive/bf046c8。发生过一次 APUSYS 邮箱超时，纯文本也受影响。经授权正常重启 Titan 1 一次，恢复原调试板的 adb root 后重测。故障日志留在 20261225_083133_091380 和 20261225_083956_289341，未进入正式数据。

## 7. 下一轮优化顺序

1. 优先剖析 30 秒前后的 uSDK 等待、CPU 调度和 18 层 FP32 递归。对照末六轮与第 35–40 轮的耗时分布。诊断与测速进程分开，保留原有设备策略。
2. 保持 cal4 单图与 19 次语言调用，增加独立 OCR、细粒度识别、颜色、计数和多样宽高比的评估。先测原图压缩到固定正方形的损失，再决定是否引入其他静态尺寸或敏感层 W8。不能从八选一推断开放问答能力。
3. 细分跨段输出，检查末段未消费的残差和门控复制。继续减少 uSDK 调用需要跨越 CPU FP32 的递归依赖，须先验证 MDLA 状态更新精度或新的状态接口。多图、视频、其他 Dense 尺寸、长于 1024 的上下文均未实测。
