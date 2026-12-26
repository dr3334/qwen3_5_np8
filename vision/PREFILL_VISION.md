# Qwen3.5-0.8B · Titan 1 单图 Prefill 与视觉复验

2026-12-25，官方 Qwen/Qwen3.5-0.8B Dense，Titan 1（MT8792 / mt6897，双核 MDLA5.0），SDK 3.4.2，Converter 8.13.0，NP8 8.0.11 build20260211，NCC 8.2.31，CLI 1.9.2 uSDK。仅覆盖 batch 1、128t / 1t、1024c、单轮贪心和可选单幅图片。本轮复用 tuned19 的 W4A16 校准结果、tile 单图 Decode 和 cal4 视觉图，重建 128t 图及运行库，未重跑整套语言 PTQ。

## 1 先看实测

`19+1` 表示每块 Prefill 19 次、每步 Decode 1 次语言计算提交。`1+1` 表示两者各一次。按 `NeuronExecution_compute` 计数。图文每个请求另有一次视觉编码。首 ID 由 Prefill 产生，再 Decode 32 步，合计返回 33 个 ID。128+32 的纯文本请求总提交从 51 降到 33，图文从 52 降到 34。

同一运行库、同一组固定输入、tile + swap、1 个读取线程。每组独立进程预热 1 次再测 5 次，表内各列独立取中位数。`main_power` 按 30000 ms 申请，25000 ms 续期。`main` 使用发行版原程序，加载本分支运行库。Decode 毫秒由 CLI 打印的速率与实际步数反推。请求至首 ID 含板端视觉，排除初始化、主机处理、传输和最终文本显示。

| 入口与负载 | 配置 | Prefill ms | Prefill token/s | Decode 32 步 ms | Decode token/s | 请求至首 ID ms |
|---|---|---:|---:|---:|---:|---:|
| main_power 纯文本 | 19+1 | 158.209 | 809.06 | 582.75 | 54.91 | 158.87 |
| main_power 纯文本 | 1+1 | 103.232 | 1239.93 | 585.09 | 54.69 | 103.63 |
| main_power 图文 | 19+1 | 158.181 | 809.20 | 579.21 | 55.25 | 204.06 |
| main_power 图文 | 1+1 | 103.322 | 1238.85 | 588.93 | 54.34 | 149.20 |
| main 纯文本 | 1+1 | 104.482 | 1225.09 | 591.29 | 54.12 | 104.89 |
| main 图文 | 1+1 | 102.961 | 1243.19 | 588.29 | 54.40 | 150.72 |

纯文本 Prefill 吞吐提升 53.26%，请求至首 ID 缩短 55.24 ms。图文分别为 53.10% 和 54.86 ms。两版 Decode 使用相同的 DLA，本次短测数值略低。单图版纯文本初始化 634.37 ms，图文 664.00 ms，后者含视觉初始化 25.39 ms。切到 Decode 再切回分别为 0.060 / 0.080 ms 和 0.068 / 0.076 ms。额外部署完全移除视觉 DLA 和 vision.graphs 的纯文本包，128+32 为 1225.16 / 54.45 token/s。

同一纯文本单图包另跑 1 次预热和 56 次正式，按各阶段总 token 除以总耗时计算。以请求开始时间分组，30 秒前 41 轮为 1235.04 / 54.36，之后 15 轮为 1233.60 / 54.37，全程 1234.66 / 54.36 token/s。25.002 秒续期一次，两次申请均成功释放。末六轮 Decode 中位数 54.56。结束 SKIN 43.783 °C，状态 1。结果仅覆盖约 40 秒。

## 2 为什么可以从 19 次降到一次

1. 查 `cli192/runtime/chain.h`。原图先跑首层投影和卷积，再经过 18 处 CPU FP32 递归。每次得到状态后，后段图才能继续门控、投影、残差、MLP、可能的 Full Attention 和下一个 Linear 的输入投影。依赖决定了 1+18 次调用。128 是块宽。
2. 查 `sdk342/mtk_llm_sdk/q35_prefill.py`。将每层块内的串行依赖写成下三角系统，按 2、4、8、16、32、64、128 行逐级合并。有效行掩码关闭补位部分的写入与衰减。早期高次幂算法在真实输入的 13 号输出达到 5.54e11，保留旧工件的禁用检查。分块版与逐步 FP32 递归对照 7 组，含重复 K，最大绝对误差 6.64e-7 以内。
3. `q35_recurrent.py` 连接 18 个 Linear、6 个 Full、MLP 和词表头，保留 124 个 W4 矩阵。`q35.py` 用 NP8 ncc-tflite，启用 `--disallow-bridge`。128t 图 55 入、53 出，NCC 计划为 1 个 MDLA_5_0 执行步骤。编译耗时 152.657 秒，393,992,832 字节。DLA 的 SHA256 为 `f4a7704b81532ac2f5f012d85e2b5d5744bf7f972795e61dd8fc0ab00ab13df3`。
4. `vision/src/package_prefill.py` 核对分块算法、尺度和端口。`cli192/runtime/prefill.h` 按 uSDK 实际布局给 53 号输入分配 1024 字节，用 `valid[4*i]` 写有效行。54 号输入 256 字节，one-hot 选择最后一个有效行。`q35_cli.h`、`recurrent.h` 和 `cache.h` 分开管理 18 份 FP16 矩阵共 9 MiB、三帧 INT16 卷积历史、6 层 FP16 K/V。swap 仍需交换并重绑 IOBuffer。
5. 纯文本的 CPU 递归用时从 70.316 ms 降到 0，Prefill 同步 uSDK 时间从 84.052 增至 100.326 ms，整个阶段节约约 55 ms。CPU 仍处理 embedding、首归一化、mask、MRoPE、缓存维护、词表读取和采样，整体为 CPU 与 MDLA 混合执行。

## 3 Vision 的输入、预处理和推理

`run.py` 从 JPG 解码 RGB 并双三次缩放，保存原图和 RGB 的 SHA256。dog.jpg 为 1546×1213，共 1,875,298 像素。portrait.jpg 为 512×600，共 307,200 像素。两图均固定缩放到 256×256，65,536 像素、196,608 字节。`vision.h` 归一化、复制时间帧并按 2×2 排列 patch，得到 256×1536。视觉图编码并合并为 64×1024，注入 64 个图像位置。128t 图文基准其余 64 个位置含文本及模板。

- 固定 RGB 速度组中，1+1 的板端 RGB 读取 0.243 ms，patch 0.153 ms，前处理合计中位数 0.401 ms，视觉编码器 uSDK 44.371 ms，其他 0.701 ms，视觉总计 45.506 ms。各列中位数不能直接相加。语言 Prefill 另计。
- 独立 JPEG 请求由主机解码 18.564 ms、缩放 8.005 ms、打包写盘 1.956 ms，共 28.525 ms。板端编码器 46.998 ms，视觉总计 47.966 ms，返回 dog。该单次数据独立列出。
- 同一问题依次输入狗、人像、狗，三次回答依次为 dog、person、dog。两版 dog 图像 embedding 的 SHA256 一致。图文基准 33 个 ID 全相同。视觉关闭时加载数、图像 token、视觉时间均为零。

## 4 正确性与使用边界

- `vision/src/bench_delta.py --compare` 记录自由生成原始词表，同时逐项重复测量 14 种文本长度和 6 种图文长度。每条输入跑 Prefill 和 1 步 Decode，两版 40/40 组配对输出相同，含跨图像块、896/897 和 1023。图文 1016+8 的 Prefill 从 152 次、1248.78 ms 变为 8 次、846.00 ms。两次复位均到物理 1024、逻辑 968。纯文本独立包 1016+8 为 1195.18 / 54.17 token/s。
- `teacher_delta.py` 用独立 main_teacher 固定历史。`check_prefill.py` 从 FP32 参考和两版各 185 份原始 INT16 词表重算，有效词表为 248070。14 题中两版 top-1 相同 183/185，各自对 FP32 命中 165/185，长题 121/129、短题 33/39、图文 11/17。长题零基第 30、44 步各有一版匹配参考。
- 纯文本自由生成前 28 个 ID 相同。第 29 个 ID，19+1 的 279 领先 1141 约 0.05274，1+1 的 1141 领先 279 约 0.01953。两者排序发生变化。保留 19+1 回退，性能配置显式开启。不能将这些样例外推到其他 Dense 型号、长时间热稳态、多图或普遍生成质量。
- 下一步优先扩大同历史长文和图文样本，定位接近分数的首处分叉，逐层比较状态与投影误差。性能侧拆分测量跨块 9 MiB 状态拷贝、首步转存和 IOBuffer 重绑，再决定是否改变缓存绑定。

## 5 复现和查证

在 Ubuntu-22.04-D 执行，保留本机归档。下例的 base-run 是这台板上仍存在的对应部署，每次测试另建目录。换板时确认空间足够再去掉该参数。只有同哈希文件可以复用。切换回 19+1 时使用 19 图基线的部署目录。

~~~bash
source /mnt/d/qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
export Q35_BENCH_OUT="$R/outputs/PrefillRecheck192"
export Q35_DELTA_OUT="$Q35_BENCH_OUT/artifacts/recurrent"
export Q35_BLOCK_OUT="$Q35_BENCH_OUT/artifacts/prefill"
args=(--calls 1 --kernel tile --io swap --copy-threads 1)
one=(--base-run 20261225_133315_419475 --prefill 1)
old=(--base-run 20261225_133035_553589 --prefill 19)
bench=(python3 "$S/bench_delta.py" "${args[@]}" --settings 30000,25000,0)
"${bench[@]}" "${old[@]}" --vision on --also-text --rounds 5 --smoke --boundary
"${bench[@]}" "${one[@]}" --vision on --also-text --rounds 5
"${bench[@]}" "${one[@]}" --vision on --rounds 0 --smoke --boundary
python3 "$S/bench_delta.py" "${args[@]}" "${one[@]}" --settings 0,0,0 --vision on --also-text --rounds 5 --smoke
"${bench[@]}" "${one[@]}" --vision off --rounds 5 --boundary
"${bench[@]}" "${one[@]}" --vision off --rounds 56
"${bench[@]}" "${one[@]}" --vision on --image "$E/images/dog.jpg" --steps 4 \
  --prompt 'Is the photo of a dog or a person? Answer with a single word: dog or person.'
for profile in 19 1; do
  cfg=("${one[@]}")
  if [[ $profile == 19 ]]; then cfg=("${old[@]}"); fi
  "${bench[@]}" "${cfg[@]}" --vision on --compare --rounds 0
  python3 "$S/teacher_delta.py" "${args[@]}" "${cfg[@]}"
done
~~~

只复核现有数据时，执行上面前四行环境设置，再执行下面一行，无需 ADB。检查器根据 index.json 的 11 个运行编号重算。复测后将新编号填入独立的索引副本，改用该副本和单独的输出根目录以保留本轮结果。

~~~bash
python3 "$S/check_prefill.py" "$Q35_BENCH_OUT" "$Q35_BENCH_OUT/index.json"
~~~

若需重新编译 128t，沿用上面的 1t 增量，在全新工作区执行。需已有 SDK overlay 依赖、tuned19 和对应的共享参数。新编译的 DLA 需重新上板确认。

~~~bash
export Q35_WORK=$(mktemp -d /qwen3_5_np8/work/q35-prefill-XXXXXXXX)
source /mnt/d/qwen3_5_np8/branches/qwen3.5-dense/vision/src/env.sh
export Q35_BLOCK_OUT="$W/new-block"
Q35_RECURRENT=1 Q35_WORK="$W/rt_block" bash "$S/build.sh" text
mkdir -p release-overlay
cp -r rt_block/release-overlay/mtk_llm_sdk release-overlay/
"$PY" -u -m mtk_llm_sdk.q35_prefill --full
python3 "$S/package_prefill.py"
~~~

`report_prefill.py` 排除诊断、预热和变长混合中位数。`outputs/PrefillRecheck192` 下的 `logs/build` 保留编译计划和单测，`runs` 保留板端日志、清单和词表，`results` 保留 summary.json、summary.csv、trials.csv 和 verification.json。187 条非预热记录含 80 条两版变长请求，分组汇总共 15 组。原始首次单测在缺少 params 的目录启动，改到 profiles/d1 的 stage 后缓存、线程、70 种 MRoPE 切分、无效图像与 FP16 端口单测通过。分支内 `vision/evidence/prefill_recheck` 仅留小型证据。旧 `PrefillVision192` 的高次幂图继续禁用。
