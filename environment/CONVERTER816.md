# Converter 8.16.0 接入与真机对照

2026-12-25 在 Titan 1（MT8792 / mt6897，双核 MDLA 5.0）验证。默认版本为 Converter 8.16.0，固定 LLM SDK 3.4.2、NP8 8.0.11 build20260211、NCC 8.2.31、CLI 1.9.2 uSDK。开发分支各自保留。

## 一、准备独立环境

在 Ubuntu-22.04-D 操作，Git 提交用 Windows。安装脚本从已有 8.13 环境复制通用依赖，排除旧 MTK 包，离线安装三个校验过的 wheel。项目入口通过软链接切换。已安装过的环境直接复核版本。保留原 venv 和官方发行包。

~~~bash
cd /mnt/d/qwen3_5_np8
export SDK342_813_VENV=/path/to/original/venv
bash environment/install-converter816.sh prepare
bash environment/install-converter816.sh activate
/qwen3_5_np8/environment/sdk342-venv/bin/python environment/check-converter.py
bash environment/prepare.sh lfm2.5
bash environment/prepare.sh qwen3.5-dense
~~~

- `installers/neuropilot-sdk-premium-8.0.11-build20260211.tar.gz` 内的 `offline_tool/mtk_converter-8.16.0_packages.zip` 的 SHA-256 为 `2dec4734ef5f61bed7ddf87f1a3dd8ef232a4f88b23ff6ceb8e43c68356327dc`。脚本仅保存 CPython 3.10 Linux x86-64 wheel。哈希见 `environment/models-wheels.sha256`。
- `check-converter.py` 验证版本、实际导入路径和 NumPy。8.16 新增 NumPy < 2 约束，现有 1.26.4 满足。沿用 Torch 2.14.1+cpu，超出厂商声明的 1.3 至低于 2.6 范围。两版转换器均提示此风险。SDK 声明桌面 OpenCV，保留原来的 opencv-python-headless 4.11.0.86，pip check 仍报告该条，cv2.resize 已验证。
- 原环境可通过 `/qwen3_5_np8/environment/sdk342-venv-8.13.0/bin/python` 显式对照。确需恢复项目解释器入口时运行 `bash environment/install-converter816.sh rollback`。该命令只改软链接，8.16 发布预检仍会拒绝错误版本。复现旧工程需用旧提交、旧清单及独立目录。
- 使用全新终端或重新激活。旧终端中的 VIRTUAL_ENV 和 Python 进程不会自动切换。不要把早期实验目录的 PYTHONPATH 叠加到新环境。

## 二、分别重建两个模型

下面三条构建命令顺序执行。使用新工作目录，避免复用旧版本的中间文件。13 GiB WSL 下避免同时启动整模 PTQ 和 128t 合图 NCC。

~~~bash
cd /mnt/d/qwen3_5_np8
LFM_PTQ_WORK=$(mktemp -d /qwen3_5_np8/work/lfm816-XXXXXXXX) bash branches/lfm2.5/sdk342/scripts/ptq.sh
Q35_PTQ_WORK=$(mktemp -d /qwen3_5_np8/work/qptq816-XXXXXXXX) bash branches/qwen3.5-dense/sdk342/scripts/ptq.sh on
bash branches/qwen3.5-dense/sdk342/scripts/build_merged.sh on
~~~

- **LFM2.5-230M**　`shape_fixer.py` 仅新增针对 8.16.0、NP8、纯 LFM2.5 的版本例外。PTQ 保留项目的 `--skip_check --np_compat 8`，先由独立预检确认版本。SDK 会扫描配置同级目录，需提供原权重、FP16 词嵌入和分词器。脚本用软链接处理，不改原文件。10 批校准数据经 14 层和 Tail 生成 15 个量化图，固定 128t/1t、1024c。两张图均为 33 入 29 出，28 路缓存的类型、尺度和零点匹配。
- **Qwen3.5-0.8B Dense**　`q35.py` 按实际图处理共享 Reshape 和保留维度的 FullyConnected。重新量化从官方单分片权重和已有激活开始，覆盖 127 组、124 个语言和 51 个视觉 W4 权重。视觉开启时 199 张分段图全部通过 NCC，关闭时独立读取 320 个语言权重键和 0 个视觉权重键，148 张分段图全部通过 NCC。两次各有 72 对 128t/1t，配对图的权重、尺度和零点一致。两套校准集的 148 张共同语言图 W4 参数均一致，其中仅 14 张图的外部量化参数相同。保持两套校准结果隔离。12 张代表图额外验证 SDK 解释器。分段图测试和最终合图有独立证据。
- **Qwen 合图**　`build_merged.sh` 使用已验收的 tuned19 和 cal4 W4 参数重建递归、Prefill、视觉合图。实测语言图分别 55 入 53 出、53 入 53 出，每块和每步各一次计算提交。18 层 DeltaNet 递归状态为 FP16，6 层 GQA K/V 单独管理，卷积历史为 INT16。设备端仍有 CPU 预处理、状态管理和采样。视觉为单幅 256×256 RGB，256 个 patch 合并成 64 个图像位置。把两个 Qwen 命令的 on 改为 off 即可分别跳过视觉投影转换和视觉合图编译。
- **复编与发布**　每张整模 DLA 的 NCC 计划都只有一个 MDLA_5_0 执行步骤。重复编译相同 TFLite 时 DLA 哈希可能变化。发布以板上实测文件的哈希为准，未自动替换为复编结果。逐文件说明见模型分支 `experiments/lessons/CVT-816.md` 和 `experiments/lessons/LFM-006.md`。

## 三、校验与复测

~~~bash
cd /mnt/d/qwen3_5_np8
python3 environment/doctor.py check lfm2.5
python3 environment/doctor.py check qwen3.5-dense
python3 environment/release816.py lfm2.5
python3 environment/release816.py qwen3.5-dense
~~~

Windows 运行 `.\environment\check-model.ps1 -Model all -Level all`。L1 额外检查两种投影和错误输入保护，L2 复核 8.16 发布包及历史基线。L3 默认通过 `environment/replay816.py` 直接重算 8.13 与 8.16 的原始板测日志和已知分叉，再复核历史记录。实际板测需明确执行下列命令。每次上传使用独立目录，先核对剩余空间。LFM 入口为五题回归，Qwen 以下命令使用原版 main。持续运行实验可另设 `--settings 30000,25000,0` 使用 1.9.2 的 main_power 对照。

~~~bash
cd /mnt/d/qwen3_5_np8
python3 environment/doctor.py live lfm2.5
export Q35_BENCH_OUT=$PWD/outputs/Converter816/qwen3.5-dense
export Q35_DEVICE_816=$Q35_BENCH_OUT/device
python3 branches/qwen3.5-dense/vision/src/bench_delta.py --prefill 1 --calls 1 --kernel tile --io swap --vision on --smoke --also-text --settings 0,0,0 --rounds 5
~~~

未设置历史增量目录时，`bench_delta.py` 默认采用 8.16 单图 1+1、swap 和原版 main，正式测量轮数以上述命令为准。历史 19+1 请显式指定 `--prefill 19 --calls 1`。独立纯文本将 `--vision on --smoke --also-text` 替换为 `--vision off`。设备清单会跳过视觉 DLA 和 vision.graphs。已有 19 图或旧性能对照脚本依然按原归档工作，正式 8.16 测试采用上述入口。新包目录为 `outputs/Converter816/<分支>/device`。目录丢失时可按原板测清单从工作区重组，禁止覆盖其他版本。

~~~bash
cd /mnt/d/qwen3_5_np8
for model in lfm2.5 qwen3.5-dense; do
  python3 environment/release816.py "$model" --assemble /qwen3_5_np8/work/cvt-ab-1225-1552 outputs/ConverterAB-1225-1552/board/20261225_162134_669654
done
~~~

## 四、真机结果

本次 A/B 使用原版 CLI 1.9.2 main、同一模型的同一扩展运行库和 1024c。各版本对照使用相同输入。纯文本问题和带图问题不同，二者的速度差不能单独归因于视觉。每项独立启动，一轮预热、五轮正式，取中位数。Prefill 为 128 个位置，首个生成 ID 来自 Prefill，随后执行 32 步 Decode。吞吐为 token/s。Decode 总毫秒由 CLI 打印速率反推。首 ID 从请求开始计，不含进程加载。各列单独取中位数。

| 模型 | Converter | Prefill | Decode | Prefill ms | Decode 估算 ms | 切至 1t ms | 首 ID ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen 纯文本 | 8.13 | 1226.17 | 54.61 | 104.39 | 585.92 | 0.07 | 104.99 |
| Qwen 纯文本 | 8.16 | 1225.82 | 53.71 | 104.42 | 595.79 | 0.06 | 104.84 |
| Qwen 图文 | 8.13 | 1225.19 | 54.40 | 104.47 | 588.20 | 0.07 | 152.67 |
| Qwen 图文 | 8.16 | 1225.30 | 54.57 | 104.46 | 586.39 | 0.06 | 151.95 |
| LFM 纯文本 | 8.13 同条件重建 | 2764.42 | 95.98 | 46.30 | 333.41 | 98.91 | 未单独打点 |
| LFM 纯文本 | 8.16 | 2800.80 | 97.78 | 45.70 | 327.25 | 97.60 | 未单独打点 |

- 8.16 的 Qwen 文本、图文及 LFM 模型初始化分别为 721.35、790.32、176.24 ms，各为一次进程观测。图文含 64 文本和 64 图像位置。板端 RGB 读取及 patch 处理 0.35 ms，视觉 uSDK 推理 44.87 ms，视觉全段 46.01 ms，独立于表内语言 Prefill。图像缩放和文件转换在主机预先完成。
- Qwen 在纯文本和图文各自的测试中，两版生成序列均逐 ID 一致。另做两组 8 步诊断，18 份 INT16 全词表 logits 和一份图像特征逐字节一致。图片依次为狗、肖像、狗，输出 dog、person、dog。纯文本两次 16 步反序对照的 8.16 Decode 为 55.37 和 55.14，8.13 为 55.21 和 54.93。32 步短测纯文本 Decode 有约 1.66% 下降，无法从这些短测判定持续吞吐趋势。
- LFM 以相同输入和校准集重新转换两版，8.13 最后两层分段补跑。15 份量化元数据、83 组权重编码及量化参数、两张图外部端口一致。Decode 图的 Reshape 从 163 减至 80，出现 14 个 SiLU，Quantize 和 Dequantize 各增加 14 个。五题 4/5 完整 ID 一致，算术题第 8 个 ID 为 9151 / 2056。换用历史 8.13 包只有 3/5 一致。测速长文在第 11 个 ID 分叉。两版仍有算术和中文首都错答。
- 固定相同前七个 ID，使用 8.16 主机解释器逐步回放两个版本的 LFM 1t 图，第八个均为 2056。设备的 128t 加 1t 分叉仍需分层定位，无法归因于单个算子。其它 Qwen Dense 型号、长时间性能与通用任务准确率未验证。

## 五、LFM 的 Prefill 和 Decode 交叉回放

用 8.16 主机解释器分别读取两版 128t 和 1t 图。输入算术题 22 个有效位置并在右侧补位，另用 128 个位置的长文。只向缓存追加有效行。每步强制输入两版真机共同的生成前缀，分别比较算术题第 8 个位置与长文第 11 个位置。表内每格为首选 ID 和前两名 INT16 分差，测量范围限于主机。

| Prefill 来源 | Decode 来源 | 算术题第 8 个 ID / 分差 | 长文第 11 个 ID / 分差 |
|---|---|---:|---:|
| 8.13 | 8.13 | 2056 / 1115 | 523 / 10 |
| 8.13 | 8.16 | 2056 / 1020 | 523 / 2 |
| 8.16 | 8.13 | 2056 / 1068 | 521 / 58 |
| 8.16 | 8.16 | 2056 / 876 | 521 / 30 |

两组输入均有 26/28 路 Prefill 缓存内容不同，最早出现差异的是从零开始的第 2、3 号缓存端口，对应第二层。固定 Decode 后更换 Prefill 缓存，长文第 11 个 ID 随缓存来源改变。算术题四组均未复现真机 8.13 的 9151。主机部分更早的候选与真机不同，强制前缀对照不能替代自由生成。下一步应固定第一层输入，依次比对 ShortConv 门控、SiLU、MLP 与板端缓存。详细数据见 `host/session-logs/lfm-cross.json`。

## 六、证据和发布边界

- `outputs/ConverterAB-1225-1552` 保存 `summary.json`、逐轮 `bench32.csv`、`board` 真机日志、`host` 解释器回放、`build` 编译记录及 `scripts` 诊断脚本。目录中的测试脚本保留原实验路径，正式入口见上文。复核时在该目录执行 `sha256sum -c SHA256SUMS.txt`。
- `outputs/Converter816/<分支>/device` 使用实测时的 CLI、运行库和 DLA。正式脚本重新生成的 3 张 Qwen TFLite、LFM 的 15 张量化图、2 张固定图和词嵌入与板测来源逐字节一致。发布不依赖复编的 DLA 哈希稳定。
- 封装后的默认 CLI 入口以真实设备包、真实输入及已保存的板测日志离线复核。计时来自此前的原版 main 上板测试。板端五个本轮对照目录已按清单删除，原部署保留。设备最后一次在线时可用空间约 5.31 GiB。
