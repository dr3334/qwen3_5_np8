# LFM2.5-230M 在 Titan 1 上的 W4A16 贪心推理

2026-12-25 实测，LLM SDK 3.4.2、Converter 8.16.0、NP8 8.0.11 build20260211、NCC 8.2.31、CLI 1.9.2 扩展入口及 uSDK。Titan 1 为 MT8792 / mt6897，双核 MDLA 5.0。该路径用于纯文本、单请求、右补齐、128t Prefill、1t Decode、1024c。

## 先确认使用的目录

| 用途 | Windows 管理根 D:\qwen3_5_np8 下的相对路径 |
|---|---|
| 本次完整设备目录 | `outputs\LFM816-Fast\device` |
| 摘要和原始记录 | `outputs\LFM816-Fast\summary.json`、`summary.csv`、`runs`、`host`、`logs` |
| 同批参考包 | `outputs\Converter816\lfm2.5\shared\device` |
| 原始 8.16 包 | `outputs\Converter816\lfm2.5\device` |
| 源码及教材 | `branches\lfm2.5` 和 `experiments\lessons\LFM-007.md` 至 `LFM-012.md` |

快速版保留 CLI 1.9.2 的命令行、分词、uSDK 和 NP8 执行器。`main`、`libmtk_llm.so`、`config.yaml`、`prefill.dla`、`decode.dla`、`shared.bin` 必须使用同一个目录的版本。原版 main 需要完整分数，无法读取快速版的 27 个索引。回退时整体切回参考目录。需要 top-p、top-k 或对全词表施加惩罚时保留完整分数路径。

## 实测结果

四组共用一套 8.16.0 量化图来源、固定 128 个输入 ID、相同的 128 步 Decode 和 `taskset f0`。每组单独预热一次，正式十轮，顺序按正序和逆序交替。按各阶段总有效 token 除以总时间。首 ID 由 Prefill 给出，各次日志有 129 个生成 ID。

| 方案 | Prefill token/s | Prefill ms | Decode token/s | 每步 ms | 切入 1t ms |
|---|---:|---:|---:|---:|---:|
| 共享包，原版 main | 4027.01 | 31.79 | 142.18 | 7.034 | 9.22 |
| 共享包，Release 库和续期入口 | 4034.52 | 31.73 | 148.77 | 6.722 | 7.23 |
| 紧凑缓存、有效行，CPU 选词 | 4591.06 | 27.88 | 149.22 | 6.702 | 7.05 |
| 同图分组 ArgMax，正式包 | 4556.09 | 28.09 | 160.61 | 6.226 | 7.13 |

相对同批共享基线，Prefill 提升 13.14%，Decode 提升 12.97%。完整分数对照的 Prefill 略快，图内选词主要改善 Decode。后者正式十轮在 158.30 至 163.80 token/s 之间。

- 冷进程模型初始化均值 101.98 ms。进入请求后，首 ID 用时 28.62 ms，首次打印用时 35.86 ms。首次打印包含切图和首次反分词。第一步 Decode 用时 6.06 ms。各段有包含关系，不要重复相加。
- 48 个相同请求在同一进程依次执行，共 6144 步，Decode 159.53 token/s。每 12 次为 159.00、157.65、160.46、161.07。总墙钟约 40.81 秒，含加载和其他阶段。PowerHAL 保持 30000 ms 申请、25000 ms 检查续期，本次观察到两次申请及两次释放调用。最后一次释放回调为 ok=0，厂商语义未确认。未验证更长时间热稳定性。
- 五道 ID 短题、36 个可对照长度的 1002 个生成 ID、五条直接分词文本和一条带模板对话与参考组一致。独立包 128 输入加 895 步单次对照为 141.89 与 161.28 token/s，含首 ID 的 896 个生成 ID 全部相同。输出一致只说明没有观察到回归，已有的重复、算术和中文答错仍可能出现。
- 原版在 993+31 时对已消费数 1024 报错。快速版允许已消费数等于 1024，位置索引仍限制在 0 至 1023。另验 993+31、1023+1、1024+0，1025 个输入返回码 2。末端三组是快速版独立测试。

## 每一步改了什么

1. `shared_np8.py` 运行 `extract-shared -e intersection`。`config.shared.yaml` 设置共享路径。原图共 33 个常规输入，提取后多出编号 33 的常量入口。`build_window.py` 复用厂商 API 续期，仅调整进程自身的请求。原版入口与项目默认部署保持原状。
2. `build_fast.py` 在独立 NDK 工程打开 Release，`lfm_perf.h` 累计分段计时。对未缓存 DMA 直接做 NEON 选词反而变慢。`lfm_argmax.h` 仅用于诊断。`bench_fast.py` 实测后排除此路径。
3. `sdk342/scripts/lfm_fast_graph.py` 在 PTQ 完成后修改静态图。ShortConv 层号 0、1、3、5、7、9、11、13 只保留两帧 B×x。两半各 512 个通道。16 路历史为 [1,1,2,512]，增量为 [1,1,T,512]。其余六层的 K、V 仍为 [1,8,1024,64]。缓存输入合计从 28 MiB 降到 12 MiB 加 32 KiB。这是图端口逻辑大小，不能直接当成进程内存降幅。
4. 同脚本在 Prefill 的 cos 尾部多留 256 字节，原 cos 完整切出给 RoPE，新增位置用 128 个 INT16 表示最后有效行。`build_compact.py` 在 `127 - rightPadding` 处写 32767。图内 MatMul 选出一行，随后只做一次末层归一化和词表投影。83 组 W4 及 28 对缓存的量化参数已在导出前后核对，未重做 PTQ。
5. 单个 64402 路 ArgMax 被 NCC 拒绝，C 维上限为 8192。先裁掉 1134 个对齐项，连续分成 26×2477，图内做两级 ArgMax 和 ReduceMax。输出从 Prefill 16 MiB、Decode 128 KiB 缩到各 108 字节。`config.fast.yaml` 将结果标为 INT32，CPU 通过优胜组号和组内位置还原 ID。`lfm_pick_test.cpp` 用同一 uSDK 实测 512 个输入，其中 284 个平分，全部与标量参考一致。
6. `build_compact.py` 在工作副本内适配 `llm_executor.cpp`、`llm_ringbuffer_executor.cpp`、`llm_runtime.cpp` 与 `main.cpp`。只有 12 路注意力缓存进行偏移绑定。卷积输入固定，每次写入最后两帧，只有一帧时保留上一步的末帧。完整 128t/1t 两张图分别由 NCC 编译为一个 MDLA 步骤，耗时 5.85 / 5.77 秒。每块或每步只有一次 `NeuronExecution_compute`。
7. `report_fast.py` 从 10 轮正式日志、5 轮分段诊断及其他实测复算。CPU 选词从 440.59 降至 1.16 微秒，输入偏移绑定从 50.29 降至 32.72 微秒。原缓存追加 21.14 微秒，新版注意力追加 8.70 微秒，另有卷积历史写回 31.29 微秒。节省空间的同时增加了部分状态写回复制。诊断版 compute 平均约 6.00 ms，包含驱动及等待。分词、embedding、mask/RoPE 准备、状态管理、索引还原、调度和输出仍在 CPU。

## 如何复核和重建

在 Ubuntu-22.04-D 使用用户 dr，从 Windows 管理根对应的挂载目录运行。离线复算无需连接设备。实测脚本仅操作串号匹配的 Titan 1，创建独立子目录并自动清理。

~~~bash
cd /mnt/d/qwen3_5_np8
T=$PWD/branches/lfm2.5/cli192/tools
python3 -B "$T/report_fast.py"
python3 -B "$T/test_release.py" --serial YOUR_ADB_SERIAL
~~~

直接调用时先把整个 `device` 推送到设备的独立目录。在设备 shell 进入该目录后执行以下命令。只为本次进程选择 CPU 4 至 7。

~~~sh
sha256sum -c SHA256SUMS.txt
chmod u+x main
LD_LIBRARY_PATH="$PWD" taskset f0 ./main config.yaml -i story128.ids --read-tokens -m 128
~~~

为避免重复校准，重建从已核验的 Converter 8.16.0 固定图开始。脚本只接受 `experiments/evidence/converter816.json` 登记的源图指纹。保留原包、历史基线、SDK 发行 wheel 和原始 CLI 的 obj 依赖。使用新目录，已有交付目录会被拒绝覆盖。

~~~bash
cd /mnt/d/qwen3_5_np8
T=$PWD/branches/lfm2.5/cli192/tools
Z=/qwen3_5_np8/work/cvt-ab-1225-1552/lfm816/np8
stamp=$(date +%Y%m%d-%H%M%S)
export LFM_WORK=/qwen3_5_np8/work/lfm-rebuild-$stamp
out=$PWD/outputs/LFM816-rebuild-$stamp/device
python3 -B "$T/build_np8_fast.py" "$Z" "$LFM_WORK" "$out" --controls
python3 -B "$T/test_pick.py"
python3 -B "$T/bench_fast.py" base release raw group --rounds 10
python3 -B "$T/bench_fast.py" opt gprof --rounds 5
python3 -B "$T/bench_fast.py" base group --edges
python3 -B "$T/bench_fast.py" group --series
python3 -B "$T/test_release.py" --path "$out"
~~~

`--controls` 额外构建诊断库、保留分数的对照图及两种 ArgMax 子图。只构建正式包可省略，并直接运行最后一条验收命令。每次新实测使用独立时间戳。`report_fast.py` 默认复核本次归档，可用 `--root` 和 `--runs` 指向另一套材料。每次重新编译需要重新配对提取共享权重，编译后的二进制哈希可能变化。

## 已知边界和下一步

本次工作保留原 SDK 注册文件、原 CLI 和历史包。优化只验过 LFM2.5-230M。未验证多批次、外部缓存导入、回滚或其他词表。下一步优先对 uSDK compute 内的层耗时和带宽做测量，再评估卷积状态双缓冲。提交和写回必须分开测，避免将减少绑定次数直接等同于吞吐提升。

## 本轮的统一验收与两种新增设备包

在管理根执行。原始快速版仍是省略版本时的真机默认值。

~~~powershell
.\environment\check-model.ps1 -Model lfm2.5 -Level all
.\environment\check-model.ps1 -Model lfm2.5 -Level L3 -Device -Variant stream -Serial YOUR_ADB_SERIAL
.\environment\check-model.ps1 -Model lfm2.5 -Level L3 -Device -Variant short -Serial YOUR_ADB_SERIAL
~~~

| 版本 | 容量 | 设备包 | 适用场景 |
|---|---:|---|---|
| fast | 1024 | outputs/LFM816-Fast/device | 现有默认、贪心 |
| stream | 1024 | outputs/LFM816-Stream/device | 优先首段响应、重复请求，贪心 |
| short | 512 | outputs/LFM816-512/device | 输入及解码步数之和不超过 512，贪心 |

首个生成 ID 来自 Prefill。满窗可正常打印首个 ID，Decode 为零步。短包的 513 个输入返回错误码 2。需要整窗吞吐、较长上下文或 Top-P 等采样时选相应的 1024c 或完整分数包。

1024c 同批十二轮中，流式版首段输出 35.58 到 28.54 ms，切入 1t 7.06 到 3.76 ms。Decode 为 159.56 对 158.13 token/s。CPU ShortConv 写回在诊断批次为 33.16 对 20.06 μs。连续 96 请求时切入 1t 为 3.15 对 0.20 ms，Decode 为 158.45 对 157.18 token/s。

同运行策略的 512c 和 1024c 交替十轮，Prefill 为 5652.89 对 4583.35 token/s，Decode 为 187.05 对 159.21 token/s。96 个连续请求为 183.85 对 158.32 token/s。128t / 1t 每图均一个 MDLA 步骤，W4 和缓存量化保持一致。根据实际端口大小，Attention 与 ShortConv 总输入从 12,615,680 降到 6,324,224 字节。板测只代表本机和当前夹具。

### 从源图重建与复算

这些命令在 WSL 管理根运行。实验自动归档至 Windows 输出目录。已有包保持不变，构建控制组通过独立目录上传，诊断库不进入交付包。

~~~bash
T=$PWD/branches/lfm2.5/cli192/tools
Z=/qwen3_5_np8/work/cvt-ab-1225-1552/lfm816/np8
python3 -B "$T/fast_job.py" "$Z" --device
python3 -B "$T/stream_job.py" verify --replay
python3 -B "$T/context512.py" verify --replay
python3 -B "$T/context512.py" build "$Z"
~~~

构建完成后，将终端打印的编号分别填入 `CLI_BUILD` 和 `SHORT_BUILD`。原 1024c 和 512c 的正式包保留在各自 device 目录。

~~~bash
python3 -B "$T/stream_job.py" build --controls
# CLI_BUILD 填流式构建编号，SHORT_BUILD 填上一步 512c 构建编号
python3 -B "$T/bench_stream.py" "$CLI_BUILD" shadow c512 \
  --graphs "$SHORT_BUILD" --rounds 10
python3 -B "$T/bench_stream.py" "$CLI_BUILD" shadow c512 \
  --graphs "$SHORT_BUILD" --mode edges512
python3 -B "$T/bench_stream.py" "$CLI_BUILD" shadow c512 \
  --graphs "$SHORT_BUILD" --mode sustained --rounds 96
python3 -B "$T/bench_stream.py" --replay 20261225_201155_361150
python3 -B environment/doctor.py cleanup lfm2.5 --dry-run
~~~

实测命令需要保留新编译候选。历史 20261225_201155_361150 已回收候选，可用 --replay 复算。新建候选在完成对照后，用 doctor.py cleanup lfm2.5 --completed --run 加上该次构建编号回收。工程约定和失败现场处理见管理根 environment/WORKFLOW.md。
