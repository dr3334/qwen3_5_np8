# LFM2.5-230M · SDK 3.4.2 与 CLI 1.9.2 uSDK

> **公开分支**　请从 [装配指南](SETUP.md) 开始。模型新增文件直接提供，原版接口的改动在 [changes](changes/) 中。下方原开发提交号、标签及本机归档路径用于追溯实验，完整安装包和板测文件需自行准备。设备编号已替换，运行前请显式指定实际序列号。

[学习目录](experiments/README.md) · [决策记录](experiments/decisions.md) · [本轮改动](experiments/CHANGES.md)

本分支为 `lfm2.5`。统一项目根目录在 Windows 的 `D:\qwen3_5_np8` 与 Ubuntu-22.04-D 的 `/qwen3_5_np8`，Git 在 Windows 上操作。保留原始安装目录和旧部署。

## Titan 1 纯文本快速版

本分支的独立贪心包为 `outputs/LFM816-Fast/device`。实测 128t 加 128 步，10 轮整体 Prefill 4556.09 token/s，Decode 160.61 token/s。使用同一包的扩展 main、运行库、图和共享权重。复现见 `FAST.md` 和 LFM-007 至 LFM-012。下方保留原版 main 的历史对照。

## 默认转换器 8.16.0

从管理根执行 `bash environment/prepare.sh lfm2.5`。转换、定形、编译使用 `bash branches/lfm2.5/sdk342/scripts/ptq.sh`。真机回归使用 `python3 environment/doctor.py live lfm2.5`，默认已验证包在 `outputs/Converter816/lfm2.5/device`。逐文件说明与分叉见 `experiments/lessons/LFM-006.md`。128t 加 32 步，预热一次，五次中位数为 2800.80 / 97.78 token/s。8.13 的原始记录保留在下方。

## 模型支持的四个文件

与官方 3.4.2 wheel 对照的核心提交为 `022f297`，标签为 `lfm25-sdk342-core`。本机旧 venv 已含早期适配，之前的 `bb2723d` 是相对这个环境的增量。重现请从 `sdk342-cli192-vendor` 开始。

| sdk342/mtk_llm_sdk 下的文件 | 作用 |
|---|---|
| models/llm/configuration_lfm25.py | 配置 14 层混合模型、卷积长度、词表与权重映射 |
| models/llm/modeling_lfm25.py | 实现 ShortConv、GQA、Chunk 和 Tail，卷积历史分成两组 8×64 |
| utils/const.py | 将 lfm2.5 纳入 SUPPORTED_LLMS |
| utils/utils.py | 解析 Lfm25Config、Lfm25ModelChunk、Lfm25Tail |

额外三个 SDK 文件为 `ptq.py`、`shape_fixer.py`、`utils/quantized_model_utils.py`，分别处理短缓存补齐、固定 128t/1t 的输入类型与形状、卷积缓存量化参数对齐。原始权重的 model_type 是 lfm2。使用 `sdk342/scripts/lfm25_eval.json` 提供 SDK 要求的 lfm2.5 配置，准备脚本检查层序、卷积长度、维度和词表，并在独立工作副本更新权重路径。

## CLI 1.9.2

历史 CLI 提交 `225c272`。修改 `cli192/jni/prebuilt/src/executor/neuron_usdk_executor.cpp`，把申请器切换到 CLI 自带的 DmaBufferAllocator。编译启用 USE_USDK_BACKEND 和 DISABLE_LLM_LEFT_PADDING。入口 main、mtk_llm.cpp 保留发行版。模型由 `cli192/config.yaml` 配置，选择 libneuron_adapter.8.so、128t、1t、1024c、INT16 cache 和 split mask。此分支不含 Qwen 运行时。

## 运行库与发布包复核

在 WSL 执行下面两条命令。优先用这里的脚本。归档的旧版 scripts 与 tools 中含原机历史路径及旧比较参数，保留供追溯。

~~~bash
bash /mnt/d/qwen3_5_np8/environment/prepare.sh lfm2.5
bash /qwen3_5_np8/branches/lfm2.5/cli192/tools/package_np8.sh
~~~

`/qwen3_5_np8/work/deps/lfm2.5` 单独保存 release-overlay、CLI 对象和编译日志。输出在 `D:\qwen3_5_np8\outputs\Converter816\lfm2.5\repack-*`。归档中 NP8 的两个 W4A16 DLA、分词器和 embedding 均按哈希复用，重新构建 libmtk_llm.so，原部署不变。当前重建的 libmtk_llm.so 与实测包哈希一致。

早期 8.13 的八层真实权重 ShortConv 测试均通过，每层对比 128t 加十步 1t 与直接卷积，最大相对 L2 误差 1.991e-7。20 个设备文件通过校验。历史任务中的算术题与中文首都题有错答，未在本次解决。8.16 已另行重跑完整 PTQ。

## 8.16 运行库复测与早期结果

当前 cli192/tools/board_np8.py 已改为读取 8.16 包。下列命令会在 WSL 发起一次新的五题测试。脚本核对本分支重建的 libmtk_llm.so 和原版 main，再上传至独立临时目录。默认设备序列号 YOUR_ADB_SERIAL。

~~~bash
python3 /qwen3_5_np8/branches/lfm2.5/cli192/tools/board_np8.py
~~~

早期 8.13 的 Titan 1 实测目录为 outputs/LFM25/runs/20261225_092715_746180。五条输入在同一原版 CLI 1.9.2 进程运行，使用 --one-prompt-per-line --read-tokens -m 31。结果见 cases.log 和 result.json，精简记录在 cli192/evidence/titan1.json。五组生成 ID 均与 artifacts/lfm2.5/results.json 的 NP8 记录逐项相同。英文巴黎、东京能答对，但 2 + 2 仍答 2，中文法国首都题仍答美国。这里只验证重新链接后的运行行为，不能据此判断通用质量或 128t 速度。
