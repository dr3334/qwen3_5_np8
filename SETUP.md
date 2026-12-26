# 从干净的克隆开始

## 1. 只看课程与实验摘要

按 [主分支说明](https://github.com/dr3334/qwen3_5_np8/blob/main/README.md) 建立两个工作树。以下命令在 `main` 根目录执行。阅读和检索只需要 Python 3.10 标准库。

~~~bash
python3 environment/study.py check --model lfm2.5
python3 environment/study.py check --model qwen3.5-dense
python3 environment/study.py query LFM-027 --model lfm2.5
python3 environment/study.py query CVT-816 --model qwen3.5-dense
~~~

使用 PowerShell 7 和 WSL Ubuntu-22.04-D 时，可以再运行 `.\environment\check-model.ps1 -Level L0 -Model all`，检查受管文件、脚本语法、课程与实验登记。L0 不访问设备。单模型使用 `-Model lfm2.5` 或 `-Model qwen3.5-dense`。

可选的离线测试如下。在 WSL 的管理根执行，Qwen 边界测试还需 NumPy 和 tokenizers。这里的 `U` 和 `B` 只用于初始化路径，测试用例在内存中生成，无需下载图片或权重。

~~~bash
python3 environment/test_experiment.py
python3 branches/lfm2.5/cli192/tools/test_metrics.py
python3 branches/lfm2.5/cli192/tools/test_ptq.py
U="$PWD/scratch" B="$PWD/scratch/fixture" python3 branches/qwen3.5-dense/vision/src/test_boundary.py
~~~

## 2. 用自己的 SDK 和 CLI 装配

公开版本移除了原始 SDK 和 CLI 文件。两个模型分支保留各自新增的 Python 模型、运行时、配置和脚本。`changes/base.json` 记录原版文件的 SHA-256 指纹，`changes/model.json` 记录该模型期望的最终指纹。其余 JSON 只包含在原版第几行插入、跳过几行和新增的内容。

准备 Linux Python 3.10 版 MTK LLM SDK 3.4.2 的原始 wheel，将它放进 `tools/wheels/`。将 CLI 1.9.2 解压为 `tools/llm_cmdline_tool-1.9.2/`，该目录下应有 `version.txt` 和 `jni/`。保留原文件的换行格式。然后在主分支根目录执行以下命令。

~~~bash
python3 environment/restore.py
python3 environment/restore.py --check
~~~

脚本只写入被 Git 忽略的 8 个路径。主分支恢复 6 个 Python 和 2 个 C++ 基线文件，模型工作树各自重建对应的 8 个文件。已存在的文件有差异时脚本会停止并保留原内容。第二条命令只核对。只准备一个模型时，两条命令都加 `--model lfm2.5` 或 `--model qwen3.5-dense`。安装文件在外部目录时可传 `--wheel /path/to/sdk.whl --cli /path/to/llm_cmdline_tool`。

修改原有厂商接口时，提交增量和更新后的摘要。不要强制添加恢复出来的原文件。新增模型类可直接在对应模型分支中提交。部署前使用同一分支的 CLI 配置、库和计算图。

## 3. 准备训练后量化和板端运行

现有构建脚本按照以下布局编写。如需复用脚本，请在 D 盘根目录克隆，或先调整脚本中的管理根。**已有开发目录请保留，另选空目录做公开版校验**。Windows Git 管理工作树，WSL 通过 `/mnt/d/qwen3_5_np8` 读取。

| 位置 | 自备内容 |
| --- | --- |
| `models/LFM2.5-230M/` 或 `models/Qwen3.5-0.8B/` | 对应模型权重、配置、分词器和脚本所需的嵌入或分片索引 |
| `tools/platform-tools/` | 连接测试板时使用的 adb.exe |
| `/qwen3_5_np8/environment/sdk342-venv/` | Linux Python 3.10，安装 SDK 3.4.2、Converter 8.16.0、mtk-quantization 8.2.1 及配套依赖 |
| `/qwen3_5_np8/tools/np8/neuron_sdk/` | NP8 8.0.11 build20260211 与 NCC 8.2.31 |
| `/qwen3_5_np8/tools/android-ndk-r28b/` | Android NDK 28.1.13356709 |
| `/qwen3_5_np8/work/` | WSL 独立构建目录。部分脚本还从该根目录下的 `branches`、`models`、`artifacts` 和 `outputs` 读取 D 盘同名目录 |

运行前核对 [版本与环境差异](environment/CONVERTER816.md)。`environment/sdk342-freeze.txt` 是原测试环境的版本快照。`install-converter816.sh` 用于从已有环境迁移，不能在新机器上代替完整安装。以下是依赖齐全后可选的构建入口。

~~~bash
# 每次选择对应模型。prepare 会检查模型注册，创建隔离的 SDK 副本并编译 CLI 依赖。
bash environment/prepare.sh lfm2.5
bash environment/prepare.sh qwen3.5-dense

# LFM 需要预先准备校准批次和嵌入。
bash branches/lfm2.5/sdk342/scripts/ptq.sh

# Qwen 的两种模式分别准备校准张量。off 关闭视觉，on 开启视觉。
bash branches/qwen3.5-dense/sdk342/scripts/ptq.sh off
bash branches/qwen3.5-dense/sdk342/scripts/ptq.sh on
~~~

完整量化需要各模型的校准输入及辅助文件。Qwen 的 `build_merged.sh` 还会读取此前生成的 tuned19 或 cal4 数据。仓库未附这些文件，也未提供可直接拷到手机上的设备包。原工程中的 `outputs/` 路径、提交号和以 `sdk342-cli192-vendor` 为首的标签仅作实验出处说明。L2/L3 归档复算依赖原始实验文件。

## 4. 区分真实设备和旧实验

测试设备序列号已匿名化。新板测需用 `adb devices` 确认目标，再显式传 `--serial` 或 `-Serial`。归档校验仍要求实验条件一致。请为新设备建立独立记录，避免把旧成绩套在新设备上。原始日志、带序列号的配置和个人路径应留在本地。

查看 [实验工作流](environment/WORKFLOW.md) 和 [2048 上下文的 PTQ 验收](environment/PTQ2048.md) 了解各阶段所需的文件。不同入口、缓存容量、预热轮次和生成长度会影响时延。比较吞吐时请先对齐这些条件。
