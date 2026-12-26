# 如何把一次优化写成一课

在 Windows 的 `D:\qwen3_5_np8` 管理 Git。下方 Python 命令在 Ubuntu-22.04-D 的 `/mnt/d/qwen3_5_np8` 运行。阅读教材直接打开模型分支的 `experiments/README.md`，无需安装 SDK。

## 当前版本

默认使用 Converter 8.16.0。环境、合图、发布包和真机对照见同目录的 CONVERTER816.md。用 `python3 environment/study.py query 8.16 --model lfm2.5` 或 `python3 environment/study.py query CVT-816` 查阅迁移课。L2 根据选定版本核验设备包和旧基线。L3 的历史复算不会生成新板测数据。显式实测入口选用 8.16 设备包，Qwen 性能窗口保持 30000/25000 ms。原版 main 的运行参数见迁移课。

## 先找旧实验

要复查 LFM 的 2048c 结果、恢复中断任务或预估校准时间，先读同目录的《PTQ2048.md》。`study.py` 查每次优化的教材，`runs.py` 查真实任务的编号、阶段和来源。

~~~bash
python3 environment/study.py query v21
python3 environment/study.py query paired --json
python3 environment/study.py query --decision reject
python3 environment/study.py status --model lfm2.5
python3 environment/doctor.py check qwen3.5-dense
python3 environment/inspect_np8.py graph prefill
python3 environment/doctor.py deployments qwen3.5-dense --json
~~~

`study.py` 默认查 Qwen，用 `--model lfm2.5` 查另一分支。编号精确查找，别名允许部分匹配。先看证据范围，再看速度。`v21` 和 `v40` 只有同批首层对照，`paired_raw` 仍在设计阶段。`deployments` 根据本地记录预览依赖，不查询或清理设备文件。

## 写一条记录

1. 在模型分支定位原实现，从独立 overlay 开始。记录 SDK、CLI、模型、输入、每次改动和对照组。保留原始日志，在模型分支放精简证据。权重、编译产物、安装包和完整日志留在 Git 外。
2. 运行 `python3 environment/study.py draft GDN-101`。示例草稿写到 `scratch/drafts/GDN-101.json`，编号或文件已存在时换一个新编号。
3. 参考 `branches/qwen3.5-dense/experiments/records/40-gdn.json` 的 `GDN-021` 填写草稿。`why` 写问题，`change` 写做法，`files` 逐个解释分支相对路径，`verify` 写复核步骤，`reason` 写决定依据，`risk` 写局限，`question` 和 `answer` 作为自测，`next` 写复测条件。旧名写到 `aliases`。
4. 没有实测时保留 `stage=proposed`、`decision=candidate`、空的 `data`。有证据后为每组结果填写 `file`、`label` 和 `fields`。嵌套对象用 `path` 定位，表格用 `where` 匹配唯一一行。示例以 `run=20261225_104653_629372`、`name=v21` 取第二批中位数。不要把首层毫秒换成整机 token/s。
5. 将填完的 JSON 数组放进目标分支的 `experiments/records/`，可独立命名为 `70-gdn-101.json`。同一方案重复运行在原记录追加证据。有新推荐或待验证项才改 `course.json`。
6. 生成、核对后在对应模型分支把代码、记录、证据、生成的 Markdown 与索引一同提交。生成页的修改应回到原始记录中完成。

~~~bash
python3 environment/study.py render --model qwen3.5-dense
python3 environment/study.py check --model qwen3.5-dense
~~~

## 提交时三个地方怎样自动更新

1. **只写原始记录**。按数字前缀顺序在 `experiments/records` 追加课程，例如 `99-acceptance128.json` 之后用 `100-主题.json`，老文件中补充的对照也能从全部课程检索。最近完成栏按记录文件及文件内的条目顺序倒排，最多显示五条有证据的记录，包含对照和拒绝的方案。仅计划的条目自动列入待验证。当前实测方案由 `course.json` 的 `current` 单独决定。
2. **提交模型分支**。`hooks/pre-commit` 让 `check-model.ps1` 从 Git 暂存区导出独立快照。`lint.py` 在该快照调用 `study.py` 渲染并复核。仅在校验成功后同步需要变化的目录、决策表、索引和课程页。自动暂存只涉及本批生成文件，原始记录仍由你选入暂存区。遇到有差异的手改或已暂存的旧生成页时，保留原内容并提示核对。单独运行 L0 默认为只读。
3. **交接下一次开发**。`hooks/post-commit` 调用 `sync-guides.ps1`，由 `sync_guides.py` 从提交对象取课程和索引，在 `outputs/session/<分支>/<完整提交号>.md` 新建快照，更新同目录 `latest.md`。它不读取尚未提交的模型记录。两个分支相互独立。提交前后都不需要训练、编译或上板。
4. **维护单文件 Skill**。主分支提交后，从 Git 的 `skill/mtk-llm-sdk342/SKILL.md` 同步到用户目录 `.codex/skills/mtk-llm-sdk342/SKILL.md`，仅安装缺失文件或更新与历史受管版本完全一致的副本。本地另有修改时保留并提示。模型进度由交接和教材提供，Skill 只维护查阅及操作方法。
5. **检查或补同步**。PowerShell 的第一条命令只读，第二条补齐指定模型的交接。选择 `main` 只处理本机 Skill，省略模型处理三个工作树。提交后同步失败时 Git 提交已经存在，保留后修复即可。导出 reports 和本机交接沿用同一份已提交索引。

~~~powershell
.\environment\sync-guides.ps1 -Check
.\environment\sync-guides.ps1 -Model lfm2.5
~~~

如需预演教材同步，先明确暂存原始记录，再运行 `.\environment\check-model.ps1 -Model lfm2.5 -Level L0 -Staged -SyncLessons`。用 `git -C branches/lfm2.5 diff --cached --stat` 检查本次提交范围。没有安装仓库钩子时，保留手工 `render` 和 `check` 入口，也可以先查看 `environment/install-hook.ps1`。

## 选对验证范围

在管理根目录使用 PowerShell 7。

~~~powershell
.\environment\check-model.ps1 -Model all -Level all
.\environment\export-delivery.ps1 -Type lessons
.\environment\export-delivery.ps1 -Type skill-only
~~~

| 级别 | 实际检查范围 |
|---|---|
| L0 | 工作树或 Git 暂存快照，语法、文件范围、证据引用及生成内容一致性 |
| L1 | 从 3.4.2 发行 wheel 创建隔离副本，检查模型数学、缓存及适用的 CLI 单测 |
| L2 | Qwen 已有 128t/1t 图的端口、量化尺度、NCC 目标、文件指纹和归档证据。LFM 核对所选设备包、CLI、图和主机证据 |
| L3 | 复算 8.13 与 8.16 同条件原始日志、速度、生成 ID 和差异，再检查历史记录。Qwen 检查边界、固定历史及性能。LFM 按版本复算整模、边界或持续记录。新板测需单独指定模型、`-Level L3 -Device` 和实际串号 |

`all` 全程离线。换图后先更新对照来源再验收，旧图的通过记录不能代替新图。缓存边界要求既定夹具生成 ID 一致。自由生成保留真实分叉。分别记录加载、图像预处理、编码、图像位置数、文本长度、首 ID、形状切换、Prefill 和 Decode。复测时固定预热、次数、同一输入和 PowerHAL 窗口。

## 选择 LFM 设备包

| 参数 | 用途 |
|---|---|
| `base` | 原版 CLI 1.9.2 和完整分数 |
| `shared` | 静态权重共享，完整分数 |
| `fast` | 1024c 图内选词，默认真机版本 |
| `stream` | 1024c 首字先输出，常驻执行对象分开绑定 |
| `short` | 512c 短上下文提速，限制输入和已消费 token 总数 |
| `ptq2048` | 离线复算下面五组 2048c 结果，包含高精度参考 |
| `wiki5-2048` | 原 5 条校准基线 |
| `mix32-2048`、`mix256-2048` | 普通混合语料 32 条、256 条 |
| `hessian2048` | 混合语料 32 条，增加权重舍入优化 |
| `long32-2048` | 加长校准输入 32 条 |
| `hessian128-2048` | 单独登记的 128 条 Hessian 包，离线和同批 32 条及 CPU FP32 比较。详见 PTQ2048.md |

~~~powershell
.\environment\check-model.ps1 -Model lfm2.5 -Level all
.\environment\check-model.ps1 -Model lfm2.5 -Level L3 -Device -Variant short -Serial YOUR_ADB_SERIAL
~~~

第一条离线检查全部登记版本。L3 分别输出旧五组的 `ptq2048.*` 和新对照的 `hessian128-2048.*`。第二条先复算指定版本，再实际部署该包。真机省略版本时使用 `fast`。运行前输出清单、入口与运行库指纹。图、配置与运行库成套使用。

## 归档与回收

新任务在 `outputs/experiments/<模型>/<编号>` 写入 `manifest.json`、命令、原始日志、摘要和回收结果。WSL 工作目录位于 `/qwen3_5_np8/work/jobs/<模型>/<编号>`。成功且未指定保留时自动回收。失败和主动停止均保留现场。先确认还需不需要复用校准批次，再按实际状态选择 `--failed --run <编号>` 或 `--cancelled --run <编号>`。归档不完整时禁止回收。

~~~bash
python3 environment/doctor.py cleanup lfm2.5 --dry-run
python3 environment/doctor.py cleanup lfm2.5 --completed --run 20261225_195359_599904
~~~

清理时使用预览输出的实际编号。已排查的失败任务可以指定 `--failed --run <编号>` 回收。无编号的 `--completed` 跳过显式保留任务。工具核对归属标记、证据哈希及占用锁，只处理已登记的 WSL 目录。让 SDK 定形及图变换在该任务目录执行，它们额外生成的日志会一起归档。板测脚本负责回收自己创建的临时部署。原始权重、历史目录与正式包继续保留。

## 本轮工具修改与交付

- `install-converter816.sh` 管理独立环境和入口，`check-converter.py` 在构建前验证实际依赖，`release816.py` 校验设备包，`replay816.py` 直接从板测原始日志复算两版指标。默认版本和实测边界见 `CONVERTER816.md`。

- `study.py` 管理课程、决策表和检索。`archive.py` 从旧实验核对精简证据。`inspect_np8.py` 读取已编译图和回归日志。`doctor.py` 检查版本、文件、空间及设备。
- `overlay.py` 提取原 `prepare.sh` 中的独立组装步骤，`verify.sh` 在 WSL 新目录执行回归。`invoke-wsl.ps1` 用参数数组传递路径，关闭子进程标准输入。
- `check-model.ps1` 调用 `lint.py` 和分级验证。`install-hook.ps1` 只配置本仓库。提交前 L0 检查暂存内容。模型提交后自动生成最近完成、当前实测与待验证三组交接到 `outputs/session/<分支>/<提交>.md`。要恢复安装前的默认设置，在确认本地路径仍为本项目 hooks 后执行 `git config --local --unset core.hooksPath`。
- `export-delivery.ps1` 每次新建 `delivery/<类别>/<版本>`。`lessons` 只含 Markdown，`skill-only` 从管理根的 `skill/mtk-llm-sdk342/SKILL.md` 导出通用单文件，两模型共用，不依赖分支工作树，`reports` 输出交接摘要与部署预览。模型增量直接保存在对应分支的 `changes/`。整理交付无需移动或删除开发目录。
