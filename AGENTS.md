# 端侧模型开发约定

- 默认用中文沟通，先看现有配置、实际模型接口、量化参数和运行记录，尽量缩小改动。
- 共用版本为 MTK LLM SDK 3.4.2、CLI 1.9.2 uSDK、NP8 ncc-tflite。使用独立 overlay 和板端目录，保留原始发行包、环境与原部署。
- 每个模型或已约定的 Dense 系列有独立 Git 分支。主分支保存基线指纹、重建脚本和工具版本。LFM2.5 使用 lfm2.5，Qwen3.5 Dense 使用 qwen3.5-dense。按 SDK 模型注册、PTQ、CLI 运行时和验证结果分开提交。不要把其他模型的运行库混入当前分支。
- 优先检查四个 SDK 核心文件，即 models/llm/configuration_*.py、models/llm/modeling_*.py、utils/const.py 和 utils/utils.py。已有模型只提交实际差异。额外 PTQ、shape、encoder 或 CLI 变更明确单列。
- 代码入库，权重、安装包、编译产物和原始日志另存，记录 SHA-256 和复现命令。未获授权不向远端推送。
- 明确区分 SDK 解释器、NCC 编译和设备实测，分别统计预处理、视觉、Prefill 与 Decode，标出 CPU 段和未通过项。
- 以 D:\qwen3_5_np8 为管理根目录。新增模型在独立分支开发并实测对应 CLI 1.9.2 runtime，记录 configuration 和 modeling 之外的每项修改。经用户确认后再合并。合并后保留原分支用于后续优化。
- 端侧优先实测 W4A16。敏感层采用混合精度时保留消融结果，说明精度、体积与耗时的变化。每次变更记录对应文件、原因、做法、验证和风险，优先采用教程形式。
- 先在管理根运行 `python3 environment/study.py query 关键词 --model 分支名`（WSL），按实验编号、别名和验证阶段核对历史。新增优化同步更新模型分支 experiments/records 和 Markdown 教材，操作见管理根 environment/WORKFLOW.md。交付仅导出到新的 delivery 子目录，保留开发资料。
- 公开仓库只提交自有实现、登记资料和 changes 下的接口增量。不得强制添加本地重建的厂商文件。
