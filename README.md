# Qwen3.5 Dense 与 LFM2.5 在 MediaTek NP8 上的适配

在 Titan 1（MT8792 / mt6897，双核 MDLA 5.0）上，用 **MTK LLM SDK 3.4.2** 定形和量化模型，用 **CLI 1.9.2 的 uSDK** 执行。默认采用 W4A16，即 4 位权重和 16 位激活。转换工具为 Converter 8.16.0，编译工具为 NP8 8.0.11 build20260211 中的 ncc-tflite 8.2.31。

## 从哪里看起

`main` 放共用脚本、环境说明和通用 Skill。**两个模型各有一个长期开发分支**，对应源码、运行时和实验记录都在分支中。

| 目标 | 源码与运行时 | 教材 |
| --- | --- | --- |
| Qwen3.5-0.8B Dense 纯文本和单图输入 | [qwen3.5-dense](https://github.com/dr3334/qwen3_5_np8/tree/qwen3.5-dense) | [79 课](https://github.com/dr3334/qwen3_5_np8/blob/qwen3.5-dense/experiments/README.md) |
| LFM2.5-230M 纯文本 | [lfm2.5](https://github.com/dr3334/qwen3_5_np8/tree/lfm2.5) | [28 课](https://github.com/dr3334/qwen3_5_np8/blob/lfm2.5/experiments/README.md) |

- **先看实现**。每个分支的 `sdk342/mtk_llm_sdk/models/llm/` 提供模型配置和建模代码。`changes/` 记录注册、量化和厂商 CLI 接入的逐行增量。`cli192/` 包含本项目的运行时扩展与工具。
- **先看原理**。Qwen 的 [视觉输入与计时](https://github.com/dr3334/qwen3_5_np8/blob/qwen3.5-dense/vision/PREFILL_VISION.md) 解释如何把图像转换成模型输入。LFM 的 [快速版](https://github.com/dr3334/qwen3_5_np8/blob/lfm2.5/FAST.md) 说明短卷积缓存、图内选词和持续调度。
- **新增模型**。阅读 [SDK 扩展 Skill](skill/mtk-llm-sdk342/SKILL.md) 和 [实验记录流程](environment/WORKFLOW.md)。教材逐项列出修改文件、原因、实测范围和风险。

## 本地使用

~~~powershell
git clone https://github.com/dr3334/qwen3_5_np8.git
Set-Location qwen3_5_np8
git worktree add -b lfm2.5 branches/lfm2.5 origin/lfm2.5
git worktree add -b qwen3.5-dense branches/qwen3.5-dense origin/qwen3.5-dense
~~~

上述命令适用于全新克隆。教材可直接阅读。按 [环境与复现步骤](SETUP.md) 检查全部课程、从自备的 SDK 和 CLI 恢复本地源文件，或只装配一个模型。

## 同一测试条件下的板端结果

下表是 2026 年 12 月 25 日的历史实测。使用 CLI 1.9.2 原版 `main`、各分支对应的运行库和 8.16.0 转换结果。输入占 128 个位置，生成 32 步，预热 1 轮后取 5 轮中位数。**Prefill** 是处理输入的速度，**Decode** 是逐步生成的速度。初始化、图切换和图像处理单独计时。

| 模型 | 文字位置 | 图像位置 | Prefill (token/s) | Decode (token/s) | 分阶段记录 |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-0.8B 文本 | 128 | 0 | 1225.82 | 53.71 | [text](https://github.com/dr3334/qwen3_5_np8/blob/qwen3.5-dense/experiments/evidence/converter816.json) |
| Qwen3.5-0.8B 图文 | 64 | 64 | 1225.30 | 54.57 | [vision](https://github.com/dr3334/qwen3_5_np8/blob/qwen3.5-dense/experiments/evidence/converter816.json) |
| LFM2.5-230M 文本 | 128 | 0 | 2800.80 | 97.78 | [text](https://github.com/dr3334/qwen3_5_np8/blob/lfm2.5/experiments/evidence/converter816.json) |

Qwen 文本模式跳过视觉编码。图文测试使用 256 × 256 RGB 图像，预处理 0.35 ms，视觉编码器推理 44.87 ms，从请求到首个词元 151.95 ms。合图后每个 128 位置的语言块提交一次，每步生成提交一次，视觉编码另计。其他 Dense 规格未在这套板端配置上验证。

LFM 另有扩展入口和不同上下文容量的实验，不能直接与表中原版入口比较。量化可能改变生成结果，请同时看 [2048 上下文精度报告](https://github.com/dr3334/qwen3_5_np8/blob/lfm2.5/PTQ2048-精度报告.md) 和 [128 条校准对照](https://github.com/dr3334/qwen3_5_np8/blob/lfm2.5/experiments/lessons/LFM-027.md)。

## 发布范围

仓库提供适配代码、增量、教程、实验摘要和验证脚本。SDK 与 CLI 原始文件、工具安装包、权重、校准张量、图片、编译产物和整份运行日志均需在本地准备。历史提交编号仅用于追溯原开发记录。详见 [第三方材料说明](THIRD_PARTY.md)。
