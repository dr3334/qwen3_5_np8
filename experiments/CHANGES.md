# 如何复查本轮变更

## 2026-12-26　课程与交接同步

管理根的 study.py 统一生成最近完成、当前实测与仍需验证三个栏目。每次提交按暂存记录更新教材，提交后从已提交的索引更新本分支交接。保留 CVT-816 等已实测项和 GDN-100 等待实验项的区分，本轮没有改动 Qwen 的图、权重或运行时。

## 2026-12-25　Converter 8.16.0

兼容保留三维输出的全连接层，分开验证纯文本与图文 PTQ。设备默认使用原版 1.9.2 main、单图 Prefill、单图 Decode 和可选 cal4。逐文件说明见 [CVT-816](lessons/CVT-816.md)。

## 早期回归工具

先读 [学习目录](README.md)，再按编号核对 [选择依据](decisions.md)。在分支的 `experiments/records` 维护原始条目，`evidence` 保存精简证据。每次生成同步更新课程和索引。完整操作见管理根目录的 `environment/WORKFLOW.md`。

| 文件 | 改动及原因 |
|---|---|
| `vision/src/check_prefill.py`、`test_boundary.py` | 逐项对照 14 种文本和 6 种图文长度，各两遍。缺项、顺序变化、步数错误或生成 ID 变化应报错，避免 zip 截断漏检。 |
| `vision/src/report_prefill.py`、`check_prefill.py` | 增加单独输出目录，复算不覆盖历史证据。 |
| `vision/src/check_math.py` | 18 层的 tile 和 paired 对照独立双精度参考，并检查 7 组块长和有效行。 |
| `vision/src/unit.sh`、`check_cli.py` | 检查所需输入。为开启视觉的模拟日志提供有效耗时并保留异常用例。 |
| `skill/mtk-qwen35-sdk342-fusion/SKILL.md` | 增加按编号查历史和单独交付的步骤。 |

固定历史和自由生成仍保留原始差异。此次未改模型计算或 CLI 运行时。
