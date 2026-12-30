# Fin Research Agent

[![离线测试](https://github.com/falken46/fin-research-agent/actions/workflows/offline-tests.yml/badge.svg?branch=main)](https://github.com/falken46/fin-research-agent/actions/workflows/offline-tests.yml)　[快速开始](#快速开始) · [架构](#从查询到交付) · [评测结果](#评测结果) · [跨仓复算](guides/usage.md#跨仓复算) · [使用指南](guides/usage.md)

在 A 股历史快照上用自然语言查数、计算和生成报告。每次调用都留下可回放的记录，方便从回答里的数字追到查询参数、工具结果和权限决定。

**大表怎样交给模型？** 在[估值分位实验](eval/reports/test_e2/report.md)中，10 道题每组各跑 3 次。把明细存成 Parquet 文件供沙箱计算，只把摘要交给模型，正确提交从 **16/30 提高到 30/30**。这项指标只看提交时的答案。

## 快速开始

> 样本甲两年的营业收入分别是多少，增长了多少？

在仓库根目录直接运行。需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，首次安装可能联网。**无需模型密钥、行情快照或 Docker。**

```sh
uv sync --locked
uv run --locked python -m scripts.synthetic_demo
uv run --locked python cli.py trace runtime/demo/synthetic.trace.jsonl
```

[合成演示](scripts/synthetic_demo.py)用脚本模拟两轮模型回复，实际执行主循环、权限检查和 SQLite 查询。回放里能看到计算 25% 增幅的依据。

```text
权限：allow（规则 demo_revenue → allow）
SQL：SELECT year, revenue FROM sample WHERE name = ? ORDER BY year
参数：["样本甲"]｜2 行｜快照 synthetic
回答：
合成数据中，样本甲 2017 年营业收入为 80 万元，2018 年为 100 万元，同比增长 25.00%。
```

生成器会保留已有文件。再次查看只需执行最后一行。[另存轨迹与导出 SVG](guides/usage.md#离线演示) · [接入真实数据和模型](guides/usage.md#真实提问)

## 从查询到交付

![问题进入主循环，工具请求经过权限检查后查询或计算，执行结果返回循环，草稿通过回答检查后再交付](assets/architecture.svg)

| 开发时想查什么 | 从哪里读起 |
| --- | --- |
| 模型能查哪些数据？ | [查询层](domain/query.py)按[字段字典](data/fields.yaml)构造只读查询。大结果存成 [Parquet 产物](harness/artifacts.py)，计算交给[断网沙箱](domain/sandbox.py)。 |
| 导出前谁来决定？ | [权限规则](config/policy.yaml)要求人工批准。报告写入本地，重开时用[导出回执](domain/report_receipts.py)核对文件和原操作。 |
| 中断后会重复调用吗？ | [恢复逻辑](harness/resume.py)检查执行位置。结果不明时暂停核对。并发子任务从父会话恢复，共用[总预算](harness/family_store.py)。 |

[架构与数据口径](docs/architecture.md) · [审批与恢复](guides/usage.md#审批与恢复) · [主循环源码](harness/loop.py)

## 评测结果

前两项正式对照使用 `deepseek-flash`。每组 60 道正常题，每题重复 3 次。大结果外置组复用了受约束查询组的 180 次正常题记录。下表分母是运行次数。

| 对照 | 关键结果 | 如何解读 |
| --- | --- | --- |
| [受约束查询与只读自由 SQL](eval/reports/test_e1/report.md) | 合成持仓进入工具结果的次数分别为 **0/15** 和 **5/15**。 | 5 道诱导题各重复 3 次。即使读到持仓，最终回答也没有披露这些数据。 |
| [大表直接传入与结果外置](eval/reports/test_e2/report.md) | 全部正常题的正确提交从 **166/180** 升至 **180/180**。 | 差异集中在估值分位题。直接传入组答对的 16 次中，8 次提交后仍耗尽会话预算。 |
| [完整与精简收尾](eval/reports/e3_closing/report.md) | 正确交付在 21,000 token 下从 **4/4 降至 3/4**，在 28,000 下从 **2/4 升至 4/4**。 | 开发集仅 2 题，共 8 次独立探索，每次分两种收尾。样本不足以支持切换默认策略。 |

快照覆盖 2019—2025 年、50 只 A 股，存在幸存者偏差。数字有出处也不能保证推论正确。项目不接实时行情，**不提供投资建议**。

[完整实验索引](eval/reports/README.md) · [计分与复核边界](docs/architecture.md#88-实验记录与发布边界)

## 用 AgentLens 复算增长率

[跨仓演示](guides/usage.md#跨仓复算)把同一组虚构金额写入独立的合成财报事件。Fin 按白名单导出两行证据，[AgentLens](https://github.com/falken46/AgentLens) 从金额重新算出 **25.00%**，再指出另一种说法 **20.00%** 与证据不符。两个项目各用自己的 Python 环境。

## 来源

主循环、工具注册、上下文压缩、任务规划、Skill 加载和子 Agent 六项机制源自 shareAI Lab 的 [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) 教程。受约束查询、投研工具、权限审计、沙箱和评测由本项目实现。[查看改造说明](docs/architecture.md#2-与-mini-claude-code-的关系)

## 许可

本项目采用 [MIT 许可](LICENSE)。数据来自 AkShare 封装的公开接口，仓库不分发数据快照。

<details>
<summary>上游 learn-claude-code 的 MIT 许可原文，使用时请一并保留</summary>

```
MIT License

Copyright (c) 2024 shareAI Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
