# Fin Research Agent 使用指南

[项目首页](../README.md) · [离线演示](#离线演示) · [跨仓复算](#跨仓复算) · [真实提问](#真实提问) · [审批与恢复](#审批与恢复) · [评测复核](#评测复核)

以下命令都在仓库根目录运行。使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，先执行 `uv sync --locked` 安装锁定版本的依赖。

## 离线演示

```sh
uv run --locked python -m scripts.synthetic_demo
uv run --locked python cli.py trace runtime/demo/synthetic.trace.jsonl
uv run --locked python -m scripts.render_demo_svg runtime/demo/synthetic.trace.jsonl
```

前两行生成并回放轨迹，第三行在同一目录生成 `synthetic.replay.svg`。演示使用本地脚本模拟两轮模型回复，实际运行主循环、权限检查和内存数据库查询。无需密钥、行情库或 Docker。公司、金额和 token 用量均为合成数据，不能用来估算真实任务成本。

回放时找三处信息。

1. `demo_revenue` 获得 `allow`，随后出现 `SELECT` 和单独绑定的参数 `样本甲`。
2. 查询返回 2 行。展开 JSONL 的 `tool_finished` 事件可看到营业收入原值 80 和 100 万元。
3. `final_answer` 给出的同比增幅为 `(100 / 80 − 1) × 100% = 25.00%`，会话以 `completed` 结束。

轨迹已存在时，生成器退出并保留原文件。重看只需执行 `trace`。另存一份可使用以下命令。

```sh
uv run --locked python -m scripts.synthetic_demo --output runtime/demo/repeat.trace.jsonl
uv run --locked python cli.py trace runtime/demo/repeat.trace.jsonl
```

[演示源码](../scripts/synthetic_demo.py) · [回放测试](../tests/test_trace_view.py) · [SVG 渲染器](../scripts/render_demo_svg.py)

## 跨仓复算

**80 万元增至 100 万元，增幅是 25% 还是 20%？** 这两个结果分别以上期和本期为分母。同比增长率使用上期营收，因此 `(100 − 80) / 80 = 25%`。

把本仓库和 [AgentLens](https://github.com/falken46/AgentLens) 放在同一父目录，保留目录名 `fin-research-agent` 和 `AgentLens`。以下命令从 `fin-research-agent` 根目录开始，每个仓库各自使用锁定的 Python 环境。只需在任一项目的指南里执行一次。

```sh
uv run --locked python -m scripts.bundle_demo
cd ../AgentLens
uv run --locked python examples/check_fin_growth.py ../fin-research-agent/runtime/demo/fin-bundle
```

[导出演示](../scripts/bundle_demo.py)独立构造 7 个合成事件，包含一次模拟的财报工具返回。导出器按白名单提取两行营收，企业代号替换为 `e1`。这里不调用生产查询工具，也不读取默认回放文件。工具参数、问题与回答正文均未写入示例包。

[核验脚本](https://github.com/falken46/AgentLens/blob/main/examples/check_fin_growth.py)先校验包的文件清单与摘要，再按年度读取金额，调用财务指标实现重新计算。预期输出如下。

```text
营收（元） 2017=800,000.00  2018=1,000,000.00
复算增幅 25.00%
一致    25.00%
不一致  20.00%
```

- **重看结果**　保留生成目录，在 `AgentLens` 里重跑最后一条命令。要重新导出，在 Fin 命令后加 `--output runtime/demo/fin-bundle-2`，并同步替换读取路径。生成器拒绝覆盖已有目录。
- **区分两种结果**　示例完成两次对照时退出码为 0，其中一项故意不一致。文件校验失败、两期营收不完整或上期营收为零时返回 2，不能据此推断增长率为零。
- **使用范围**　此示例固定企业代号、日期和两个待核数值，不做全文评分。保管好自己的真实数据包，文件校验只能检查与清单的一致性。

## 真实提问

真实任务使用本地快照，`ask` 会调用外部模型并可能产生费用。实验验证过 `deepseek-flash`，其他兼容接口需要另行确认。

1. 将 `.env.example` 复制为本地 `.env`，填写 `DEEPSEEK_API_KEY`。不要将本地配置或运行记录提交到仓库。
2. 运行 `uv run --group data python -m scripts.fetch_snapshot`。该[脚本](../scripts/fetch_snapshot.py)经 AkShare 获取公开数据，生成 `data/snapshot/fin.duckdb` 并更新 `data/manifest.json`。数据源可能修订历史数据，重新拉取的快照指纹可能与已发布评测不一致。
3. 涉及沙箱计算时，启动 Docker 后执行 `docker build -t fin-sandbox:py312 sandbox/`。沙箱不可用时，计算工具拒绝执行。

```sh
uv run --locked python cli.py ask "贵州茅台 2023 年和 2024 年的营业总收入与加权平均 ROE 分别是多少？"
```

`ask` 开始时显示主会话编号。命令结束后检查停止原因、token 用量和回答检查提示。只有 `completed` 表示已交付。有对应价格配置时会显示按时段折算的成本估算，实际费用以供应商账单为准。

| 新会话参数 | 行为 |
| --- | --- |
| `--parallel-subagents 2` | 允许同一轮独立子任务最多两路并发。可选 1–4，默认顺序执行。是否派生由模型决定。 |
| `--session-tokens 28000` | 降低会话 token 上限，取值须为正整数且不超过当前配置。父子任务共用总额，子任务还受分配额度限制。 |
| `--guided-selection` | 对可解析的逐步年报筛选，按已查询的结果构造下一步请求，交付前核验原始证据。 |

[命令行参数](../cli.py) · [默认配置](../config/profiles/constrained.yaml) · [请求前预算检查](../harness/request_budget.py) · [年报核验](../domain/annual_selection.py)

## 审批与恢复

把 `SESSION_ID` 替换为 `ask` 显示的主会话编号。先看状态，再决定是否继续。

```sh
uv run --locked python cli.py resume SESSION_ID --inspect
```

| 当前情况 | 操作 |
| --- | --- |
| 只需查看调用与结果 | `uv run --locked python cli.py trace SESSION_ID`。子任务事件同样写入主会话轨迹。 |
| 会话可继续 | `uv run --locked python cli.py resume SESSION_ID`。沿用原有预算与权限，后续调用模型可能产生费用。 |
| 等待审批 | `uv run --locked python cli.py resume SESSION_ID --request-approval`。重新查看原工具、参数和目标，仍需人工决定。 |
| 显示 `review` 或 `needs_review` | 先查原请求、服务用量和工具结果。程序不会自动重发结果不明的请求。 |
| 已完成或已停止 | 普通 `resume` 显示已保存的答案或停止原因，不再请求模型。 |

导出报告前会询问是否批准。出现「稍后」选项时，输入 `稍后` 或 `later` 可保存待审批位置并退出。审批后报告只写入本地。若写文件时中断，程序根据[原操作与文件回执](../domain/report_receipts.py)核对内容。缺少依据或存在冲突时，先人工核对。

续跑需要可校验的本机会话库与原执行配置，子任务从父会话接续。单独的 JSONL 文件只能回放。`trace` 和导出的 SVG 可能含问题、工具参数、数据或标识符，分享前请审查内容。

[审批实现](../harness/approval.py) · [恢复判定](../harness/resume.py) · [父子恢复测试](../tests/test_joint_resume.py)

## 评测复核

先用合成输入检查答复边界，或在本地运行离线测试。

```sh
uv run --locked python -m scripts.e3_final_regression
uv run --locked ruff check .
uv run --locked pytest -m "not live and not docker"
```

第一条命令检查 4 条独立编写的合成答复。后两条与[离线 CI](../.github/workflows/offline-tests.yml)一致。数字溯源只标记找不到依据的数字，不能验证文字推论。CLI 和预算开发实验开启了回答检查，两组正式对照未开启。

[评测报告](../eval/reports/README.md)提供汇总、样本范围和限制。逐项重算历史结果需要匹配版本的快照和原始记录，公开仓库不分发这些材料。可设置 `FIN_EVAL_RUNS_DIR` 将新实验记录保存在仓库之外。详见[记录与发布边界](../docs/architecture.md#88-实验记录与发布边界)。
