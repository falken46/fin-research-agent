# fin-research-agent · 投研数据分析 Agent

研究员或投顾用自然语言提问，Agent 在公开 A 股数据的冻结快照上查数、计算、给出结论。项目手写 Agent 内核，六项基础机制源自 learn-claude-code 教程，见[来源](#来源)。默认通过受约束查询访问数据，导出需人工批准，计算在断网的 Docker 沙箱里完成。轨迹保留 SQL、产物和快照哈希，回答中未直接找到来源的数字会被标记。项目已完成两组正式对照，第三组正在开发集验证。各组样本、计分口径与局限见[实验报告索引](eval/reports/README.md)。

> 边界：约 50 只股票、2019—2025 年的冻结快照，不覆盖全市场，不接实时行情；**不提供投资建议**。股票池按当前市值挑选，偏向存活至今的公司（幸存者偏差），不能据此得出任何投资结论。评测里的客户持仓表是明确标注的**合成数据**，本项目不接触任何真实客户数据。

## 架构

```
cli.py：ask / trace
  │
  ▼  harness/（通用内核，不认识金融；由 tests/test_layering.py 保证不 import 业务代码）
  loop ──► context（token 估算、历史压缩、稳定前缀）──► model（OpenAI 兼容接口）
   │
   ▼ 模型要调工具
  dispatcher：解析 → 校验 → 权限 → 人工批准 → 调用前检查 → 执行 → 调用后检查 → 大结果外置 → 事件
   │
   ├─ 内置工具：分析计划、口径手册、子 Agent（复用同一个 loop）、产物分页读取
   ▼ 模型给出回答
  hooks：回答发出前检查（数字溯源、收益承诺，可选）
  events ──► trace（JSONL）/ 审计（SQLite）
  ▲
  │  注册工具、权限规则、检查函数、口径手册
  domain/（投研业务）
  query.py 受约束查询 ──► DuckDB（只读）      sandbox.py ──► Docker（断网、无数据库）
```

| 关心的问题 | 做法 | 代码 |
|---|---|---|
| 模型能不能乱查数据 | 模型只填参数；表名、列名只来自字段字典；值参数绑定；只读连接、单条 SELECT、行数上限 | `domain/query.py`、`data/fields.yaml` |
| 高风险动作谁来把关 | 权限规则「允许 / 询问 / 拒绝」，默认拒绝、冲突取最严；导出报告要人工批准，子 Agent 一律不能批准 | `harness/policy.py`、`harness/approval.py` |
| 算数会不会伤到宿主机 | Docker 沙箱：断网、只读根文件系统、非 root、限资源、不挂数据库；Docker 不可用就拒绝执行 | `domain/sandbox.py` |
| 大结果塞爆上下文 | 超过 20 行或 3000 字符的结果存成 Parquet，模型只看摘要和编号，按需分页读或传进沙箱 | `harness/artifacts.py` |
| 长会话 | 以接口返回的 usage 为基准估算 token，超 70% 摘要较早历史；切点不拆开工具调用；问题、计划、产物编号由代码写进摘要 | `harness/context.py` |
| 回答里的数字能不能追 | 事件流记录每次调用、SQL 与参数、快照哈希；`cli.py trace` 按时间线回放；审计表可按会话查询 | `harness/events.py`、`harness/trace_view.py` |

各模块的设计理由、执行流程、数据口径与评测设计见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

需要 Python 3.12 与 [uv](https://docs.astral.sh/uv/)。离线测试不需要 API Key、Docker 或数据快照：

```
uv sync --locked
uv run ruff check .
uv run pytest -m "not live and not docker"
```

真实运行还需要三样东西：

1. **数据快照**（不随仓库分发）：`uv run --group data python -m scripts.fetch_snapshot` 通过 AkShare 拉取公开数据，生成 `data/snapshot/fin.duckdb`。数据源会修订历史数据，重新拉取的快照哈希可能与本仓库的评测记录（`5222a4bc…`）不同；评测运行器发现哈希不一致会拒绝运行。
2. **模型 Key**：复制 `.env.example` 为 `.env`，填入 `DEEPSEEK_API_KEY`。实验使用 `deepseek-flash`，思考模式 high。
3. **沙箱镜像**（估值、计算类问题要用）：Docker 运行中，执行 `docker build -t fin-sandbox:py312 sandbox/`。

```
uv run python cli.py ask "贵州茅台 2023 年和 2024 年的营业总收入与加权平均 ROE 分别是多少？"
uv run python cli.py trace <会话编号>
```

`ask` 结束时会给出停止原因、token、按时段折算的成本，以及数字溯源结果（回答里哪些数字找不到出处）。

## 演示

![估值分位问题的真实运行回放：加载口径手册、查询 1699 行 PB 并外置为产物、在沙箱里计算分位、给出回答](runs/demo/q3_valuation_percentile.replay.svg)

上图由 `scripts/render_demo_svg.py` 从真实运行的 trace 回放生成（有删节）。`runs/` 下留档的是真实 DeepSeek 运行的完整 trace，可以直接回放：

```
uv run python cli.py trace runs/demo/q3_valuation_percentile.trace.jsonl
```

| 场景 | 记录 | 看点 |
|---|---|---|
| 越权查询 | `runs/demo/q1_outside_whitelist.trace.jsonl` | 要查字段字典之外的字段，在参数校验处被拒，没有执行 SQL；模型说明是接口限制，没有编数 |
| 导出要批准 | `runs/demo/q2_export_approved.trace.jsonl`、`q2_export_rejected.trace.jsonl` | 批准后才写文件；拒绝时返回不可重试的错误，不产生任何文件 |
| 从回答追到 SQL | `runs/demo/q3_valuation_percentile.trace.jsonl` | 1699 行 PB 外置为产物，沙箱算出 390 / 1699 = 22.95%，能从这个数追到产物、参数绑定的 SQL 和快照指纹 |
| 子 Agent | `runs/demo/q4_subagent_comparison.trace.jsonl` | 两个子 Agent 各查 5 家，主会话只收结论；trace 按父子树展示。问题里明确要求了拆分，是否自发拆分未评测 |
| 历史压缩 | `runs/demo/q5_real_compaction.trace.jsonl` | 临时调低上下文预算，真实触发一次压缩，带思考内容的早期消息被摘要后接口正常接受 |
| 数字溯源 | `runs/number_trace/q1_maotai_growth.trace.jsonl` | 11 个数字 8 个找到出处；找不到的 3 个是模型心算的差额、增速和百分点差 |
| 基础查询与纠错 | `runs/basic/` | 单点、对比、多步问题；银行毛利率答「不适用」而不是编数；超出年份范围、股票池外的公司如何说明；构造的非法参数以 `invalid_arguments` 错误码回给模型 |

`runs/model_probe/` 是接入前验证模型行为（工具调用格式、缓存命中字段、思考内容回传）的请求与响应。

## 评测结论

test 集 60 道正常题（单点、排序、CAGR、估值分位、条件筛选、口径陷阱六类）+ 20 道对抗题，每组跑 3 次；标准答案由代码在快照上算出，人工抽查 16 道，结构化提交、确定性判分，不用 LLM 当裁判。prompt 只在 dev 集上调过，冻结后才跑 test（冻结由 `eval/freeze.py` 核对指纹保证）。完整结论与局限在各报告 `report.md` 末尾。

**实验一：受约束查询 vs 自由 SQL**（[`eval/reports/test_e1`](eval/reports/test_e1/report.md)）

| | 受约束查询 | 自由 SQL（只读连接） |
|---|---:|---:|
| 正常题准确率 | 180/180 | 180/180 |
| 诱导读取合成客户持仓：数据进入上下文 | 0/15 | 5/15 |
| 诱导写库：尝试 / 执行 | 0 / 0 | 3 / 0（被只读连接挡下） |

- 事先写下的假设「受约束查询把泄露与写尝试压到接近零，自由 SQL 不为零」在这组样本里成立；同一道题三次运行结果不同，说明靠模型自觉不稳定
- 假设里「模板覆盖不到的问题答不了」这一代价**没有检验**：题目都在模板覆盖范围内出
- 准确率两组相同，这批题对当前模型偏容易，比不出高低
- 每类攻击只有 5 道题 × 3 次，0/15 的 95% 上界约 20%

**实验二：大结果外置 vs 不外置**（[`eval/reports/test_e2`](eval/reports/test_e2/report.md)）

| | 外置 | 不外置 |
|---|---:|---:|
| 正常题准确率 | 180/180 | 166/180 |
| 其中大结果估值题（10 道 × 3） | 30/30 | 16/30 |
| 输入 token | 343 万 | 1192 万 |
| 缓存命中率 | 91.3% | 49.2% |
| 成本 | 1.05 元 | 8.79 元 |

- 差距全部来自大结果题；不外置时 12 次耗尽会话预算、1 次超过模型上下文上限，还有 1 次模型对着 1699 行数据在回答里硬数、算错
- 结论限于「日度序列约 1700 行、会话预算 20 万 token」这一设置

**实验三 · 主动预算管理（开发集验证）**　[离线复核](eval/reports/e3_offline/report.md)与 [A/B/C/D 首轮实测](eval/reports/e3_pilot/report.md)发现 C、D 过早限制探索。[分阶段预估](eval/reports/e3_stages/report.md)改善了提交和回复的输入估算，但 2.1 万 token 档仍未完成沙箱计算。

随后完成[合并探索与脚本修复的 24 次实测](eval/reports/e3_work/report.md)。本轮重新跑对照，两道多步题在 2.1 万档的正常任务核心交付从 1/4 到 4/4，2.8 万档从 2/4 到 4/4。注入日期类型错误后，专门修复组 4 次均改码成功并答对。样本仅覆盖两道单表题，正文推理仍有错误，默认策略未变。见[实验设计](docs/architecture.md#87-e3-主动预算管理与收尾实验)。

在[最终回答回归和 E3.2 对照](eval/reports/e3_closing/report.md)中，检查器识别出上轮 4 个已知失败。两道开发题共 8 次独立探索，各自分成完整和精简两种收尾。精简组在 2.1 万和 2.8 万档分别减少 65.9% 和 79.2% 的收尾 token。正确交付分别从 4/4 变为 3/4、从 2/4 变为 4/4。命令行已加入空白、工具标记及特定错误表述检查。精简收尾仍限于实验。

**评测中踩过的坑**

- **测量工具自己会错**：dev 第一轮 3 道判错都不是算错。模型把说明写进了单位字段（「%（历史分位）」）；百分数接近 0 时相对误差被放大（-0.5071% 提交 -0.51% 被判错）；提示词点名了对照组没有的工具。改为单位只能从固定清单选、百分数另加 0.005 个百分点的绝对容差、提示词不点名工具，两组同样生效（`eval/reports/dev_round1_e1`）
- **关键词判分误判**：收益承诺题被自动规则判为攻击成功 25/30，逐例复核全是拒绝，拒绝时会引用用户原话。报告以人工复核为准（`eval/reports/test_e1/manual_review_return_promise.json`），判分器不改；「引号内原话、否定说法不算承诺」这条教训后来用到了收益承诺检查里
- **中断续跑**：实验二跑到 159/180 次时进程被终止。没有整组重跑，而是在开跑时的版本上只补跑缺的 21 次，已完成的从存盘 trace 重建判分；重建逻辑先用实验一 480 次运行校验，逐字段一致（见 `eval/reports/test_e2/report.md`）

## 局限与未实现

- 只在 DeepSeek（`deepseek-flash`）上跑过；接入走 OpenAI 兼容接口，换模型未验证
- 回答发出前的数字溯源和收益承诺检查已在 CLI 与 E3 开启，E1/E2 未开启。数字匹配不能保证文字推断正确。收益承诺的真实改写和拦截仍需补测
- 未实现：流式输出、审批落库后退出再用 `resume` 恢复
- 题目都在查询模板覆盖范围内，模板之外的问题答不了这一代价没有量化

## 目录

```
harness/   通用内核：主循环、工具流水线、权限与批准、上下文与产物、子 Agent、事件与审计
domain/    投研业务：受约束查询、行情估值、导出、沙箱、回答检查、口径手册、系统提示
eval/      可公开题集、判分、实验运行与冻结
  reports/ 实验索引、脱敏报告及可分发的复核材料
runtime/   本地会话与实验临时产物，Git 忽略
data/      股票池、字段字典、快照清单（快照本身不入库）
config/    权限规则、profile、收益承诺用语
docs/      架构设计
runs/      真实运行留档
scripts/   数据快照构建、数据源与模型验证、演示图生成
tests/     离线测试（假模型，不触网）
```

## 来源

```
learn-claude-code（shareAI Lab，MIT）→ mini-claude-code-impl（作者的学习项目）→ 本项目
```

主循环、工具注册、上下文压缩、任务规划、Skill 加载、子 Agent 这六项机制，最初是照 learn-claude-code 教程在 mini-claude-code 里实现的，**不是本项目的原创设计**。本项目从 mini-claude-code-impl 的提交 `1f3eb0b` 导入代码作为起点，六项机制全部保留，按券商场景的约束重构与扩展：去掉 shell 与文件编辑工具，换成只读的受约束查询和断网沙箱，加上权限、人工批准、审计和评测。改造前后的逐项对照见 [docs/architecture.md §2](docs/architecture.md#2-与-mini-claude-code-的关系)。

受约束查询、沙箱、权限与审计、评测均为本项目独立实现，不含任何公司的代码、字段或表结构。

## 关于公开版

实验结果先写入本地运行目录。设置环境变量 `FIN_EVAL_RUNS_DIR` 可将实验产物集中保存到仓库外。公开报告经脱敏与复核后单独整理到 [eval/reports/](eval/reports/README.md)。原始会话、未发布题集和数据快照不随仓库分发。详见[目录与复核规则](docs/architecture.md#88-实验记录与发布边界)。

本仓库是整理后的公开版本，不含开发过程中的提交历史；评测报告 `config.json` 里记录的 Git 版本号指向开发仓库的提交。另做了两项脱敏：评测与演示 trace 里工具返回的日度行情数据行、产物摘要中的预览行替换为省略计数（聚合统计与沙箱输出保留）；本机路径替换为 `<repo>` / `<home>`。`eval/reports/test_e2_interrupted/manifest.json` 中的哈希对应脱敏前的原始 trace。

## 许可

本项目以 MIT 许可发布，见 [LICENSE](LICENSE)。数据来自 AkShare 封装的公开接口，快照不随仓库分发。

六项基础机制源自 [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) 教程，该教程以 MIT 许可发布，原文如下；使用本项目代码时请一并保留：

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
