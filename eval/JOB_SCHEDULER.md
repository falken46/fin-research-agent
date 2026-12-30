# 本地回归任务调度

[调度模块](job_scheduler.py)使用 Python 3.12 标准库。适用于已审核的本地测试、离线复算和检查。`run_jobs` 启动子进程并等待整组结束。可以把调用代码放进自己的后台工作进程或线程，外部按需读取 `progress.md`。保持调度进程运行，直到返回状态。

## 最小示例

从项目根目录执行。示例在临时目录使用四个无副作用的子进程，结束后清理目录。需要保留记录时可将 `folder` 改为本次运行独占的新目录。

```python
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.job_scheduler import Job, run_jobs, verify_archive

cmd = (sys.executable, "-I", "-B", "-c", "print(sum(range(100)))")
jobs = [
    Job("unit", cmd, timeout_s=30),
    Job("style", cmd, mutex="tool_cache"),
    Job("types", cmd, mutex="tool_cache"),
    Job("timing", cmd, depends_on=("unit", "style", "types"), exclusive=True),
]

with TemporaryDirectory() as temp:
    folder = Path(temp) / "batch"
    states = run_jobs(jobs, folder)
    assert set(states.values()) == {"succeeded"}
    assert verify_archive(folder) == states
    assert run_jobs(jobs, folder) == states
    print((folder / "progress.md").read_text(encoding="utf-8"))
```

## 计划与状态

- `Job(id, command, cwd=None, depends_on=(), exclusive=False, mutex=None, timeout_s=1800, inputs=())`。使用公开、不带敏感信息的任务名和资源名。以英文字母开头，后续只含英文字母、数字、下划线、减号，最长 64 字符。命令传参数序列，优先使用绝对可执行文件路径。工作目录必须已经存在。
- `inputs` 指向计划启动时已经存在的普通文件。相对路径从该任务的 `cwd` 解析。例如把对应脚本和依赖锁放入 `inputs`，可以拒绝在旧结果上重用已改动的输入。调度器进入时计算摘要，并在每个任务即将启动时重算该项声明的输入。排队期间若输入丢失或发生变化，此项和后代会被阻断，另在状态记录中标注 input_changed。文件读取后仍可能被修改，请使用受控的只读输入。
- `max_workers` 默认 2。就绪任务按清单顺序考虑。只有所有依赖均成功才允许执行。资源名相同的任务互斥，独占任务等在途任务排空后才启动。不同调度目录之间不共享资源锁或并发配额。
- 状态包括 `pending`、`running`、`succeeded`、`failed`、`blocked`、`timed_out`、`cancelled` 和 `unresolved`。启动失败或非零退出记作失败。子任务失败后其依赖方被阻断，独立任务可以继续。终态不会自动重试。调用者应检查所有状态，需要时由自己的入口返回非零退出码。
- 取消可以传入 `threading.Event` 并调用 `set()`，或在归档目录新建空的 `STOP` 文件。超时时间单位为秒，从启动进程前开始。停止时尝试结束子进程树，无法确认时保留未决。已经产生的文件和外部副作用不会自动回滚，独立脱离的后台进程也可能继续存活。

## 归档与中断

每个归档目录只由一个调度进程写入。放在本机受信、可写的普通目录下。目录或祖先路径含符号链接、目录联接点、`..`，归档中有未知条目、软链接或硬链接时会拒绝。任务自己的结果和外部日志请写入兄弟目录。保持 `.lock` 文件及以下文件不变。

| 文件 | 内容 |
| --- | --- |
| `progress.md` | 当前状态表及 UTC 事件顺序 |
| `ledger.csv` | 每项最新状态、起止时刻、耗时和退出码 |
| `state.json` | 计划摘要、状态和事件记录 |
| `manifest.json` | 以上三个文件的 SHA-256 校验值 |

启动前先持久化 `running`。相同计划、并发数、工作目录、命令和声明输入再次进入时，已完成任务直接复用。旧进程遗留的 `running` 变为 `unresolved`，为避免与仍在运行的任务冲突，其余待发任务也会被阻断。对照实际进程与外部记录后再决定是否另开新批次。切勿简单复制任务到新目录来重试可能产生费用或副作用的请求。

单文件通过临时文件替换，整组文件不保证原子提交。若进程恰在多份文件更新之间停止，或清单与内容不符，校验会报错并拒绝继续。保留现场人工核对。请在调度结束后调用 `verify_archive(folder)`。如需发现清单也被改写，另行妥善保管清单摘要。这里校验的是调度记录，任务产物应由各自的验证程序另行核对。

## 权限与信息范围

调度器直接执行受信命令，权限等同调用进程。它不隔离文件系统或网络。命令、输入路径、标准输出、标准错误与环境原文不会写入调度归档。子进程关闭标准输入，输出送往空设备，只继承有限的路径、临时目录、语言、系统登录名（Windows 的 `USERNAME`，供本地审批读取）及测试缓存环境。不要将密钥、个人数据放进任务名、参数或环境。需要详细输出时，在已审核的任务代码中写入独立受控位置，并自行检查脱敏范围。

运行 `python -B -m pytest -q tests/test_job_scheduler.py` 可执行[专项测试](../tests/test_job_scheduler.py)。
