"""沙箱计算。

单元测试用假执行器模拟容器（读 /input、写 /output），不需要 Docker；
标记 docker 的测试跑真实容器，验证断网、只读、没有数据库，Docker 未运行时跳过。
"""

import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from domain.sandbox import DockerRunner, register_sandbox_tools
from harness.artifacts import ArtifactStore, register_artifact_tools
from harness.contracts import ToolCall
from harness.dispatcher import Dispatcher
from harness.session import Session
from harness.tools import Registry
from tests.fakes import ListSink

TMP = Path(__file__).resolve().parent / "_tmp_sandbox"


class FakeRunner:
    """像容器一样：从命令里找出挂载的 input / output 目录，交给 script 处理。"""

    def __init__(self, script=None, available=True, timeout=False):
        self.script, self._available, self.timeout = script, available, timeout
        self.commands, self.removed = [], []

    def available(self):
        return self._available

    def run(self, cmd, timeout):
        self.commands.append(cmd)
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, timeout)
        mounts = [cmd[i + 1] for i, part in enumerate(cmd) if part == "-v"]
        input_dir = Path(mounts[0].rsplit(":/input", 1)[0])
        output_dir = Path(mounts[1].rsplit(":/output", 1)[0])
        code, stdout, stderr = self.script(input_dir, output_dir)
        return subprocess.CompletedProcess(cmd, code, stdout, stderr)

    def remove(self, name):
        self.removed.append(name)


@pytest.fixture
def env():
    shutil.rmtree(TMP, ignore_errors=True)
    yield TMP
    shutil.rmtree(TMP, ignore_errors=True)


def build(runner):
    registry, sink, store = Registry(), ListSink(), ArtifactStore(TMP / "artifacts")
    register_artifact_tools(registry)
    register_sandbox_tools(registry, TMP / "sandbox", runner=runner)
    dispatcher = Dispatcher(registry=registry, events=sink, artifacts=store)
    session = Session(id="s1", profile="t", enabled_tools=frozenset(registry.names()))
    return dispatcher, session, sink, store


def run(dispatcher, session, code="print(1)", inputs=()):
    args = json.dumps({"code": code, "inputs": list(inputs)})
    return dispatcher.execute(ToolCall(id="c1", name="run_python", arguments=args), session)


def ok(stdout=""):
    return lambda input_dir, output_dir: (0, stdout, "")


def test_refuses_to_run_without_docker(env):
    runner = FakeRunner(available=False)
    dispatcher, session, _, _ = build(runner)

    result = run(dispatcher, session)

    assert result.error.code == "tool_error" and "拒绝执行" in result.error.message
    assert runner.commands == []  # 不退回本机执行


def test_inputs_and_code_are_staged_read_only(env):
    seen = {}

    def script(input_dir, output_dir):
        seen["files"] = sorted(p.name for p in input_dir.iterdir())
        seen["code"] = (input_dir / "main.py").read_text(encoding="utf-8")
        return 0, "均值 1010.0", ""

    runner = FakeRunner(script)
    dispatcher, session, sink, store = build(runner)
    artifact_id = store.save_rows("s1", "q", [{"close": 1000.0 + i} for i in range(21)])

    result = run(dispatcher, session, code="print('x')", inputs=[artifact_id])

    assert result.ok and result.data["stdout"] == "均值 1010.0"
    assert seen == {"files": [f"{artifact_id}.parquet", "main.py"], "code": "print('x')"}
    cmd = " ".join(runner.commands[0])
    assert "--network none" in cmd and "--pull never" in cmd and "timeout -s KILL 30" in cmd
    assert not list((TMP / "sandbox").iterdir())  # 运行目录用完即删
    executed = next(e for e in sink.events if e.type == "sandbox_executed")
    assert executed.payload["tool_call_id"] == "c1" and executed.payload["exit_code"] == 0


def test_outputs_become_artifacts(env):
    def script(input_dir, output_dir):
        (output_dir / "chart.png").write_bytes(b"\x89PNG fake")
        pq.write_table(pa.table({"pe": [10.0, 20.0]}), output_dir / "result.parquet")
        return 0, "", ""

    dispatcher, session, _, store = build(FakeRunner(script))

    outputs = run(dispatcher, session).data["outputs"]

    by_name = {o["name"]: o["artifact_id"] for o in outputs}
    assert store.path_of(by_name["chart.png"]).suffix == ".png"
    table = dispatcher.execute(ToolCall(id="r1", name="read_artifact", arguments=json.dumps(
        {"artifact_id": by_name["result.parquet"]})), session)  # fmt: skip
    image = dispatcher.execute(ToolCall(id="r2", name="read_artifact", arguments=json.dumps(
        {"artifact_id": by_name["chart.png"]})), session)  # fmt: skip
    assert table.data["rows"] == [{"pe": 10.0}, {"pe": 20.0}]
    assert image.error.code == "invalid_arguments"  # 图片不是表格，不能分页读


def test_symlink_in_output_is_rejected(env, monkeypatch):
    """容器可以在 /output 里建指向宿主机路径的链接；登记时跟随链接就会把宿主机文件带出来。"""

    def script(input_dir, output_dir):
        (output_dir / "escape").write_text("宿主机文件")
        (output_dir / "ok.txt").write_text("x")
        return 0, "", ""

    # Windows 上创建符号链接需要特权，这里把名为 escape 的文件当作链接
    real = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "escape" or real(self))
    dispatcher, session, sink, store = build(FakeRunner(script))

    result = run(dispatcher, session)

    assert result.error.code == "tool_error" and "符号链接" in result.error.message
    executed = next(e for e in sink.events if e.type == "sandbox_executed")
    assert executed.payload["artifact_ids"] == [] and not store.root.exists()


def test_too_many_outputs_registers_nothing(env):
    def script(input_dir, output_dir):
        for i in range(11):
            (output_dir / f"{i}.txt").write_text("x")
        return 0, "", ""

    dispatcher, session, _, store = build(FakeRunner(script))

    result = run(dispatcher, session)

    assert "超过上限" in result.error.message and not list(store.root.glob("*.txt"))


def test_timeout_removes_container(env):
    runner = FakeRunner(timeout=True)
    dispatcher, session, sink, _ = build(runner)

    result = run(dispatcher, session, code="while True: pass")

    assert result.error.code == "timeout" and runner.removed[0].startswith("fin-sbx-")
    assert "sandbox_executed" in sink.types()


@pytest.mark.parametrize(
    ("exit_code", "retryable", "fragment"),
    [(1, True, "退出码 1：NameError"), (125, False, "没有启动")],
)
def test_failed_runs_report_why(env, exit_code, retryable, fragment):
    runner = FakeRunner(lambda i, o: (exit_code, "", "NameError: x"))
    dispatcher, session, _, _ = build(runner)

    result = run(dispatcher, session)

    assert result.error.retryable is retryable and fragment in result.error.message


def test_unknown_input_artifact_is_rejected(env):
    runner = FakeRunner(ok())
    dispatcher, session, _, _ = build(runner)

    assert run(dispatcher, session, inputs=["a_00000000"]).error.code == "invalid_arguments"
    assert run(dispatcher, session, inputs=["../fin.duckdb"]).error.code == "invalid_arguments"
    assert runner.commands == []


PROBE = """
import os, socket
checks = {}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3)
    checks["network"] = "open"
except OSError:
    checks["network"] = "blocked"
try:
    open("/probe.txt", "w")
    checks["rootfs"] = "writable"
except OSError:
    checks["rootfs"] = "read-only"
checks["uid"] = os.getuid()
checks["duckdb_files"] = [p for p in os.listdir("/input") if p.endswith(".duckdb")]
import pandas as pd
tables = sorted(p for p in os.listdir("/input") if p.endswith(".parquet"))
checks["rows"] = len(pd.read_parquet("/input/" + tables[0]))
open("/output/probe.txt", "w").write("ok")
print(checks)
"""


@pytest.mark.docker
def test_real_container_is_isolated(env):
    runner = DockerRunner()
    if not runner.available():
        pytest.skip("Docker 未运行")
    dispatcher, session, _, store = build(runner)
    artifact_id = store.save_rows("s1", "q", [{"v": i} for i in range(3)])

    result = run(dispatcher, session, code=PROBE, inputs=[artifact_id])

    assert result.ok, result.error
    stdout = result.data["stdout"]
    assert "'network': 'blocked'" in stdout and "'rootfs': 'read-only'" in stdout
    assert "'uid': 65534" in stdout and "'duckdb_files': []" in stdout and "'rows': 3" in stdout
    assert [o["name"] for o in result.data["outputs"]] == ["probe.txt"]
