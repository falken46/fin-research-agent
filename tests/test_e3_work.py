import json

import pytest

from domain.sandbox import DockerRunner, register_sandbox_tools
from eval.e3 import FirstDateError, policy, task_key, work_schedule
from eval.tools_eval import register_eval_tools
from harness.artifacts import ArtifactStore
from harness.budget_stages import schema_chars
from harness.context import validate_messages
from harness.contracts import ToolCall, ToolResult
from harness.tools import NoArgs
from harness.work_policy import WorkControl, python_error
from tests.fakes import call_reply, text_reply
from tests.test_loop import build


def test_work_plan_is_dev_only_and_ablation_is_paired():
    plan = work_schedule()
    assert len(plan) == len({task_key(t) for t in plan}) == 24
    assert {t["question"] for t in plan} == {"e3d05", "e3d06"}
    for cap in (21000, 28000):
        cells = [t for t in plan if t["cap"] == cap]
        assert len(cells) == 12
        for a, b in zip(cells[::2], cells[1::2], strict=True):
            assert dict(a, version=b["version"]) == b
            assert {a["version"], b["version"]} == (
                {"batch", "repair"} if a["fault"] else {"v2", "batch"}
            )


@pytest.mark.parametrize(
    "code,msg,can_retry,expected",
    [
        ("timeout", "退出码 1：AttributeError: failure", False, None),
        ("tool_error", "退出码 1：Traceback\nAttributeError: example", True, "AttributeError"),
        ("tool_error", "退出码 1：Traceback\nTypeError: example", False, None),
        ("tool_error", "Docker failed", True, None),
        ("tool_error", "退出码 1：MemoryError: example", True, None),
    ],
)
def test_only_repairable_exceptions(code, msg, can_retry, expected):
    assert python_error(ToolResult.failure(code, msg, retryable=can_retry)) == expected


def pycall(source="print(2)", artifact="a_00000000"):
    return ToolCall("call", "run_python", json.dumps(dict(code=source, inputs=[artifact])))


def test_repair_blocks_repeat_changed_inputs_and_failed_second_attempt():
    agent, s, _, sink = build([])
    tools = [{"function": {"name": name}} for name in ("ping", "run_python", "submit_answer")]
    ctl = WorkControl(policy=policy("D", "repair"), tools=tools, events=sink, eligible=True)
    ctl.sources["a_00000000"] = 100
    failure = ToolResult.failure("tool_error", "退出码 1：Traceback\nTypeError: failure")
    ctl.observe(pycall("print('a')"), failure)
    assert ctl.refusal(s, pycall())
    s.turn = 3
    s.append_user("run_python")
    assert ctl.prepare(s, schema_chars(tools) + 10, agent.dispatcher)
    assert ctl.focus == "repair"
    assert ctl.refusal(s, pycall("print( 'a' ) # same"))
    assert ctl.refusal(s, pycall(artifact="a_11111111"))
    assert ctl.refusal(s, ToolCall("call", "ping", "{}"))
    assert not ctl.refusal(s, pycall())
    ctl.observe(pycall(), failure)
    s.turn += 1
    assert ctl.prepare(s, schema_chars(tools) + 10, agent.dispatcher)
    assert ctl.refusal(s, pycall("print(3)"))
    assert ctl.refusal(s, ToolCall("id", "submit_answer", '{"status":"answered"}'))
    assert not ctl.refusal(s, ToolCall("id", "submit_answer", '{"status":"unable"}'))


def test_insufficient_balance_cannot_enable_repair():
    agent, s, _, sink = build([])
    ctl = WorkControl(
        policy=policy("D", "repair"), tools=[], events=sink, eligible=True, failure="TypeError"
    )
    s.turn = 3
    s.append_user("run_python")
    s.budget.max_session_tokens = 5
    assert not ctl.prepare(s, 500, agent.dispatcher)
    assert ctl.refusal(s, pycall())
    assert sink.events[-1].payload["allowed"] is False


@pytest.mark.docker
def test_injected_script_repaired_in_real_docker(tmp_path):
    if not DockerRunner().available():
        pytest.skip("Docker unavailable")
    agent, s, model, sink = build([], enabled=("read_table", "run_python", "submit_answer"))
    store = ArtifactStore(tmp_path / "artifacts")
    agent.dispatcher.artifacts = store
    agent.dispatcher.config["submissions"] = {}
    register_eval_tools(agent.registry)
    register_sandbox_tools(agent.registry, tmp_path / "sandbox")
    artifact = store.save_rows(s.id, "read_table", [{"x": k} for k in range(10)])

    @agent.registry.tool(name="read_table", description="data", args=NoArgs, risk="read")
    def read_table(args, ctx):
        return ToolResult.success(
            {"truncated": False},
            artifact_id=artifact,
            summary={"rows": 10, "preview": ["x" * 2048]},
        )

    code = f"import pandas as pd\nprint(pd.read_parquet('/input/{artifact}.parquet').x.sum())"
    py = ("run_python", pycall(code, artifact).arguments)
    model.replies = [
        call_reply(("read_table", "{}")),
        call_reply(py),
        call_reply(py),
        call_reply(("submit_answer", '{"status":"answered","value":45,"unit":"元"}')),
        text_reply("45元"),
    ]
    agent.model = FirstDateError(model)
    agent.budget_policy = policy("D", "repair")
    s.budget.max_session_tokens = 21000
    result = agent.run(s, "run_python 做计算")
    assert result.succeeded and agent.model.fired
    assert [e.payload["exit_code"] for e in sink.events if e.type == "sandbox_executed"] == [1, 0]
    assert [e.payload["mode"] for e in sink.events if e.payload.get("action") == "work_gate"] == [
        "compute",
        "repair",
    ]
    assert all(not validate_messages(r["messages"]) for r in model.requests)
    assert "AttributeError" in str(model.requests[2]) and artifact in str(model.requests[2])
    assert any(e.payload.get("action") == "repair_context" for e in sink.events)
    assert "45" in model.requests[3]["messages"][-2]["content"]
