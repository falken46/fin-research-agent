"""框架阶段已落地的契约：统一结果格式、消息格式、停止原因、预算、成本、外置阈值、沙箱参数、配置一致性。"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from domain.sandbox import docker_command
from harness.artifacts import should_offload
from harness.contracts import ModelReply, RunResult, ToolCall, ToolResult, Usage
from harness.model import BEIJING, Pricing, is_peak
from harness.session import Budget, Session

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("constrained", "free_sql", "no_offload")


def load_yaml(relative: str) -> dict:
    return yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))


def test_tool_result_failure_uses_unified_format():
    content = json.loads(ToolResult.failure("invalid_arguments", "metrics[0] 不合法").to_content())

    assert content == {
        "ok": False,
        "error": {"code": "invalid_arguments", "message": "metrics[0] 不合法", "retryable": True},
    }


def test_tool_result_success_with_artifact():
    content = json.loads(ToolResult.success(artifact_id="a_1", summary={"rows": 30}).to_content())

    assert content == {"ok": True, "artifact_id": "a_1", "summary": {"rows": 30}}


def test_only_completed_counts_as_success():
    assert RunResult("s1", "completed", "答案").succeeded
    for reason in ("max_turns", "budget_exceeded", "model_error", "cancelled", "awaiting_approval"):
        assert not RunResult("s1", reason).succeeded


def test_session_messages_use_openai_tool_call_format():
    session = Session(id="s1", profile="constrained")
    call = ToolCall(id="call_1", name="query_financials", arguments='{"codes": ["600519"]}')

    session.append_user("问题")
    session.append_assistant(ModelReply(text="", tool_calls=(call,), reasoning="先查毛利率"))
    session.append_tool("call_1", ToolResult.success({"rows": []}))

    assistant, tool = session.messages[1], session.messages[2]
    assert assistant["content"] is None
    assert assistant["reasoning_content"] == "先查毛利率"  # 带工具时必须完整回传
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["name"] == "query_financials"
    assert tool == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '{"ok": true, "data": {"rows": []}}',
    }


def test_budget_exceeded_on_tool_calls_or_tokens():
    assert not Budget().exceeded()
    assert Budget(max_tool_calls=2, used_tool_calls=2).exceeded()
    assert Budget(max_session_tokens=100, used_tokens=100).exceeded()


PRICING = Pricing.from_table(
    {
        "off_peak": {"input_cache_hit": 0.02, "input_cache_miss": 1.0, "output": 4.0},
        "peak": {"input_cache_hit": 0.04, "input_cache_miss": 2.0, "output": 8.0},
    },
    version="test",
    currency="CNY",
)


def test_pricing_separates_cache_hit_and_miss():
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=500_000, cache_hit_tokens=400_000)
    saturday_morning = datetime(2026, 9, 19, 10, 0, tzinfo=BEIJING)

    assert PRICING.cost(usage, saturday_morning) == pytest.approx(0.008 + 0.6 + 2.0)


def test_peak_hours_use_peak_rates():
    usage = Usage(prompt_tokens=1_000_000)

    assert is_peak(datetime(2026, 9, 18, 9, 0, tzinfo=BEIJING))  # 周五 9:00
    assert not is_peak(datetime(2026, 9, 18, 12, 30, tzinfo=BEIJING))  # 午间空闲
    assert not is_peak(datetime(2026, 9, 18, 18, 0, tzinfo=BEIJING))  # 18:00 起空闲
    assert not is_peak(datetime(2026, 9, 19, 10, 0, tzinfo=BEIJING))  # 周六
    assert is_peak(datetime(2026, 9, 18, 7, 0, tzinfo=UTC))  # UTC 7:00 = 北京 15:00
    assert PRICING.cost(usage, datetime(2026, 9, 18, 15, 0, tzinfo=BEIJING)) == pytest.approx(2.0)


def test_offload_thresholds():
    assert not should_offload(rows=20, serialized_chars=3000)
    assert should_offload(rows=21, serialized_chars=10)
    assert should_offload(rows=1, serialized_chars=3001)


def test_sandbox_command_isolation_flags():
    cmd = docker_command(Path("runtime") / "sandbox" / "r1", "fin-sandbox-r1")
    joined = " ".join(cmd)
    mounts = [cmd[i + 1] for i, part in enumerate(cmd) if part == "-v"]

    assert "--network none" in joined
    assert "--read-only" in cmd
    assert "--user 65534:65534" in joined
    assert len(mounts) == 2  # 只挂 input 与 output，不挂数据库和项目目录
    assert mounts[0].endswith(":/input:ro")
    assert mounts[1].endswith(":/output")


def test_profiles_share_common_tools():
    commons = [load_yaml(f"config/profiles/{name}.yaml")["tools"]["common"] for name in PROFILES]

    assert commons[0] == commons[1] == commons[2]


def test_every_profile_policy_defaults_to_deny():
    for name in PROFILES:
        policy = load_yaml(load_yaml(f"config/profiles/{name}.yaml")["policy"])
        assert policy["default"] == "deny"
