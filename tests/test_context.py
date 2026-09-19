"""上下文估算与历史压缩。核心断言：无论切在哪里，压缩后的消息序列都合法。"""

import json

import pytest

from harness.context import (
    SUMMARY_OPEN,
    TOKENS_PER_CHAR,
    ContextManager,
    estimate_tokens,
    find_cut,
    message_chars,
    validate_messages,
)
from harness.dispatcher import Dispatcher
from harness.loop import Agent
from harness.model import ModelError
from harness.session import Budget, Session
from harness.tools import Registry
from tests.fakes import ListSink, ScriptedModel, text_reply

QUESTION = "比较茅台和五粮液近五年的 ROE"
PLAN = [{"id": "1", "text": "查两家 ROE", "status": "in_progress"}]


def rounds(n, parallel=1, filler=400, reminders=False, start=0):
    """n 轮工具调用：assistant（带思考内容与 parallel 个调用）+ 对应的 tool 消息。"""
    messages = []
    for r in range(start, start + n):
        calls = [
            {"id": f"c{r}_{k}", "type": "function",
             "function": {"name": "query_financials", "arguments": f'{{"round": {r}}}'}}
            for k in range(parallel)
        ]  # fmt: skip
        messages.append(
            {"role": "assistant", "content": None, "tool_calls": calls, "reasoning_content": "思考"}
        )
        for k in range(parallel):
            data = {"artifact_id": f"a_{r:04x}{k:04x}", "pad": "x" * filler}
            content = json.dumps({"ok": True, "data": data})
            messages.append({"role": "tool", "tool_call_id": f"c{r}_{k}", "content": content})
        if reminders and r % 3 == 2:
            messages.append({"role": "user", "content": "<reminder>请先更新计划</reminder>"})
    return messages


def make_session(messages, budget=2_000):
    return Session(id="s1", profile="t", messages=messages, plan=[dict(i) for i in PLAN],
                   budget=Budget(context_budget_tokens=budget))  # fmt: skip


def test_estimate_uses_last_usage_as_baseline():
    messages = [{"role": "user", "content": QUESTION}, *rounds(2)]
    session = make_session(messages)

    full = estimate_tokens(session, prefix_chars=1000)
    session.context_baseline = (5000, len(messages) - 1)
    based = estimate_tokens(session, prefix_chars=1000)

    assert full == int((1000 + message_chars(messages)) * TOKENS_PER_CHAR)
    assert based == 5000 + int(message_chars(messages[-1:]) * TOKENS_PER_CHAR)
    session.context_baseline = (5000, len(messages) + 3)  # 基准比当前历史还长（压缩过）→ 不用
    assert estimate_tokens(session, prefix_chars=1000) == full


def test_below_threshold_nothing_changes():
    session = make_session([{"role": "user", "content": QUESTION}, *rounds(8)], budget=100_000)
    sink = ListSink()

    assert ContextManager(events=sink).prepare(session, prefix_chars=0) is False
    assert len(session.messages) == 17 and sink.events == []


@pytest.mark.parametrize("parallel", [1, 2, 3])
@pytest.mark.parametrize("n", [5, 8, 13])
@pytest.mark.parametrize("reminders", [False, True])
def test_compacted_history_is_always_valid(parallel, n, reminders):
    session = make_session(
        [{"role": "user", "content": QUESTION}, *rounds(n, parallel, reminders=reminders)],
        budget=500,
    )

    compacted = ContextManager().prepare(session, prefix_chars=0)

    assert compacted
    assert validate_messages(session.messages) == []
    assert session.messages[0]["content"].startswith(SUMMARY_OPEN)


def test_every_cut_point_keeps_tool_calls_paired():
    messages = [{"role": "user", "content": QUESTION}, *rounds(6, parallel=3, reminders=True)]

    for keep in range(1, len(messages)):
        cut = find_cut(messages, keep)
        if cut is not None:
            assert messages[cut]["role"] != "tool"
            assert validate_messages([{"role": "user", "content": "摘要"}, *messages[cut:]]) == []


def test_summary_pins_question_plan_and_artifacts():
    session = make_session([{"role": "user", "content": QUESTION}, *rounds(8)])
    summarizer = ScriptedModel([text_reply("已查茅台 ROE 30.2%。")])

    ContextManager(summarizer=summarizer).prepare(session, prefix_chars=0)

    summary = session.messages[0]["content"]
    assert QUESTION in summary and "查两家 ROE" in summary and "已查茅台 ROE 30.2%。" in summary
    assert "a_00000000" in summary and "a_00040000" in summary  # 被摘要的轮次的产物
    request = summarizer.requests[0]
    assert request["tools"] == [] and "思考" not in request["messages"][0]["content"]


def test_summarizer_usage_counts_toward_session_budget():
    session = make_session([{"role": "user", "content": QUESTION}, *rounds(8)])

    ContextManager(summarizer=ScriptedModel([text_reply("概括")])).prepare(session, 0)

    assert session.usage.prompt_tokens == 100 and session.budget.used_tokens == 110


@pytest.mark.parametrize("summarizer", [None, ScriptedModel([ModelError("503")])])
def test_without_model_summary_falls_back_to_call_list(summarizer):
    session = make_session([{"role": "user", "content": QUESTION}, *rounds(8)])

    assert ContextManager(summarizer=summarizer).prepare(session, prefix_chars=0)

    summary = session.messages[0]["content"]
    assert "未经模型概括" in summary and '{"round": 0}' in summary and QUESTION in summary


def test_repeated_compaction_carries_questions_and_artifacts_forward():
    follow_up = "追问：五粮液呢？"
    messages = [{"role": "user", "content": QUESTION}, *rounds(4)]
    messages += [{"role": "user", "content": follow_up}, *rounds(2, start=4)]
    messages.append({"role": "assistant", "content": "先看到这里"})
    session = make_session(messages)
    manager = ContextManager()

    assert manager.prepare(session, prefix_chars=0)
    merged = session.messages[0]["content"]  # 切点正好是追问：摘要并进这条，不产生相邻 user
    assert merged.startswith(SUMMARY_OPEN) and merged.endswith(follow_up)
    assert session.messages[1]["role"] == "assistant"

    session.messages += rounds(8, start=6)
    assert manager.prepare(session, prefix_chars=0)
    summary = session.messages[0]["content"]
    assert QUESTION in summary and follow_up in summary
    assert "a_00000000" in summary and session.compactions == 2


def test_short_history_is_not_compacted():
    session = make_session([{"role": "user", "content": QUESTION}, *rounds(1, filler=20_000)])

    assert ContextManager().prepare(session, prefix_chars=0) is False


def test_invalid_result_is_abandoned_and_history_kept():
    messages = [{"role": "user", "content": QUESTION}, *rounds(8)]
    messages[-1]["tool_call_id"] = "不存在的调用"
    session, sink = make_session(messages), ListSink()
    original = [dict(m) for m in messages]

    assert ContextManager(events=sink).prepare(session, prefix_chars=0) is False
    assert session.messages == original
    assert sink.events[-1].type == "compaction" and sink.events[-1].payload["ok"] is False


def test_validate_messages_catches_broken_sequences():
    user = {"role": "user", "content": "问"}
    two_calls = {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, {"id": "b"}]}
    tool_a = {"role": "tool", "tool_call_id": "a", "content": "{}"}
    tool_b = {"role": "tool", "tool_call_id": "b", "content": "{}"}

    assert validate_messages([user, two_calls, tool_a, tool_b]) == []
    assert validate_messages([user, two_calls, tool_a, user])  # 拆开了一对
    assert validate_messages([user, tool_a])  # 孤立的 tool 消息
    assert validate_messages([two_calls, tool_a, tool_b])  # 不以 user 开头
    assert validate_messages([user, two_calls, tool_a])  # 末尾悬空


def test_loop_compacts_before_calling_model():
    history = [{"role": "user", "content": QUESTION}, *rounds(6, filler=2_000)]
    history.append({"role": "assistant", "content": "上一个问题的回答"})
    session, sink = make_session(history), ListSink()
    model = ScriptedModel([text_reply("概括"), text_reply("最终回答")])
    registry = Registry()
    agent = Agent(model=model, registry=registry, dispatcher=Dispatcher(registry=registry),
                  system_prompt="你是助手", events=sink,
                  context=ContextManager(summarizer=model, events=sink))  # fmt: skip

    result = agent.run(session, "新问题")

    main_request = model.requests[1]["messages"]
    assert result.answer == "最终回答" and main_request[0]["content"].startswith(SUMMARY_OPEN)
    assert validate_messages(main_request) == [] and main_request[-1]["content"] == "新问题"
    assert sink.types().index("compaction") < sink.types().index("model_request")
    assert session.context_baseline == (100, len(main_request))
