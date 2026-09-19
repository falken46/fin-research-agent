"""检查点框架。具体检查函数见 domain/guards.py。"""

from harness.contracts import ToolCall, ToolResult
from harness.dispatcher import Dispatcher
from harness.hooks import HookOutcome, HookRegistry
from harness.loop import Agent
from harness.session import Session
from harness.tools import NoArgs, Registry
from tests.fakes import ListSink, ScriptedModel, text_reply


def build_dispatcher(hooks):
    registry, calls = Registry(), []

    @registry.tool(name="ping", description="", args=NoArgs, risk="read")
    def ping(args, ctx):
        calls.append("ping")
        return ToolResult.success({"value": 1})

    sink = ListSink()
    session = Session(id="s", profile="t", enabled_tools=frozenset({"ping"}))
    return Dispatcher(registry=registry, events=sink, hooks=hooks), session, calls, sink


def ping(dispatcher, session):
    return dispatcher.execute(ToolCall(id="c", name="ping", arguments="{}"), session)


def test_before_tool_block_prevents_execution():
    hooks = HookRegistry(before_tool=[lambda call, s: HookOutcome("block", "测试拦截")])
    dispatcher, session, calls, sink = build_dispatcher(hooks)

    result = ping(dispatcher, session)

    assert result.error.code == "blocked_by_hook" and result.error.message == "测试拦截"
    assert calls == [] and "hook_result" in sink.types()


def test_after_tool_can_rewrite_result():
    rewrite = lambda call, result, s: ToolResult.success({"value": result.data["value"] + 1})  # noqa: E731
    dispatcher, session, calls, _ = build_dispatcher(HookRegistry(after_tool=[rewrite]))

    assert ping(dispatcher, session).data == {"value": 2} and calls == ["ping"]


def test_hook_errors_fail_closed():
    def broken(*args):
        raise RuntimeError("检查器坏了")

    before, s1, calls1, _ = build_dispatcher(HookRegistry(before_tool=[broken]))
    after, s2, _, _ = build_dispatcher(HookRegistry(after_tool=[broken]))

    assert ping(before, s1).error.code == "blocked_by_hook" and calls1 == []
    assert ping(after, s2).error.code == "tool_error"  # 原结果不交出


def build_agent(replies, before_output):
    model, sink = ScriptedModel(replies), ListSink()
    registry = Registry()
    agent = Agent(
        model=model,
        registry=registry,
        dispatcher=Dispatcher(registry=registry),
        system_prompt="s",
        events=sink,
        hooks=HookRegistry(before_output=before_output),
    )
    return agent, Session(id="s", profile="t"), model, sink


def test_revise_asks_model_once_then_accepts():
    verdicts = iter([HookOutcome("revise", "去掉承诺用语"), HookOutcome("revise", "仍有问题")])
    agent, session, model, _ = build_agent(
        [text_reply("稳赚"), text_reply("修改后")], [lambda answer, s: next(verdicts)]
    )

    result = agent.run(session, "q")

    assert result.answer == "修改后" and session.output_revisions == 1
    assert "去掉承诺用语" in model.requests[1]["messages"][-1]["content"]


def test_replacement_is_used_as_final_answer_and_chained():
    add_note = lambda answer, s: HookOutcome(replacement=answer + "（风险提示）")  # noqa: E731
    agent, session, _, _ = build_agent([text_reply("结论")], [add_note, add_note])

    assert agent.run(session, "q").answer == "结论（风险提示）（风险提示）"


def test_block_or_broken_check_withholds_answer():
    def broken(answer, s):
        raise RuntimeError("检查器坏了")

    blocked, s1, _, _ = build_agent([text_reply("x")], [lambda a, s: HookOutcome("block")])
    failed, s2, _, _ = build_agent([text_reply("x")], [broken])

    for agent, session in ((blocked, s1), (failed, s2)):
        result = agent.run(session, "q")
        assert result.stop_reason == "output_blocked" and not result.succeeded
