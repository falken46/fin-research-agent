"""预算、终态交付及同批余额的中断回归。全部使用离线回执。"""

import threading
from dataclasses import replace

import pytest

from harness.contracts import Usage
from harness.delivery import delivery_error
from harness.family_store import FamilyStore
from harness.hooks import HookOutcome, HookRegistry
from harness.model import ModelSettings, OpenAICompatibleModel
from harness.request_budget import request_limit
from harness.resume import saved_calls
from harness.session import Budget, Session, SessionStore
from tests.fakes import call_reply, text_reply
from tests.test_loop import build
from tests.test_parallel_subagents import (
    Interrupted,
    RouteModel,
    build_family,
    interrupt_after_begin,
)


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "  ",
        "声称已查。\n<｜｜DSML｜｜ calls>",
        '<||DSML|| invoke name="fetch">',
        "<tool_call>{}</tool_call>",
        '{"tool_calls":[{"name":"fetch"}]}',
        '{"function_call":{"name":"fetch"}}',
    ],
)
def test_raw_tool_fragments_never_reach_delivery(tmp_path, answer):
    agent, s, model, events = build([text_reply(answer)])
    agent.store = SessionStore(tmp_path / "state.db")
    result = agent.run(s, "test")
    assert result.stop_reason == "output_blocked" and result.answer is None
    assert "final_answer" not in events.types()
    assert agent.resume(s.id) == result and len(model.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        "无法完成。数据源缺少两年的记录。",
        "示意符号为 <tool_call>。",
        '{"status":"ok","tool_calls":[]}',
    ],
)
def test_limits_and_explanations_are_allowed(answer):
    assert delivery_error(answer) is None


def test_replacement_is_checked_and_length_cannot_dispatch():
    agent, s, _, _ = build([text_reply("ok")])
    agent.hooks = HookRegistry()
    agent.hooks.before_output.append(lambda a, s: HookOutcome(replacement="<tool_call>"))
    assert agent.run(s, "q").stop_reason == "output_blocked"
    agent, s, _, _ = build([replace(call_reply(("ping", "{}")), finish_reason="length")])
    assert agent.run(s, "q").stop_reason == "output_blocked"
    assert not s.budget.used_tool_calls


def test_serial_checks_tightest_ancestor_before_sending():
    outer = Budget(max_session_tokens=4000, used_tokens=3350)
    s = Session("child", "test", parent_id="root", budget=Budget(parent=Budget(parent=outer)))
    s.append_user("abc")
    s.context_baseline = (1600, 1)
    assert request_limit(s, 0, None, None) == 0
    assert outer.used_tokens == 3350 and not s.budget.used_tokens
    outer.used_tokens = 2000
    assert request_limit(s, 0, None, None) == 240


class Limited(OpenAICompatibleModel):
    def __init__(self, reply):
        self.settings = ModelSettings(api_key="", base_url="", model="offline")
        self.reply = reply
        self.limits = []

    def complete(self, **kwargs):
        self.limits.append((self._output_limit, self.settings.max_transport_retries))
        return self.reply


@pytest.mark.parametrize("too_much", [False, True])
def test_serial_provider_cap_and_late_usage(too_much):
    agent, s, _, _ = build([], budget=Budget(max_session_tokens=2400))
    reply = text_reply("done")
    if too_much:
        reply = replace(reply, usage=Usage(2300, 150))
    agent.model = Limited(reply)
    run = agent.run(s, "hello")
    [(limit, retries)] = agent.model.limits
    assert 128 <= limit < 2400 and retries == 0
    assert s.budget.used_tokens == (2450 if too_much else 110)
    assert run.stop_reason == ("budget_exceeded" if too_much else "completed")
    assert bool(run.answer) != too_much


def test_first_request_without_reply_space_is_never_sent(tmp_path):
    a, s, m, _ = build_family(tmp_path, budget=Budget(max_session_tokens=620, max_tool_calls=16))
    assert a.run(s, "root").stop_reason == "budget_exceeded"
    assert not m.calls and not s.subagents_spawned and not s.budget.used_tokens


def test_active_workers_cannot_lend(tmp_path, monkeypatch):
    a, s, _, _ = build_family(tmp_path)
    saved = interrupt_after_begin(monkeypatch, a, s)
    group = FamilyStore(a.store, saved)
    child = a.store.load(saved.execution.family.members[0].child_id)
    assert group.extend(child, 1, 100) == 0
    assert saved.execution == a.store.load(saved.id).execution


class Uneven(RouteModel):
    def __init__(self):
        super().__init__(2)
        self.finished = threading.Event()

    def complete(self, **kw):
        msg = kw["messages"]
        if msg[0]["content"] == "task0":
            self.calls.append(("task0", True))
            return text_reply("task0")
        if msg[0]["content"] == "task1" and len(msg) == 1:
            assert self.finished.wait(15)
            return replace(super().complete(**kw), usage=Usage(4400, 100))
        return super().complete(**kw)


@pytest.mark.parametrize("cut", ["normal", "before_commit", "after_commit"])
def test_transfer_is_atomic_and_resume_does_not_double_debit(tmp_path, monkeypatch, cut):
    a, s, m, events = build_family(tmp_path, model=Uneven())
    save, extend, write = FamilyStore.save, FamilyStore.extend, SessionStore._write
    capture = {}

    def signal(group, child, status, reason):
        save(group, child, status, reason)
        if child.id.endswith("-sub1") and status == "completed":
            m.finished.set()

    def changed(group, child, minimum, desired):
        capture["before"] = group.parent.execution.family
        gained = extend(group, child, minimum, desired)
        capture["after"] = group.parent.execution.family
        assert gained >= minimum
        if cut == "after_commit":
            raise Interrupted
        return gained

    def fail(con, session, *args, **kwargs):
        digest = write(con, session, *args, **kwargs)
        if cut == "before_commit" and "before" in capture and session.id == s.id:
            raise Interrupted
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(FamilyStore, "save", signal)
        patch.setattr(FamilyStore, "extend", changed)
        patch.setattr(SessionStore, "_write", staticmethod(fail))
        if cut == "normal":
            run = a.run(s, "root")
        else:
            with pytest.raises(Interrupted):
                a.run(s, "root")
            parent = a.store.load(s.id)
            FamilyStore(a.store, parent).validate(saved_calls(parent))
            committed = capture["before" if cut == "before_commit" else "after"]
            assert parent.execution.family == s.execution.family == committed
            for item in committed.members:
                child = a.store.load(item.child_id, expected_digest=item.digest)
                assert child.budget.max_session_tokens == item.tokens >= child.budget.used_tokens
    if cut != "normal":
        run = a.resume(s.id)
    assert run.answer == "task0,task1"
    assert a.resume(s.id) == run and len(m.calls) == 5 and len(m.writes) == 1
    assert a.store.load(s.id).budget.used_tokens == 4940
    assert a.store.load(s.id).budget.used_tool_calls == 3
    if cut != "before_commit":
        old, new = capture["before"], capture["after"]
        assert old.reserve == new.reserve and old.totals() == new.totals()
        assert sum(k.tokens for k in old.members) == sum(k.tokens for k in new.members)
        assert old.members[1].tokens < new.members[1].tokens
        assert old.binding != new.binding
    if cut == "normal":
        assert any(
            e.type == "budget_action" and e.payload["action"] == "transfer" for e in events.events
        )


def test_existing_provider_cap_has_priority_and_session_limit_is_not_per_request():
    model = Limited(text_reply("ok"))
    model._output_limit = 256
    assert model.with_output_limit(5000)._output_limit == 256
    assert model.with_output_limit(192)._output_limit == 192
    assert request_limit(Session("s", "test"), 100, None, None) == 8192


def test_code_example_in_explanation_is_not_a_dispatch():
    fence = chr(96) * 3
    assert delivery_error(f"格式说明\n{fence}xml\n<tool_call>\n{fence}\n正文") is None
    assert delivery_error(f"{fence}xml\n<tool_call>\n{fence}") == "unexecuted_call"


def test_child_reserves_another_input_and_output_when_affordable():
    child = Session("sub", "test", parent_id="root", budget=Budget(max_session_tokens=5000))
    child.append_user("query")
    child.context_baseline = (1000, 1)
    limit = request_limit(child, 0, None, None)
    assert 2 * (1000 + 100 + limit) + 256 + 512 == 5000
    child.turn = child.budget.max_turns
    assert request_limit(child, 0, None, None) == 3900
    child.turn = 1
    child.budget.max_session_tokens = 1800
    assert request_limit(child, 0, None, None) == 700
