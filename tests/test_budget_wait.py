"""用本地回执复现余额差十个 token、请求在途与恢复窗口。"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from harness import request_budget
from harness.checkpoint import CheckpointError
from harness.contracts import Usage
from harness.family_store import FamilyStore, HaltBatch
from harness.request_budget import request_limit
from harness.request_view import StepRequest
from harness.resume import saved_calls
from harness.session import Budget
from tests.fakes import ListSink, call_reply
from tests.test_parallel_subagents import (
    Interrupted,
    RouteModel,
    build_family,
    interrupt_after_begin,
)


def _family(path, monkeypatch):
    budget = Budget(max_session_tokens=18736, max_tool_calls=20)
    a, s, _, _ = build_family(path, budget=budget)
    saved = interrupt_after_begin(monkeypatch, a, s)
    group = FamilyStore(a.store, saved)
    left, right = [a.store.load(m.child_id) for m in saved.execution.family.members]
    assert left.budget.max_session_tokens == right.budget.max_session_tokens == 7450
    return a, group, left, right


def _commit(group, child, phase, tokens, unresolved=()):
    child.turn = 1
    child.usage = Usage(tokens, 0)
    child.budget.used_tokens = tokens
    child.execution = child.execution.model_copy(
        update=dict(
            turn=1,
            phase=phase,
            unresolved=unresolved,
            final_answer="ok" if phase == "completed" else None,
        )
    )
    reason = {"completed": "completed", "stopped": "budget_exceeded"}.get(phase)
    group.save(child, phase if reason else "running", reason)


def _gate(group, child, sink, enabled=True):
    return request_limit(child, 0, group, sink, view_tokens=1091, wait_for_sibling=enabled)


def _actions(sink, action):
    return [
        e.payload
        for e in sink.events
        if e.type == "budget_action" and e.payload["action"] == action
    ]


def _wait_signal(group, monkeypatch):
    entered = threading.Event()
    wait = group._changed.wait

    def observed(timeout):
        entered.set()
        return wait(timeout)

    monkeypatch.setattr(group._changed, "wait", observed)
    return entered


@pytest.mark.parametrize("phase", ["ready", "stopped", "revising"])
def test_inactive_peer_does_not_trigger_wait(tmp_path, monkeypatch, phase):
    _, group, left, right = _family(tmp_path, monkeypatch)
    _commit(group, left, "ready", 6131)
    if phase == "revising":
        right.execution = right.execution.model_copy(update={"revising": True})
    _commit(group, right, phase, 6111)
    entered = _wait_signal(group, monkeypatch)
    sink = ListSink()
    assert _gate(group, left, sink) == 0
    assert not entered.is_set() and not _actions(sink, "sibling_wait")
    assert _actions(sink, "stop_before_request")[0]["remaining"] == 1319


def test_two_short_peers_never_wait_on_each_other(tmp_path, monkeypatch):
    _, group, left, right = _family(tmp_path, monkeypatch)
    for c in (left, right):
        _commit(group, c, "ready", 6131)
    entered = _wait_signal(group, monkeypatch)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_gate, group, c, ListSink()) for c in (left, right)]
        assert [f.result(timeout=5) for f in futures] == [0, 0]
    assert not entered.is_set()


def test_peer_without_even_the_minimum_never_triggers_wait(tmp_path, monkeypatch):
    _, group, left, right = _family(tmp_path, monkeypatch)
    _commit(group, left, "ready", 6131)
    _commit(group, right, "model_pending", 7441)
    entered = _wait_signal(group, monkeypatch)
    assert _gate(group, left, None) == 0
    assert not entered.is_set()


def test_two_waiters_cannot_spend_the_same_balance(tmp_path, monkeypatch):
    budget = Budget(max_session_tokens=28049, max_tool_calls=20)
    a, s, _, _ = build_family(tmp_path, n=3, width=3, budget=budget)
    saved = interrupt_after_begin(monkeypatch, a, s)
    group = FamilyStore(a.store, saved)
    c1, c2, donor = [a.store.load(m.child_id) for m in saved.execution.family.members]
    for child in (c1, c2):
        _commit(group, child, "ready", child.budget.max_session_tokens - 1319)
    _commit(group, donor, "model_pending", 6111)
    entered = set()
    ready = threading.Event()
    wait = group._changed.wait

    def observed(timeout):
        entered.add(threading.get_ident())
        if len(entered) == 2:
            ready.set()
        return wait(timeout)

    monkeypatch.setattr(group._changed, "wait", observed)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_gate, group, c, ListSink()) for c in (c1, c2)]
        assert ready.wait(5)
        _commit(group, donor, "completed", donor.budget.max_session_tokens - 115)
        assert sorted(f.result(timeout=5) for f in futures) == [0, 233]
    parent = a.store.load(s.id)
    FamilyStore(a.store, parent).validate(saved_calls(parent))
    member = parent.execution.family.members[2]
    assert member.tokens == member.used_tokens


@pytest.mark.parametrize(
    ("phase", "used", "expected"),
    [
        ("completed", 7335, 233),
        ("completed", 7440, 128),
        ("completed", 7441, 0),
        ("stopped", 7335, 0),
        ("ready", 7335, 0),
    ],
)
def test_wait_releases_lock_and_rechecks_committed_balance(
    tmp_path, monkeypatch, phase, used, expected
):
    a, group, left, right = _family(tmp_path, monkeypatch)
    _commit(group, left, "ready", 6131)
    _commit(group, right, "model_pending", 6111)
    before = group.parent.execution.family
    sink = ListSink()
    entered = _wait_signal(group, monkeypatch)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(_gate, group, left, sink)
        assert entered.wait(5)
        assert left.budget.max_session_tokens == 7450
        assert group.parent.execution.family == before
        _commit(group, right, phase, used)
        assert result.result(timeout=5) == expected
    [wait] = _actions(sink, "sibling_wait")
    assert wait["minimum"] == 10 and wait["remaining"] == 1319
    assert wait["gained"] == (7450 - used if expected else 0)
    assert wait["outcome"] == ("settled" if expected else "insufficient")
    assert len(_actions(sink, "transfer")) == bool(expected)
    parent = a.store.load(group.parent.id)
    FamilyStore(a.store, parent).validate(saved_calls(parent))
    after = parent.execution.family
    assert sum(m.tokens for m in after.members) == 14900
    assert after.reserve == before.reserve == 3726
    assert parent.budget.used_tokens == 110 + 6131 + used
    assert after.members[0].tokens == 7450 + wait["gained"]
    assert after.members[1].tokens == 7450 - wait["gained"]
    assert [m.tools for m in after.members] == [9, 8]


@pytest.mark.parametrize("unsafe", ["unknown", "overspend", "cancel"])
def test_unconfirmed_or_cancelled_wakes_without_transfer(tmp_path, monkeypatch, unsafe):
    _, group, left, right = _family(tmp_path, monkeypatch)
    _commit(group, left, "ready", 6131)
    _commit(group, right, "model_pending", 6111)
    entered = _wait_signal(group, monkeypatch)
    sink = ListSink()
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(_gate, group, left, sink)
        assert entered.wait(5)
        if unsafe == "cancel":
            group.halt()
        elif unsafe == "overspend":
            _commit(group, right, "stopped", 7451)
        else:
            _commit(group, right, "stopped", 6111, ("model:1",))
        with pytest.raises(HaltBatch):
            f.result(timeout=5)
    assert left.budget.max_session_tokens == 7450 and not sink.events


def test_timeout_default_off_and_stale_pending_are_not_spendable(tmp_path, monkeypatch):
    a, group, left, right = _family(tmp_path, monkeypatch)
    _commit(group, left, "ready", 6131)
    _commit(group, right, "model_pending", 6111)
    monkeypatch.setattr(request_budget, "SIBLING_WAIT_SECONDS", 0.01)
    sink = ListSink()
    assert _gate(group, left, sink, False) == 0
    assert not _actions(sink, "sibling_wait")
    assert _gate(group, left, sink) == 0
    [wait] = _actions(sink, "sibling_wait")
    assert wait["outcome"] == "timeout" and wait["gained"] == 0
    saved = a.store.load(group.parent.id)
    restarted = FamilyStore(a.store, saved)
    assert _gate(restarted, left, sink) == 0
    assert len(_actions(sink, "sibling_wait")) == 1
    assert a.resume(saved.id).stop_reason == "needs_review"
    assert a.store.load(group.parent.id).execution == saved.execution


def test_foreign_child_and_budget_drift_rejected(tmp_path, monkeypatch):
    _, group, left, right = _family(tmp_path, monkeypatch)
    _commit(group, left, "ready", 6131)
    _commit(group, right, "model_pending", 6111)
    with pytest.raises(CheckpointError):
        _gate(group, replace(left, parent_id="foreign"), None)
    left.budget.used_tokens += 1
    with pytest.raises(CheckpointError):
        _gate(group, left, None)


class _TwoReaders(RouteModel):
    """前五步累计 6131 和 6111，第六步模拟同一时点一方已在途。"""

    def __init__(self):
        super().__init__(2)
        self.pending = threading.Event()
        self.release = threading.Event()
        self.sent = []

    def complete(self, **kw):
        name = kw["messages"][0]["content"]
        if name == "root":
            return super().complete(**kw)
        self.sent.append(name)
        if name == "task0-5":
            assert self.pending.wait(10)
        if name == "task1-6":
            self.pending.set()
            assert self.release.wait(10)
        n = (135 if name.startswith("task0-") else 131) + int(name.endswith("-5"))
        if name.endswith("-6"):
            n = 133
        return replace(call_reply(("observe", "{}")), usage=Usage(1091, n))


def _plan(s, parent):
    return StepRequest(f"{s.messages[0]['content']}-{s.turn}", "observe", {})


def _close(s, parent, store):
    if parent and s.budget.used_tool_calls == 6:
        return s.messages[0]["content"]
    return None


@pytest.mark.parametrize(
    ("guided", "retry", "turns"),
    [(False, False, 10), (False, True, 10), (True, False, 10), (True, True, 11)],
)
def test_retry_turn_matches_after_reopen(tmp_path, monkeypatch, guided, retry, turns):
    a, s, m, _ = build_family(tmp_path)
    a.retry_mixed_step = retry
    a.step_request = (lambda child, parent: None) if guided else None
    parent = interrupt_after_begin(monkeypatch, a, s)
    for member in parent.execution.family.members:
        assert a.store.load(member.child_id).budget.max_turns == turns
    resumed = a.resume(parent.id)
    assert resumed.answer == "task0,task1"
    assert a.resume(parent.id) == resumed and len(m.calls) == 6


@pytest.mark.parametrize("cut", ["normal", "after_transfer"])
def test_real_threads_release_once_and_resume_without_resending(tmp_path, monkeypatch, cut):
    budget = Budget(max_session_tokens=18736, max_tool_calls=20)
    a, s, m, sink = build_family(tmp_path, budget=budget, model=_TwoReaders())
    a.step_request, a.evidence_close, a.wait_for_sibling = _plan, _close, True
    wait = FamilyStore.wait_for_settlement
    extend = FamilyStore.extend

    def signal(group, child, minimum, timeout):
        with group.lock:
            m.release.set()
            return wait(group, child, minimum, timeout)

    def interrupt(group, child, minimum, desired):
        assert extend(group, child, minimum, desired) == 115
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(FamilyStore, "wait_for_settlement", signal)
        if cut == "after_transfer":
            patch.setattr(FamilyStore, "extend", interrupt)
            with pytest.raises(Interrupted):
                a.run(s, "root")
            parent = a.store.load(s.id)
            assert [c.tokens for c in parent.execution.family.members] == [7565, 7335]
            assert len(m.sent) == 11
        else:
            result = a.run(s, "root")
            [waited] = _actions(sink, "sibling_wait")
            assert waited["outcome"] == "settled" and waited["gained"] == 115
            assert len(_actions(sink, "transfer")) == 1
    if cut == "after_transfer":
        result = a.resume(s.id)
    assert result.answer == "task0,task1" and a.resume(s.id) == result
    assert len(set(m.sent)) == len(m.sent) == len(m.writes) == 12
    assert len(m.calls) == 2
    saved = a.store.load(s.id)
    assert saved.budget.used_tokens == 110 + 7355 + 7335 + 110
    assert saved.budget.used_tool_calls == 14
