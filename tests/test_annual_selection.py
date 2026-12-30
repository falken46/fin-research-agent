"""用独立字段和两步链检查财务收尾，包括缺证、舍入和重启。"""

import json
from decimal import Decimal

import pytest

from domain.annual_selection import _row, close_selection, parse_selection
from harness.contracts import ToolResult
from harness.hooks import HookOutcome, HookRegistry
from harness.progress import LoopProgress
from harness.session import Session, SessionStore
from tests.fakes import call_reply
from tests.test_loop import build
from tests.test_parallel_subagents import Interrupted

QUESTION = (
    "使用 spawn_subagent 拆分甲（900011）与乙（900022）的年报，只用 query_financials。"
    "1. 查2020—2022年净利润(net_income)，取最高的年份A。"
    "2. 查A和A+1年毛利率(gross_margin)，分别为left、right，原单位%，保留两位小数。"
    "并列取较早。higher为两家公司各自right中较高者的六位代码。"
    '输出JSON {"rows":[{"code":"六位代码","A":年份,"left":数值,"right":数值}],'
    '"unit":"%","higher":"六位代码"}。'
)


def record(child, metric, code, year, nums):
    args = {
        "codes": [code],
        "start_year": year,
        "end_year": year + len(nums) - 1,
        "metrics": [metric],
    }
    child.append_assistant(call_reply(("query_financials", json.dumps(args))))
    rows = [
        {"code": code, "report_date": f"{year + i}-12-31", metric: n} for i, n in enumerate(nums)
    ]
    fields = {metric: {"unit": "percent" if metric == "gross_margin" else "CNY"}}
    child.append_tool("call_0", ToolResult.success({"rows": rows[::-1], "fields": fields}))


def fixture(code="900011", value=11.995):
    s = Session(id="session-sub1", profile="test", parent_id="session")
    s.append_user(f"查{code}年度数据")
    record(s, "net_income", code, 2020, [1, 8, 8])
    record(s, "gross_margin", code, 2021, [-1.225, value])
    return s


def test_year_tie_earliest_and_half_up_for_both_signs():
    spec = parse_selection(QUESTION)
    code, row, unrounded = _row(spec, fixture().messages)
    assert code == "900011" and unrounded == Decimal("11.995")
    assert row == '{"code":"900011","A":2021,"left":-1.23,"right":12.00}'


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("并列取较早", "并列取较晚"),
        ("年报", "季报"),
        ("A+1", "A+2"),
        ("900022", "900011"),
        ("right中较高者", "right中较低者"),
        ("取最高", "同比增长最高"),
        ('"unit":"%"', '"unit":"元"'),
        ('"right":数值', '"right":"数值","other":数值'),
    ],
)
def test_no_guess_for_unsupported_requests(old, new):
    assert parse_selection(QUESTION.replace(old, new)) is None


@pytest.mark.parametrize(
    "defect",
    [
        "code",
        "date",
        "unit",
        "missing",
        "conflict",
        "duplicated",
        "wrong_period",
        "reordered",
        "not_applicable",
        "nan",
        "boolean",
        "string",
        "truncated",
        "id",
        "extra_tool",
        "unsuccessful",
    ],
)
def test_never_complete_from_bad_rows_or_requests(defect):
    c = fixture()
    parent = Session("session", "test")
    parent.append_user(QUESTION)
    parent.subagents_spawned = 2
    msg = c.messages[-1]
    payload = json.loads(msg["content"])
    data = payload["data"]
    row = data["rows"][0]
    if defect == "code":
        row["code"] = "900022"
    if defect == "date":
        row["report_date"] = "2022-09-30"
    if defect == "unit":
        data["fields"]["gross_margin"]["unit"] = "CNY"
    if defect == "missing":
        data["rows"].pop()
    if defect == "conflict":
        data["rows"].append({**row, "gross_margin": 0})
    if defect == "duplicated":
        data["rows"].append(row)
    if defect == "wrong_period":
        row["report_date"] = "2024-12-31"
    if defect == "reordered":
        c.messages[1], c.messages[3] = c.messages[3], c.messages[1]
    if defect == "not_applicable":
        data["not_applicable"] = ["900011"]
    if defect == "nan":
        row["gross_margin"] = float("nan")
    if defect == "boolean":
        row["gross_margin"] = True
    if defect == "string":
        row["gross_margin"] = "12"
    if defect == "truncated":
        data["truncated"] = True
    if defect == "id":
        msg["tool_call_id"] = "orphan"
    if defect == "extra_tool":
        c.messages[1]["tool_calls"] *= 2
    if defect == "unsuccessful":
        payload["ok"] = False
    msg["content"] = json.dumps(payload)
    assert close_selection(c, parent, None) is None


@pytest.mark.parametrize("cut", ["tools_done", "output_check", "output_ready"])
def test_local_closing_reuses_saved_tool_and_rechecks_output(tmp_path, monkeypatch, cut):
    a, s, m, events = build([call_reply(("ping", "{}"))])
    a.store = SessionStore(tmp_path / "session.db")
    a.evidence_close = lambda *args: "local"
    seen = []

    def checked(answer, session):
        seen.append(answer)
        return HookOutcome(replacement="verified")

    a.hooks = HookRegistry()
    a.hooks.before_output.append(checked)
    original = LoopProgress.save

    def stop(progress, phase, **kwargs):
        original(progress, phase, **kwargs)
        if phase == cut:
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(LoopProgress, "save", stop)
        with pytest.raises(Interrupted):
            a.run(s, "local task")
    result = a.resume(s.id)
    assert a.resume(s.id) == result and result.answer == "verified"
    assert len(m.requests) == 1 and seen == ["local"]
    assert events.types().count("tool_finished") == 1
    assert events.types().count("model_response") == 1


@pytest.mark.parametrize(
    "defect", ["none", "different_summary", "tie", "wrong_parent", "altered", "missing"]
)
def test_real_rows_required_after_summary_and_after_hooks(defect):
    from types import SimpleNamespace

    from domain.annual_selection import verify_selection

    spec = parse_selection(QUESTION)
    parent = Session("session", "test")
    parent.append_user(QUESTION)
    parent.subagents_spawned = 2
    children = {}
    calls = []
    results = []
    for i, code in enumerate(spec.codes, 1):
        # 两家最终均显示 12.00，只有原值能区分。
        c = fixture(code, 11.995 if i == 1 or defect == "tie" else 12.001)
        c.id = f"session-sub{i}"
        calls.append(("spawn_subagent", json.dumps({"task": c.messages[0]["content"]})))
        row = close_selection(c, parent, None)
        c.messages.append({"role": "assistant", "content": row})
        c.stop_reason = "completed"
        c.execution = SimpleNamespace(final_answer=row, unresolved=())
        if defect == "wrong_parent":
            c.parent_id = "other"
        if defect != "missing":
            children[c.id] = c
        summary = "incorrect" if defect == "different_summary" else row
        results.append(ToolResult.success({"session_id": c.id, "summary": summary}))
    parent.append_assistant(call_reply(*calls))
    for i, result in enumerate(results):
        parent.append_tool(f"call_{i}", result)
    store = SimpleNamespace(load=children.__getitem__)
    answer = close_selection(parent, None, store)
    if defect in ("none", "altered"):
        assert json.loads(answer)["higher"] == "900022"
        assert answer.count('"right":12.00') == 2
    else:
        assert answer is None
    parent.messages.append({"role": "assistant", "content": answer})
    candidate = (
        (answer or '{"rows":[]}').replace("12.00", "12.0")
        if defect == "altered"
        else (answer or '{"rows":[]}')
    )
    assert verify_selection(candidate, parent, store) == (defect == "none")


def test_unverifiable_model_response_cannot_claim_success(tmp_path):
    from domain.annual_selection import verify_selection
    from tests.fakes import text_reply

    a, s, _, events = build([text_reply('{"rows":[{"code":"900011","left":999.99}]}')])
    a.verify_delivery = verify_selection
    a.store = SessionStore(tmp_path / "session.db")
    assert a.run(s, QUESTION).stop_reason == "output_blocked"
    assert "final_answer" not in events.types()


def test_repeated_step_numbers_are_ambiguous():
    assert parse_selection(QUESTION.replace("2. 查", "1. 查")) is None
