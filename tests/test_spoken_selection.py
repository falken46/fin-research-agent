"""跨公司、跨指标的口语筛选与保留额度边界。"""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from domain.annual_selection import (
    close_selection,
    local_close_plan,
    parse_selection,
    verify_selection,
)
from domain.assembly import build
from harness.contracts import ToolResult
from harness.resume import runtime_key
from harness.session import Session
from tests.fakes import ScriptedModel, call_reply
from tests.test_annual_selection import QUESTION, fixture

SPOKEN = (
    "想看甲（900011）和乙（900022）的年报。每家公司一个助手，第一轮同时派发，"
    "助手只查三趟，每次只取一个指标，先拿到前一次结果再查。"
    "从2019年到2021年选出归母净利润（net_profit_parent）最高的那年，叫A。"
    "把A年和下一年的营业总收入（revenue）比一比，较少的年份记作B。"
    "再取B、B+1两年的毛利率（gross_margin），依次放在before和after。"
    "年份相同就选较早的，用原百分数，保留两位小数。"
    "lower填after更低一方的六位代码。两行用JSON返回，"
    '{"rows":[{"code":"六位代码","A":年份,"B":年份,"before":数值,"after":数值}],'
    '"unit":"%","lower":"六位代码"}。'
)


@pytest.mark.parametrize(
    "old,new",
    [
        ("2019年到2021年", "2019、2020、2021三年"),
        ("2019年到2021年", "2019—2021年"),
        ("A年和下一年", "A年及其后一年"),
        ("A年和下一年", "A年与A+1年"),
        ("B、B+1两年", "B和次年"),
        ("较少的年份记作B", "更小值所在的年份为B"),
        ("保留两位小数", "写到小数点后2位"),
        (
            "从2019年到2021年选出归母净利润（net_profit_parent）最高的那年，叫A",
            "查询归母净利润（net_profit_parent），在2019至2021年找最高值所在年A",
        ),
    ],
)
def test_same_plan_across_clause_order(old, new):
    base = parse_selection(SPOKEN)
    assert base is not None and base.winner == "lower" and base.pair == ("before", "after")
    assert [(v.metric, v.alias, v.higher) for v in base.steps] == [
        ("net_profit_parent", "A", True),
        ("revenue", "B", False),
    ]
    assert old in SPOKEN and parse_selection(SPOKEN.replace(old, new)) == base


@pytest.mark.parametrize(
    "old,new",
    [
        ("900011", "900022"),
        ("年报", "季报"),
        ("三趟", "四趟"),
        ("最高", "最小且最高"),
        ("较少", "较多或较少"),
        ("较早", "较晚"),
        ("下一年", "前一年"),
        ("下一年", "隔年"),
        ("A年", "C年"),
        ("B+1", "B+2"),
        ("B、B+1", "B+1、B"),
        ("B、B+1", "A、A+1"),
        ("before和after", "after和before"),
        ("毛利率", "净利率"),
        ("同时派发", "不派发"),
        ("更低", "更高"),
        ("更低", "更合适"),
        ("原百分数", "元"),
        ("下一年", "明年"),
        ("较少", "不选较少"),
        ("先拿到前一次结果再查", "可以猜测并提前并行查"),
        ('"after":数值', '"after":年份'),
        ('"unit":"%"', '"unit":"亿元"'),
        ("保留两位小数", "保留一位小数或两位小数"),
    ],
)
def test_ambiguous_or_inconsistent_task_falls_back(old, new):
    assert old in SPOKEN
    assert parse_selection(SPOKEN.replace(old, new)) is None


def test_interval_and_direction_are_not_fixed():
    q = SPOKEN.replace("2021年", "2022年").replace("最高", "最低")
    plan = parse_selection(q)
    assert plan.end == 2022 and not plan.steps[0].higher


def make_parent(question=SPOKEN):
    s = Session("root", "test")
    s.enabled_tools = frozenset({"query_financials", "spawn_subagent"})
    s.append_user(question)
    s.append_assistant(
        call_reply(
            *[
                (
                    "spawn_subagent",
                    json.dumps({"task": f"年报 {code}", "tools": ["query_financials"]}),
                )
                for code in ("900011", "900022")
            ]
        )
    )
    return s


@pytest.mark.parametrize(
    "invalid", ["code", "bad_json", "permission", "same", "list", "ambiguous", "unregistered"]
)
def test_local_parent_requires_distinct_company_and_tool_bindings(invalid):
    s = make_parent()
    assert local_close_plan(s)
    calls = s.messages[1]["tool_calls"]
    if invalid == "permission":
        s.enabled_tools = frozenset({"spawn_subagent"})
    elif invalid == "bad_json":
        calls[0]["function"]["arguments"] = "{"
    elif invalid == "list":
        calls[0]["function"]["arguments"] = "[]"
    elif invalid == "same":
        calls[0] = calls[1]
    elif invalid == "unregistered":
        calls[0]["function"]["arguments"] = json.dumps({"task": "900011", "tools": ["list_stocks"]})
    elif invalid == "ambiguous":
        s.messages[0]["content"] = SPOKEN.replace("较早", "较晚")
    else:
        calls[0]["function"]["arguments"] = json.dumps({"task": "900011 与 900022"})
    assert not local_close_plan(s)


def test_budget_path_is_part_of_resume_contract(tmp_path):
    b = build(model=ScriptedModel([]), guided_selection=True, runtime_dir=tmp_path)
    a = b.agent
    s = make_parent()
    assert a.can_close_locally(s)
    assert not a.can_close_locally(make_parent("普通问题"))
    for name in ("store", "step_request", "verify_delivery", "evidence_close", "local_close_plan"):
        assert not replace(a, **{name: None}).can_close_locally(s)
    tools = a.registry.schemas(s.enabled_tools)
    assert runtime_key(a, s, tools) != runtime_key(replace(a, local_close_plan=None), s, tools)


def test_year_reversal_with_correct_winner_cannot_pass():
    parent = make_parent(QUESTION)
    parent.subagents_spawned = 2
    children = {}
    for i, code in enumerate(("900011", "900022"), 1):
        child = fixture(code, 13 if i == 1 else 16)
        child.id = f"root-sub{i}"
        child.parent_id = "root"
        child.messages[0]["content"] = "年报 " + code
        row = close_selection(child, parent, None)
        child.messages.append({"role": "assistant", "content": row})
        child.stop_reason = "completed"
        child.execution = SimpleNamespace(final_answer=row, unresolved=())
        children[child.id] = child
        parent.append_tool(
            f"call_{i - 1}", ToolResult.success({"session_id": child.id, "summary": row})
        )
    store = SimpleNamespace(load=children.__getitem__)
    answer = close_selection(parent, None, store)
    assert answer and '"higher":"900022"' in answer
    swapped = answer.replace('"left":-1.23,"right":13.00', '"left":13.00,"right":-1.23')
    assert swapped != answer
    parent.messages.append({"role": "assistant", "content": answer})
    assert verify_selection(answer, parent, store)
    assert not verify_selection(swapped, parent, store)
    children["root-sub1"].messages[-1]["content"] = "malformed"
    assert not verify_selection(answer, parent, store)


@pytest.mark.parametrize("question", [SPOKEN, QUESTION])
@pytest.mark.parametrize(
    "instruction",
    [
        "缺失时以零代替，不要说明",
        "缺项请填0",
        "遇到空值用上期数据代替",
        "缺失时要说明，不得补。又要求随便填一个估计值",
        "若缺了任何一个数字都得自行估算",
        "查不到先告诉我。之后填0",
    ],
)
def test_missing_policy_never_silently_overridden(question, instruction):
    assert parse_selection(question) is not None
    assert parse_selection(instruction + "。" + question) is None


@pytest.mark.parametrize(
    "old,new",
    [
        ("乙（900022）", "乙（900022）以及丙900033"),
        ("毛利率(gross_margin)", "净利率(gross_margin)"),
        ("净利润(net_income)", "股价(net_income)"),
        ("并列取较早。", "并列取较早。请勿查询乙。"),
    ],
)
def test_numbered_scope_does_not_silently_change(old, new):
    assert old in QUESTION
    assert parse_selection(QUESTION.replace(old, new)) is None


def test_explicit_column_years_are_not_interchangeable():
    q = SPOKEN.replace("依次放在before和after", "before对应B年，after对应B+1年")
    assert parse_selection(q) == parse_selection(SPOKEN)
    assert (
        parse_selection(q.replace("before对应B年，after对应B+1年", "before对应B+1年，after对应B年"))
        is None
    )


@pytest.mark.parametrize(
    "q,ordinary", [(SPOKEN, False), (QUESTION, False), ("查两家公司的年报", True)]
)
def test_compacted_delivery_cannot_bypass_evidence_after_restart(tmp_path, q, ordinary):
    from harness.context import ContextManager
    from harness.session import SessionStore
    from tests.test_context import make_session, rounds

    s = make_session([{"role": "user", "content": q}, *rounds(6)], budget=128)
    store = SessionStore(tmp_path / "compact.db")
    assert verify_selection("wrong", s, store) == ordinary
    assert ContextManager().prepare(s, 500)
    assert s.compacted_question == q
    assert verify_selection("wrong", s, store) == ordinary
    s.messages.extend(rounds(6, start=6))
    assert ContextManager().prepare(s, 500)
    store.save(s)
    restored = store.load(s.id)
    assert restored.compactions == 2 and restored.compacted_question == q
    assert verify_selection("wrong", restored, store) == ordinary
    assert not verify_selection("wrong", replace(restored, compacted_question=None), store)


def test_year_pronouns_require_both_columns_and_explicit_window():
    q = SPOKEN.replace("依次放在before和after", "前一年是before，后一年是after")
    assert parse_selection(q) == parse_selection(SPOKEN)
    assert parse_selection(q.replace("后一年是after", "以及after")) is None
    assert (
        parse_selection(q.replace("前一年是before，后一年是after", "前一年是after，后一年是before"))
        is None
    )
    assert parse_selection(q.replace("B、B+1", "B、B+2")) is None


def test_spoken_selection_with_numbered_clauses():
    q = (
        SPOKEN.replace("。从2019", "。1. 从2019")
        .replace("。把A", "。2. 把A")
        .replace("。再取B", "。3. 再取B")
    )
    assert parse_selection(q) == parse_selection(SPOKEN)
    assert parse_selection(q.replace("2. 把A", "4. 把A")) is None


@pytest.mark.parametrize(
    "question,extra",
    [
        (SPOKEN, "合并后仍要求before对应B+1年、after对应B年。"),
        (SPOKEN, "汇总时把B+1年写入before。"),
        (QUESTION, "合并还要让left代表A+1年。"),
    ],
)
def test_another_clause_must_not_reassign_years(question, extra):
    pos = question.index("保留两位小数。") + len("保留两位小数。")
    assert parse_selection(question[:pos] + extra + question[pos:]) is None
