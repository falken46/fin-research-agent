"""长链编号与口语任务应对次数、精度使用相同判据。"""

import pytest

from domain.annual_selection import parse_selection


def question(n: int, numbered: bool, count: str, precision: str = "") -> str:
    head = (
        "甲（900011）与乙（900022）年报，同轮用 spawn_subagent 给每家一个子任务，"
        f"仅用 query_financials，每次只查一个指标，依次查询{count}次。"
    )
    aliases = "ABCDEFGHIJ"[: n - 1]
    clauses = ["查2020—2022年营业总收入(revenue)，取最高的年份A。"]
    for prev, current in zip(aliases[:-1], aliases[1:], strict=True):
        clauses.append(f"查{prev}和{prev}+1年基本每股收益(eps_basic)，取较低的年份{current}。")
    last = aliases[-1]
    clauses.append(
        f"查{last}和{last}+1年毛利率(gross_margin)，分别为start、end，原单位%，保留两位小数。"
    )
    if numbered:
        clauses = [f"{i}. {clause}" for i, clause in enumerate(clauses, 1)]
    years = "".join(f'"{alias}":年份,' for alias in aliases)
    tail = (
        f"并列取较早。higher为两家公司各自end中较高者的六位代码。{precision}"
        '输出JSON {"rows":[{"code":"六位代码",'
        + years
        + '"start":数值,"end":数值}],"unit":"%","higher":"六位代码"}。'
    )
    return head + "".join(clauses) + tail


@pytest.mark.parametrize(("size", "count"), [(2, "两"), (8, "八"), (9, "9"), (10, "十")])
@pytest.mark.parametrize("numbered", [False, True])
def test_repeated_equivalent_precision(size, count, numbered):
    plan = parse_selection(question(size, numbered, count))
    assert plan is not None and len(plan.steps) == size - 1 and plan.places == 2
    for note in ["再保留两位小数。", "四舍五入保留2位小数。", "写到小数点后二位。"]:
        assert parse_selection(question(size, numbered, str(size), note)) == plan


@pytest.mark.parametrize("numbered", [True, False])
@pytest.mark.parametrize("conflict", ["保留三位小数。", "写到小数点后1位。", "保留12位小数。"])
def test_precision_conflict_fails_closed(numbered, conflict):
    assert parse_selection(question(10, numbered, "十", conflict)) is None


@pytest.mark.parametrize("numbered", [True, False])
@pytest.mark.parametrize("count", ["八", "9", "0", "11", "十一", "十次，共九"])
def test_declared_count_must_match_every_step(numbered, count):
    assert parse_selection(question(10, numbered, count)) is None


@pytest.mark.parametrize("numbered", [True, False])
def test_over_ten_steps_not_supported(numbered):
    assert parse_selection(question(11, numbered, "十一")) is None
