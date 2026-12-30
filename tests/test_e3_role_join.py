"""合成跨表样例，区分对齐总行数、价格筛选分母与 PB 命中数。"""

from dataclasses import replace
from datetime import date

import pytest

from domain.join_answer import JoinProof, verified_join
from tests.test_e3_join_answer import example

PROOF = JoinProof("样例股份", "000123", 2022, 2022, "均值", ">", 32, 80, 150, "a_12de4321")
TITLE = "样例股份（000123）2022-01-01 至 2022-12-31，"
PRICE = "后复权收盘价高于全样本均值"
PB = "PB 严格高于全样本 PB 中位数"
EXPLANATION = (
    TITLE
    + "按日对齐并剔除任一空值后，全样本共150个交易日。"
    + PRICE
    + "的80个交易日中，"
    + PB
    + "的有32个，32/80 = 40.00%。"
)


@pytest.mark.parametrize(
    "description",
    [
        f"分母为{PRICE}的80个交易日，分子为其中{PB}的32个交易日",
        f"共80个交易日满足{PRICE}，其中32个交易日的{PB}",
        f"去空后，共150个交易日。{PRICE}的交易日中，{PB}的交易日为32天，占该筛选结果80个交易日",
        f"{PRICE}的交易日中，{PB}的占比为32/80（未命中48天）",
    ],
)
def test_explicit_counts_agree_with_role(description):
    assert PROOF.role_issues(TITLE + description + "，占比40.00%。") == []


def test_multiple_counts_verified_instead_of_rejecting_all_verbose_answers():
    assert PROOF.issues(EXPLANATION) == ["counts"]
    assert not PROOF.role_issues(EXPLANATION)
    assert PROOF.role_issues(PROOF.fault()) == ["percentage"]
    assert not PROOF.role_issues(PROOF._answer(PROOF.value))


@pytest.mark.parametrize(
    "before,after",
    [
        ("150个", "80个"),
        ("80个", "32个"),
        ("有32个", "有80个"),
        ("32/80", "32/81"),
        ("32/80", "32/80，分子32，分母81"),
        ("32/80", "32/80（47个未命中项）"),
        ("32/80", "32/80，另有3日"),
        ("32/80", "32/80，分子为80，分母为32"),
        ("32/80", "32/80，分母为32个交易日"),
        ("150个交易日。", "150个交易日。分子为"),
        ("32/80", "32/80，分母为79.5个交易日"),
        ("32/80", "32/80，分母为-80个交易日"),
        ("32/80", "32/80，分子为31个交易日"),
        ("高于全样本均值", "低于全样本均值"),
    ],
)
def test_valid_fraction_cannot_override_inconsistent_other_numbers(before, after):
    assert PROOF.role_issues(EXPLANATION.replace(before, after))


def test_actual_dates_and_precision_do_not_expand_the_requested_period():
    proof = replace(
        PROOF,
        first_day=date(2022, 1, 4),
        last_day=date(2022, 12, 30),
        price_threshold=32.4057612,
        pb_median=2.718284,
    )
    answer = (
        TITLE
        + "（实际交易日 2022-01-04 至 2022-12-30，共150个交易日）"
        + PRICE
        + "（32.40576元）的80个交易日中，"
        + PB
        + "（2.7183倍）的有32个，占比32/80 = 40.00%。"
    )
    assert not proof.role_issues(answer)
    assert "period" in proof.role_issues(
        answer.replace("2022-01-04 至 2022-12-30", "2022-01-01 至 2022-12-31")
    )
    assert PROOF.role_issues(answer)
    for a, b in [
        ("2.7183", "2.7182"),
        ("32.40576", "32.40176"),
        ("04 至", "05 至"),
        ("12-30", "12-29"),
        ("元", "倍"),
        ("均值", "中位数"),
        ("150个", "151个"),
        ("-01-01", "-02-01"),
        ("2022-12-31", "2023-12-31"),
    ]:
        assert proof.role_issues(answer.replace(a, b)), (a, b)


def test_review_card_gets_exact_evidence_but_original_card_is_unchanged(tmp_path):
    q, trace, store = example(tmp_path, lower=True)
    proof = verified_join(q, trace, store)
    assert proof.first_day == date(2019, 1, 1)
    assert proof.last_day == date(2020, 1, 5)
    assert proof.price_threshold == proof.pb_median == 3
    review = proof.review_card()
    assert proof.artifact not in review
    assert all(t in review for t in ("2020-01-05", "5", "全样本", "3"))
    assert "2020-01-05" not in proof.card()
    assert proof.role_issues(proof.fault()) == ["percentage"]
    assert not proof.role_issues(proof._answer(proof.value))


def test_extra_number_cannot_borrow_a_role_from_a_fraction():
    assert PROOF.role_issues(EXPLANATION.replace("32/80", "分母为32/80"))
    assert PROOF.role_issues(EXPLANATION.replace("32/80", "32/80，未命中47天"))
    assert PROOF.role_issues(EXPLANATION.replace("32/80", "32/80，分子为三十三天"))
    assert not PROOF.role_issues(EXPLANATION.replace("32/80", "32/80，分母共80天"))
