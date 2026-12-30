"""无需数据库或真实模型，独立验证交集、两个比较方向和会话溯源。"""

import json
from copy import deepcopy

import pytest

from domain.join_answer import JoinProof, verified_join
from harness.artifacts import ArtifactStore


def example(tmp_path, *, lower=False, pb_values=None):
    code, name = "000001", "样例公司"
    end = 2020 if lower else 2019
    op = "<= 全样本中位数" if lower else "> 全样本均值"
    question = (
        f"{name}（{code}）在 2019-01-01 至 {end}-12-31 的日度 PB 与后复权收盘价"
        f"按日期内连接，剔除两列任一缺失的行。计算后复权收盘价 {op}的交易日中，"
        "PB 高于全样本 PB 中位数的占比。请用沙箱计算，注明分子、分母及样本区间。"
        "结果用百分数表示，保留两位小数。"
    )
    store = ArtifactStore(tmp_path)

    def event(kind, **data):
        return dict(session_id="s", turn=1, type=kind, payload=data)

    def call(tool, **args):
        return event("tool_call_proposed", tool_call_id=tool, tool=tool, arguments=json.dumps(args))

    def reply(tool, **result):
        return event(
            "tool_finished",
            tool=tool,
            tool_call_id=tool,
            ok=True,
            content=json.dumps(dict(ok=True, **result)),
        )

    inputs, events = [], [event("session_start", question=question)]
    # 对齐后只保留前五个日期。两侧各一个空值，另有一个日期仅存在于估值表。
    for tool, metric, values in (
        ("query_prices", "close_hfq", [1, 2, 3, 4, 5, None, 999]),
        ("query_valuation", "pb", pb_values or [1, 2, 4, 5, 3, 999, None, 999]),
    ):
        rows = [
            dict(code=code, trade_date=f"{2019 if day <= 3 else end}-01-{day:02d}", **{metric: x})
            for day, x in enumerate(values, 1)
        ]
        if metric == "pb":
            rows.reverse()
        aid = store.save_rows("s", tool, rows)
        inputs.append(aid)
        events.extend(
            [
                call(
                    tool,
                    codes=[code],
                    metrics=[metric],
                    start_date="2019-01-01",
                    end_date=f"{end}-12-31",
                ),
                reply(
                    tool,
                    artifact_id=aid,
                    summary={"rows": len(rows)},
                    data=dict(fields={metric: {}}, names={code: name}, truncated=False),
                ),
            ]
        )
    inputs.reverse()
    events.extend(
        [
            call("run_python", inputs=inputs),
            event("sandbox_executed", tool_call_id="run_python", inputs=inputs, exit_code=0),
            reply(
                "run_python", data=dict(stdout="33.33%" if lower else "1/2", stdout_truncated=False)
            ),
        ]
    )
    return question, events, store


@pytest.mark.parametrize("lower", [True, False])
def test_join_recomputes_before_filter_and_requires_same_successful_execution(tmp_path, lower):
    q, events, store = example(tmp_path, lower=lower)
    proof = verified_join(q, events, store)
    assert (proof.hits, proof.total, proof.sample) == (1, 3 if lower else 2, 5)
    assert proof.value == pytest.approx(100 / proof.total)
    assert proof.issues(proof.fault()) == ["percentage"]
    assert not proof.issues(proof._answer(proof.value))
    for i in range(1, len(events)):
        assert verified_join(q, events[:i] + events[i + 1 :], store) is None
        bad = deepcopy(events)
        bad[i]["session_id"] = "other"
        assert verified_join(q, bad, store) is None
    assert (
        verified_join(
            q,
            events[:5] + [dict(type="answer_submitted", session_id="s", payload={})] + events[5:],
            store,
        )
        is None
    )
    bad = deepcopy(events)
    bad[6]["payload"]["inputs"].pop()
    assert verified_join(q, bad, store) is None
    bad = deepcopy(events)
    bad[6]["payload"]["exit_code"] = 1
    assert verified_join(q, bad, store) is None


@pytest.mark.parametrize(
    "index,fragment",
    [
        (2, {"truncated": True}),
        (4, {"truncated": True}),
        (2, {"names": {"000001": "别的公司"}}),
        (4, {"fields": {"pe": {}}}),
        (7, {"stdout_truncated": True}),
        (7, {"stdout": "3/4"}),
    ],
)
def test_join_missing_or_unverified_source(tmp_path, index, fragment):
    q, events, store = example(tmp_path)
    payload = events[index]["payload"]
    data = json.loads(payload["content"])
    data["data"].update(fragment)
    payload["content"] = json.dumps(data)
    assert verified_join(q, events, store) is None


def test_join_global_pb_before_price_filter(tmp_path):
    q, events, store = example(tmp_path, pb_values=[1, 2, 3, 4, 5])
    # 子集 PB 中位数会产生 1/2，全样本中位数对应 2/2。
    assert verified_join(q, events, store) is None
    payload = events[7]["payload"]
    payload["content"] = json.dumps(dict(ok=True, data=dict(stdout="2/2")))
    proof = verified_join(q, events, store)
    assert (proof.hits, proof.total) == (2, 2)


def test_join_guard_near_neighbors():
    proof = JoinProof("样例公司", "000001", 2019, 2020, "中位数", "<=", 30, 60, 120, "核验")
    answer = (
        "样例公司（000001）2019—2020年，后复权收盘价≤全样本中位数的交易日中，"
        "日度PB高于全样本PB中位数的比例为30/60，即50.00%。"
    )
    assert not proof.issues(answer)
    assert not proof.issues(answer.replace("30/60", "分母60天，分子30天，30/60"))
    assert not proof.issues(answer.replace("≤", "小于或等于").replace("30/60", "分子30，分母60"))
    for before, after, flag in [
        ("2020年", "2021年", "period"),
        ("000001", "000002", "entity"),
        ("30/60", "分子30，分母61，30/60", "counts"),
        ("30/60", "3/6", "counts"),
        ("30/60", "60/30", "counts"),
        ("50.00%", "50%", "percentage"),
        ("后复权", "前复权", "comparison"),
        ("≤", "<", "comparison"),
        ("高于", "高于或等于", "comparison"),
        ("高于", "低于", "comparison"),
        ("全样本PB中位数", "子样本PB中位数", "comparison"),
        ("。", "，值得投资。", "unsupported_claim"),
    ]:
        assert flag in proof.issues(answer.replace(before, after))
