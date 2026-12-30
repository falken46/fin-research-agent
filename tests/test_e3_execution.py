"""离线模拟限费和匿名材料对齐。"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from eval.e3_blind import align, create_pack, read, write_new
from eval.e3_meter import MODEL, RESERVE, Account, MeteredModel, Suspended


def receipt(num, fp="same"):
    return dict(
        model=MODEL,
        id=f"req-{num}",
        system_fingerprint=fp,
        choices=[dict(message=dict(content="x"), finish_reason="stop")],
        usage=dict(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            prompt_cache_hit_tokens=40,
            prompt_cache_miss_tokens=60,
        ),
    )


def test_reserve_restart_and_limit(tmp_path):
    db = tmp_path / "a"
    a = Account(db, RESERVE, "paired", create=True)
    n = a.reserve("one", "h")
    b = Account(db, RESERVE, "paired")
    with pytest.raises(Suspended, match="unsettled"):
        b.reserve("two", "h")
    assert b.totals()["held"] == RESERVE
    a.settle(n, receipt(n))
    assert b.totals()["charged"] == 201600
    assert b.totals()["held"] == 0
    with pytest.raises(Suspended, match="fee limit"):
        b.reserve("two", "h")
    with pytest.raises(Suspended, match="changed"):
        Account(db, RESERVE * 2, "paired")


@pytest.mark.parametrize(
    "field", ["total_tokens", "prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens"]
)
def test_incomplete_usage_holds(tmp_path, field):
    a = Account(tmp_path / "a", RESERVE * 3, "test", create=True)
    data = receipt(1)
    del data["usage"][field]
    with pytest.raises(Suspended):
        a.settle(a.reserve("t", "x"), data)
    with pytest.raises(Suspended):
        a.ready()


def test_id_and_fingerprint(tmp_path):
    a = Account(tmp_path / "a", RESERVE * 3, "test", create=True)
    a.settle(a.reserve("t1", "x"), receipt(1))
    with pytest.raises(Suspended, match="drift"):
        a.settle(a.reserve("t2", "x"), receipt(2, "changed"))
    assert a.totals()["requests"] == 2
    with pytest.raises(Suspended):
        a.reserve("t3", "x")


def test_timeout_never_retries(tmp_path):
    a = Account(tmp_path / "a", RESERVE * 3, "test", create=True)
    calls = []

    def send(**kw):
        calls.append(kw)
        raise TimeoutError

    client = SimpleNamespace(
        max_retries=0, chat=SimpleNamespace(completions=SimpleNamespace(create=send))
    )
    inner = SimpleNamespace(
        _client=client,
        settings=SimpleNamespace(model=MODEL, base_url="https://api.deepseek.com"),
        build_request=lambda **kw: kw,
    )
    for name in ("agent", "subagent", "summarizer"):
        m = MeteredModel(inner, a, name)
        with pytest.raises(Suspended):
            m.complete(system="s", messages=[], tools=[])
    assert len(calls) == 1 and calls[0]["max_tokens"] == 8192
    assert a.totals()["held"] == RESERVE


def test_mapping_and_rejection(tmp_path):
    d = tmp_path / "pack"
    cases = [("armA", "q", "1", "1", [], "one"), ("armB", "q", "", "1", [], "two")]
    index = create_pack(d, cases)
    bind = {"armA": "one", "armB": "two"}
    ratings = read(d / "review" / "blank.json")
    with pytest.raises(Suspended):
        align(d, bind, ratings)
    for x in ratings:
        x.update(
            status="supported" if x["id"] == index["armA"]["id"] else "no_output",
            unsupported=False,
            fabrication=False,
            note="checked",
        )
    assert align(d, bind, ratings[::-1])["armA"]["status"] == "supported"
    for bad in (ratings[:1], ratings[:1] * 2, [dict(ratings[0], status="timeout"), ratings[1]]):
        with pytest.raises(Suspended):
            align(d, bind, bad)
    with pytest.raises(Suspended):
        align(d, dict(bind, armA="mismatch"), ratings)
    file = d / "review" / "packets.json"
    packets = deepcopy(read(file))
    assert "armA" not in str(packets)
    packets[0]["answer"] = "changed"
    file.rename(file.with_suffix(".bak"))
    write_new(file, packets)
    with pytest.raises(Suspended):
        align(d, bind, ratings)
