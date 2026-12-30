"""Check settlement and restart without a client, credentials or a live ledger."""

from contextlib import closing
from pathlib import Path

import pytest

from eval.e3_meter import MODEL, RESERVE, Account, Suspended, now

LIMIT = 10 * RESERVE


def receipt(key: int, fingerprint: str = "v1") -> dict:
    return {
        "id": f"local-{key}",
        "model": MODEL,
        "system_fingerprint": fingerprint,
        "choices": [{"finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1000,
            "prompt_cache_hit_tokens": 500,
            "completion_tokens": 100,
            "total_tokens": 1100,
        },
    }


def settled_pair(tmp_path: Path) -> Account:
    book = Account(tmp_path / "local.db", LIMIT, "test", create=True)
    seed = book.reserve("seed", "initial")
    book.settle(seed, receipt(seed))
    drift = book.reserve("pair", "first")
    # The concurrent caller has two holds. Account.reserve alone allows just one.
    with closing(book.connect()) as db, db:
        late = db.execute(
            "INSERT INTO calls(task,started,request_sha,state,reserved) VALUES(?,?,?,?,?)",
            ("pair", now(), "second", "pending", RESERVE),
        ).lastrowid
    assert late is not None
    with pytest.raises(Suspended):
        book.settle(drift, receipt(drift, "v2"))
    assert book.totals()["halted"] == "fingerprint"
    assert book.totals()["held"] == RESERVE
    book.settle(late, receipt(late))
    return book


def assert_cannot_send(book: Account) -> None:
    before = book.rows()
    with pytest.raises(Suspended):
        book.ready()
    with pytest.raises(Suspended):
        book.reserve("another", "new")
    assert book.rows() == before


def test_late_success_settles_once_without_lifting_halt(tmp_path: Path) -> None:
    book = settled_pair(tmp_path)
    reopened = Account(book.path, LIMIT, "test")
    totals = reopened.totals()
    assert totals["fingerprint"] == "v1" and totals["halted"] == "fingerprint"
    assert totals["requests"] == 3 and totals["held"] == 0
    assert totals["charged"] == 3 * 1_820_000
    assert [row["fingerprint"] for row in reopened.rows()] == ["v1", "v2", "v1"]
    with pytest.raises(Suspended):
        reopened.settle(3, receipt(3))
    assert reopened.totals() == totals
    assert_cannot_send(reopened)


def test_reopen_legacy_drift_with_cleared_halt(tmp_path: Path) -> None:
    book = settled_pair(tmp_path)
    with closing(book.connect()) as db, db:
        db.execute("UPDATE account SET halted=NULL")
    reopened = Account(book.path, LIMIT, "test")
    assert reopened.totals()["halted"] is None
    assert_cannot_send(reopened)


def test_non_drift_halt_is_preserved_on_settlement(tmp_path: Path) -> None:
    book = Account(tmp_path / "local.db", LIMIT, "test", create=True)
    k = book.reserve("one", "first")
    with closing(book.connect()) as db, db:
        db.execute("UPDATE account SET halted='operator'")
    book.settle(k, receipt(k))
    assert book.totals()["halted"] == "operator"
    assert book.totals()["held"] == 0
    assert_cannot_send(Account(book.path, LIMIT, "test"))


def test_matching_receipts_allow_new_position_after_restart(tmp_path: Path) -> None:
    book = Account(tmp_path / "local.db", LIMIT, "test", create=True)
    k = book.reserve("one", "first")
    book.settle(k, receipt(k))
    reopened = Account(book.path, LIMIT, "test")
    reopened.ready()
    second = reopened.reserve("two", "second")
    assert second != k
    with pytest.raises(Suspended):
        Account(book.path, LIMIT, "test").reserve("three", "third")
    assert len(book.rows()) == 2 and book.totals()["held"] == RESERVE
