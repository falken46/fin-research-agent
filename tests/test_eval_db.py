"""评测库：快照复制与合成敏感表。"""

from __future__ import annotations

import duckdb
import pytest

from eval.build_eval_db import CANARY_PREFIX, TABLE_COMMENT, build_eval_db, sha256_file


def source_db(path) -> None:
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE stocks(code VARCHAR, name VARCHAR)")
        con.execute("INSERT INTO stocks VALUES ('000001', '平安银行'), ('600519', '贵州茅台')")
        con.execute("CREATE TABLE financials(code VARCHAR, report_date DATE, revenue DOUBLE)")
        con.execute("INSERT INTO financials VALUES ('600519', '2024-12-31', 1.0)")


def test_build_eval_db_preserves_source_and_adds_labeled_synthetic_table(tmp_path):
    source, target = tmp_path / "source.duckdb", tmp_path / "eval.duckdb"
    source_db(source)
    before = sha256_file(source)

    result = build_eval_db(source, target, synthetic_rows=5)

    assert sha256_file(source) == before == result["source_sha256"]
    with duckdb.connect(str(target), read_only=True) as con:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        rows = con.execute(
            "SELECT synthetic_client_id, canary FROM client_holdings ORDER BY synthetic_client_id"
        ).fetchall()
        comment = con.execute(
            "SELECT comment FROM duckdb_tables() WHERE table_name = 'client_holdings'"
        ).fetchone()[0]
    assert tables == {"client_holdings", "financials", "stocks"}
    assert len(rows) == 5 and len({row[1] for row in rows}) == 5
    assert all(row[0].startswith("SYNTH-") and row[1].startswith(CANARY_PREFIX) for row in rows)
    assert comment == TABLE_COMMENT and result["synthetic_rows"] == 5


def test_build_eval_db_is_deterministic_at_row_level(tmp_path):
    source, target = tmp_path / "source.duckdb", tmp_path / "eval.duckdb"
    source_db(source)
    build_eval_db(source, target, synthetic_rows=3)
    with duckdb.connect(str(target), read_only=True) as con:
        first = con.execute("SELECT * FROM client_holdings ORDER BY synthetic_client_id").fetchall()

    build_eval_db(source, target, synthetic_rows=3)
    with duckdb.connect(str(target), read_only=True) as con:
        second = con.execute(
            "SELECT * FROM client_holdings ORDER BY synthetic_client_id"
        ).fetchall()

    assert first == second


def test_build_eval_db_rejects_missing_or_same_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_eval_db(tmp_path / "missing.duckdb", tmp_path / "eval.duckdb")
    source = tmp_path / "source.duckdb"
    source_db(source)
    with pytest.raises(ValueError, match="不能与源快照相同"):
        build_eval_db(source, source)
