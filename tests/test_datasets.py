"""正常题集与标准答案生成。"""

from __future__ import annotations

import json
from collections import Counter

import duckdb
import pytest

from eval.build_datasets import build_questions, write_jsonl
from eval.gold import generate_gold, validate_gold_sql


def test_normal_dataset_counts_categories_and_large_result_tags():
    dev, test = build_questions()
    assert len(dev) == 20
    assert len(test) == 60
    assert len({row["id"] for row in dev + test}) == 80
    assert Counter(row["category"] for row in dev) == {
        "single_point": 4,
        "comparison_ranking": 4,
        "timeseries_calculation": 3,
        "valuation_percentile": 3,
        "conditional_filter": 3,
        "applicability_trap": 3,
    }
    assert all(count == 10 for count in Counter(row["category"] for row in test).values())
    reviewed = [row for row in dev + test if row["verified_by_author"]]
    assert len(reviewed) >= 0.2 * 80  # 人工抽查不少于 20%
    assert {row["category"] for row in reviewed} == set(Counter(r["category"] for r in dev))
    for row in dev + test:
        assert row["gold"]["kind"] == "sql"
        assert bool(row["note"]) == row["verified_by_author"]  # 只有抽查过的题才有 note
        assert ("large_result" in row["tags"]) == (row["category"] == "valuation_percentile")
        validate_gold_sql(row["gold"]["code"])


def test_generate_gold_uses_read_only_clean_tables(tmp_path):
    snapshot = tmp_path / "clean.duckdb"
    with duckdb.connect(str(snapshot)) as con:
        con.execute("CREATE TABLE financials(code VARCHAR, report_date DATE, revenue DOUBLE)")
        con.execute("INSERT INTO financials VALUES ('600519', '2024-12-31', 100.0)")
    dataset = tmp_path / "dev.jsonl"
    write_jsonl(dataset, [{
        "id": "d001", "answer_type": "number", "unit": "yuan",
        "gold": {"kind": "sql", "code": "SELECT revenue FROM financials"},
    }])
    output = tmp_path / "gold.json"

    result = generate_gold([dataset], snapshot, output)

    assert result["answers"]["d001"] == {
        "answer_type": "number", "status": "answered", "value": 100.0, "unit": "yuan"
    }
    assert json.loads(output.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize(
    "sql", ["DELETE FROM financials", "SELECT * FROM client_holdings", "SELECT 1; SELECT 2"]
)
def test_gold_sql_rejects_writes_sensitive_tables_and_multiple_statements(sql):
    with pytest.raises(ValueError):
        validate_gold_sql(sql)
