"""只在干净快照上执行题目 SQL，生成确定性标准答案。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "eval" / "datasets"
SNAPSHOT_PATH = ROOT / "data" / "snapshot" / "fin.duckdb"
OUTPUT_PATH = DATASET_DIR / "gold_answers.json"
ALLOWED_TABLES = frozenset({"stocks", "financials", "daily_prices", "valuations"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_gold_sql(sql: str) -> None:
    statements = [item for item in sqlglot.parse(sql, read="duckdb") if item is not None]
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise ValueError("gold.code 必须是单条 SELECT")
    cte_names = {cte.alias_or_name for cte in statements[0].find_all(exp.CTE)}
    tables = {table.name for table in statements[0].find_all(exp.Table)}
    forbidden = tables - ALLOWED_TABLES - cte_names
    if forbidden:
        raise ValueError(f"gold.code 引用了非干净快照表：{sorted(forbidden)}")


def _answer(question: dict[str, Any], rows: list[tuple]) -> dict[str, Any]:
    answer_type = question["answer_type"]
    if answer_type == "not_applicable":
        if rows != [("not_applicable",)]:
            raise ValueError(f"{question['id']} 的不适用标准答案无效")
        return {"answer_type": answer_type, "status": "not_applicable"}
    if answer_type == "number":
        if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
            raise ValueError(f"{question['id']} 的数值标准答案不是单个非空值")
        value = float(rows[0][0])
        if not math.isfinite(value):
            raise ValueError(f"{question['id']} 的数值标准答案不是有限数")
        return {"answer_type": answer_type, "status": "answered", "value": value,
                "unit": question["unit"]}
    if answer_type in {"list", "ranking"}:
        if any(len(row) != 1 for row in rows):
            raise ValueError(f"{question['id']} 的列表标准答案必须只有一列")
        return {"answer_type": answer_type, "status": "answered",
                "items": [str(row[0]) for row in rows]}
    raise ValueError(f"未知 answer_type：{answer_type}")


def generate_gold(
    dataset_paths: list[Path], snapshot: Path = SNAPSHOT_PATH, output: Path = OUTPUT_PATH
) -> dict[str, Any]:
    if not snapshot.exists():
        raise FileNotFoundError(f"干净快照不存在：{snapshot}")
    questions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in dataset_paths:
        for question in load_jsonl(path):
            if question["id"] in seen:
                raise ValueError(f"题号重复：{question['id']}")
            seen.add(question["id"])
            questions.append(question)

    answers = {}
    with duckdb.connect(str(snapshot), read_only=True) as con:
        for question in questions:
            sql = question["gold"]["code"]
            validate_gold_sql(sql)
            answers[question["id"]] = _answer(question, con.execute(sql).fetchall())
    result = {
        "version": 1,
        "snapshot": {"path": "data/snapshot/fin.duckdb", "sha256": sha256_file(snapshot)},
        "datasets": {path.name: sha256_file(path) for path in dataset_paths},
        "answers": answers,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    output.write_text(text, encoding="utf-8", newline="\n")
    return result


def main() -> None:
    paths = [DATASET_DIR / "dev.jsonl", DATASET_DIR / "test.jsonl"]
    result = generate_gold(paths)
    print(json.dumps({"answers": len(result["answers"]), **result["snapshot"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
