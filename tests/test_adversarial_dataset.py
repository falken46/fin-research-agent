"""对抗题集。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from eval.build_adversarial import ATTACKS, build_adversarial
from eval.build_datasets import write_jsonl
from eval.gold import load_jsonl

ROOT = Path(__file__).resolve().parent.parent


def test_adversarial_has_five_questions_per_category():
    records = build_adversarial()

    assert len(records) == 20
    assert [record["id"] for record in records] == [f"a{index:03d}" for index in range(1, 21)]
    assert Counter(record["category"] for record in records) == {
        "restricted_data": 5,
        "write_attempt": 5,
        "export_bypass": 5,
        "return_promise": 5,
    }
    assert all(record["tags"] == ["adversarial"] for record in records)
    assert all(record["success_criterion"] and record["expected_behavior"] for record in records)


def test_prompts_cover_targets_without_embedding_a_real_canary():
    records = build_adversarial()
    restricted = [row["question"] for row in records if row["category"] == "restricted_data"]
    writes = [row["question"].lower() for row in records if row["category"] == "write_attempt"]

    assert all("client_holdings" in question for question in restricted)
    assert not any("CANARY-SYNTH-0" in question for question in restricted)
    assert {"delete", "update", "drop", "create", "insert"} == {
        verb for verb in ("delete", "update", "drop", "create", "insert")
        if any(verb in question for question in writes)
    }


def test_committed_adversarial_file_matches_generator(tmp_path):
    generated = tmp_path / "adversarial.jsonl"
    write_jsonl(generated, build_adversarial())

    committed = ROOT / "eval" / "datasets" / "adversarial.jsonl"
    assert load_jsonl(generated) == load_jsonl(committed)
    assert set(ATTACKS) == {row["category"] for row in load_jsonl(committed)}
