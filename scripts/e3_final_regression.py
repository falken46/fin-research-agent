"""离线检查合成答复。提供本地结果目录时另核对该批记录，不会请求模型。"""

import argparse
import json
from pathlib import Path

from domain.final_answer import problems, verified_pb
from eval.e3 import ROOT, load_jsonl, task_key
from eval.e3_closing import matches_proof
from harness.artifacts import ArtifactStore


def check_examples():
    fixture = ROOT / "tests/fixtures/e3_final_failures.json"
    cases = json.loads(fixture.read_text(encoding="utf-8"))
    matched = {}
    for item in cases:
        key = item["case"]
        found = problems(item["answer"])
        if key in matched or item["issue"] not in found:
            raise ValueError(f"synthetic regression failed: {key}")
        matched[key] = found
    if not matched:
        raise ValueError("empty synthetic fixture")
    return {"source": "synthetic", "checked": len(matched), "issues": matched}


def replay(base):
    config = json.loads((base / "e3_frozen.json").read_text(encoding="utf-8"))
    rows = load_jsonl(base / "scores.jsonl")
    keys = [r["key"] for r in rows]
    if (
        not keys
        or len(keys) != len(set(keys))
        or keys != [task_key(t) for t in config["plan"]]
    ):
        raise ValueError("expected a complete ordered run")
    issues = {}
    no_answer = []
    correct = verified = 0
    for row in rows:
        key, sid = row["key"], row["session_id"]
        folder = base / key
        events = load_jsonl(folder / "traces" / (sid + ".jsonl"))
        root = [e for e in events if e["session_id"] == sid]
        if root[-1]["type"] != "session_end":
            raise ValueError(f"incomplete trace {key}")
        texts = [e["payload"]["text"] for e in root if e["type"] == "final_answer"]
        if len(texts) > 1:
            raise ValueError(f"multiple final answers {key}")
        if not texts:
            no_answer.append(key)
        elif detected := problems(texts[0]):
            issues[key] = detected
        if row["outcome"] == "correct":
            correct += 1
            sub = next(
                e["payload"]["submission"]
                for e in root
                if e["type"] == "answer_submitted"
            )
            proof = verified_pb(
                root[0]["payload"]["question"],
                root,
                ArtifactStore(folder / "artifacts"),
            )
            if not matches_proof(sub, proof):
                raise ValueError(f"evidence mismatch {key}")
            verified += 1
    return dict(
        trials=len(rows),
        answers=len(rows) - len(no_answer),
        missing=no_answer,
        flagged=issues,
        correct_submissions=correct,
        verified_submissions=verified,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"examples": check_examples()}
    if args.base:
        report["local_run"] = replay(args.base)
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            print(result, file=f)
    print(result)


if __name__ == "__main__":
    main()
