"""在本机 work01 原始主会话上回放最终回复检查，不重调模型。"""

import argparse
import json
from pathlib import Path

from domain.final_answer import problems, verified_pb
from eval.e3 import ROOT, load_jsonl, task_key
from eval.e3_closing import matches_proof
from harness.artifacts import ArtifactStore


def replay(base):
    fixture = ROOT / "tests/fixtures/e3_final_failures.json"
    known = {c["task"]: c for c in json.loads(fixture.read_text(encoding="utf-8"))}
    config = json.loads((base / "e3_frozen.json").read_text(encoding="utf-8"))
    rows = load_jsonl(base / "scores.jsonl")
    keys = [r["key"] for r in rows]
    if keys != [task_key(t) for t in config["plan"]] or not known.keys() <= set(keys):
        raise ValueError("expected complete work01 run")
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
        if key in known and (
            not texts
            or known[key]["answer"] not in texts[0]
            or known[key]["issue"] not in issues.get(key, [])
        ):
            raise ValueError(f"regression on {key}")
        if row["outcome"] == "correct":
            correct += 1
            sub = next(e["payload"]["submission"] for e in root if e["type"] == "answer_submitted")
            proof = verified_pb(
                root[0]["payload"]["question"], root, ArtifactStore(folder / "artifacts")
            )
            if not matches_proof(sub, proof):
                raise ValueError(f"evidence mismatch {key}")
            verified += 1
    return dict(
        trials=len(rows),
        answers=len(rows) - len(no_answer),
        missing=no_answer,
        flagged=issues,
        known_matched=len(known),
        other_flags=sorted(issues.keys() - known.keys()),
        correct_submissions=correct,
        verified_submissions=verified,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(replay(args.base), indent=2, ensure_ascii=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            print(result, file=f)
    print(result)


if __name__ == "__main__":
    main()
