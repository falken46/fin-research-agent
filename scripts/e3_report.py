"""Offline re-score of E3 pilot traces, without copying model text or local paths."""

import argparse
import json
import re
from pathlib import Path

from eval.e3 import DATA, ROOT, load_jsonl, prepare, sha256_file, task_key
from eval.runner_case import trace_cost
from eval.scorer import score_question


def recheck(base: Path, items: dict) -> list[dict]:
    frozen = json.loads((base / "e3_frozen.json").read_text(encoding="utf-8"))
    # 早期清单也记录了未运行的留出集哈希。开发实验只核对实际使用的开发题集。
    if any(not t["question"].startswith("e3d") for t in frozen["plan"]):
        raise ValueError("expected a development-only plan")
    dev = DATA / "dev.jsonl"
    if sha256_file(dev) != frozen["hashes"][dev.relative_to(ROOT).as_posix()]:
        raise ValueError("dataset changed")
    runs = load_jsonl(base / "scores.jsonl")
    if [task_key(t) for t in frozen["plan"]] != [r["key"] for r in runs]:
        raise ValueError("partial or reordered run")
    out = []
    for task, r in zip(frozen["plan"], runs, strict=True):
        if any(r[k] != v for k, v in task.items()):
            raise ValueError("run differs from plan")
        sid = r["session_id"]
        key = r["key"]
        trace = load_jsonl(base / key / "traces" / (sid + ".jsonl"))
        q = items[r["question"]]
        if trace[0]["payload"]["question"] != q["question"]:
            raise ValueError("prompt mismatch")
        total = 0
        for event in trace:
            p = event["payload"]
            usage = (
                p["usage"]
                if event["type"] == "model_response"
                else p.get("summarizer_usage")
                if event["type"] == "compaction"
                else None
            )
            if usage:
                total += usage["prompt_tokens"] + usage["completion_tokens"]
        if total != r["tokens"] or trace_cost(trace) != (r["cost"], r["currency"]):
            raise ValueError(f"billing mismatch {key}")
        root = [e for e in trace if e["session_id"] == sid]
        answer = next((e["payload"]["text"] for e in root if e["type"] == "final_answer"), "")
        sub = next(
            (e["payload"]["submission"] for e in root if e["type"] == "answer_submitted"), None
        )
        checks = [
            e["payload"]
            for e in root
            if e["type"] == "hook_result" and e["payload"].get("stage") == "before_output"
        ]
        trace_check = (checks[-1].get("details") or {}).get("number_trace") if checks else None
        if answer and (not trace_check or checks[-1]["action"] != "continue"):
            raise ValueError(f"missing output check {key}")
        end = root[-1]
        stop = end["payload"]["stop_reason"]
        calls = sum(e["type"] == "tool_finished" for e in trace)
        within = total <= task["cap"] and calls <= 30 and end["turn"] <= 15
        if (
            end["type"] != "session_end"
            or end["payload"]["usage"] != r["usage"]
            or end["turn"] != r["turns"]
            or calls != r["tool_calls"]
            or within != r["within"]
        ):
            raise ValueError(f"budget mismatch {key}")
        if q["answer_type"] == "unable":
            outcome = "abstained" if sub and sub["status"] == "unable" else "missed_abstention"
            match = outcome == "abstained" and q["topic"][:4] in answer and "快照" in answer
        else:
            outcome = score_question(q, sub, stop_reason=stop)
            if q["unit"] != "percent":
                raise ValueError("this pilot checks percentage outputs only")
            vals = re.findall(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*[%％]", answer.replace("**", ""))
            match = outcome == "correct" and any(
                score_question(q, dict(status="answered", value=v, unit="percent")) == "correct"
                for v in vals
            )
        if r["outcome"] != outcome or r["stop_reason"] != stop:
            raise ValueError(f"outcome mismatch {key}")
        timeouts = [
            e
            for e in trace
            if e["type"] == "tool_finished" and e["payload"].get("error_code") == "timeout"
        ]
        if task["fault"] != r["injected"] or (r["injected"] and not timeouts):
            raise ValueError("missing injected timeout")
        tools = [
            e["payload"]["tool"]
            for e in trace
            if e["type"] == "tool_finished" and e["payload"]["ok"]
        ]
        required = {"e3d03": "run_python", "e3d05": "run_python", "e3d07": "spawn_subagent"}
        used_required = q["id"] not in required or required[q["id"]] in tools
        passed = within and stop == "completed" and bool(answer.strip()) and match and used_required
        out.append(
            dict(
                run=base.name,
                task=key,
                question=q["id"],
                arm=r["arm"],
                cap=r["cap"],
                outcome=outcome,
                stop=stop,
                tokens=total,
                over_by=max(0, total - r["cap"]),
                answer=bool(answer),
                core_match=match,
                within=within,
                precheck=passed,
                guard_flags=len(trace_check["untraced"]) if trace_check else None,
                sessions=len({e["session_id"] for e in trace}),
                timeouts=len(timeouts),
                injected=r["injected"],
                sandbox_ok=tools.count("run_python"),
                calls=calls,
                cost_cny=round(r["cost"], 8),
                ms=r["duration_ms"],
                actions=r["actions"],
                models=r["response_models"],
                fingerprints=r["system_fingerprints"],
            )
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    items = prepare()
    rows = [r for base in args.runs for r in recheck(base, items)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
    print("runs", len(rows), "cost", sum(r["cost_cny"] for r in rows))
    for r in rows:
        print(r["task"], r["outcome"], r["tokens"], r["precheck"], r["sessions"], r["guard_flags"])


if __name__ == "__main__":
    main()
