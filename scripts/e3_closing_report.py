"""E3.2 离线核账与配对判分。仅输出指标与检查结果，不带原始模型文本。"""

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path
from statistics import mean

from domain.final_answer import problems, verified_pb
from eval.e3 import DATA, ROOT, load_jsonl, prepare, sha256_file
from eval.e3_closing import MODES, matches_proof
from eval.scorer import score_question
from harness.artifacts import ArtifactStore
from harness.contracts import Usage
from harness.model import Pricing


def ledger(events, pricing):
    cost = 0.0
    usage = Usage()
    models = set()
    ids = []
    actual = []
    observed = []
    receipts = []
    for e in events:
        p = e["payload"]
        if e["type"] == "budget_forecast":
            ids.append(p["request_id"])
        if e["type"] == "budget_actual":
            actual.append(p["request_id"])
            receipts.append((p["prompt"], p["output"]))
        if e["type"] == "model_response":
            u, model = p["usage"], p["model"]
            models.add((model, p.get("system_fingerprint")))
        elif e["type"] == "compaction" and p.get("summarizer_usage"):
            u, model = p["summarizer_usage"], p["summarizer_model"]
        else:
            continue
        if u["prompt_tokens"] <= 0:
            raise ValueError("missing request usage")
        request = Usage(**u)
        observed.append((request.prompt_tokens, request.completion_tokens))
        usage += request
        cost += pricing.cost(request, datetime.fromisoformat(e["ts"]))
    if ids != actual or len(ids) != len(set(ids)):
        raise ValueError("invalid request pairs")
    tokens = usage.prompt_tokens + usage.completion_tokens
    if observed != receipts:
        raise ValueError("request ledger mismatch")
    return dict(
        tokens=tokens,
        input=usage.prompt_tokens,
        output=usage.completion_tokens,
        cached=usage.cache_hit_tokens,
        cost=cost,
        requests=len(ids),
        models=sorted(models),
    )


def audit_trial(base, task, row, q, pricing, *, legacy=False):
    key = task["key"]
    if any(task[k] != row[k] for k in task):
        raise ValueError("trial differs from plan")
    folder = base / key
    sid = row["session"]
    trace = load_jsonl(folder / "traces" / (sid + ".jsonl"))
    if trace[0]["payload"]["question"] != q["question"]:
        raise ValueError("question changed")
    prefix = ledger(trace, pricing)
    end = trace[-1]
    if (
        prefix["tokens"] != row["prefix_tokens"]
        or prefix["cost"] != row["prefix_cost"]
        or end["type"] != "session_end"
        or end["session_id"] != sid
    ):
        raise ValueError("prefix ledger mismatch")
    root = [e for e in trace if e["session_id"] == sid]
    sub = next((e["payload"]["submission"] for e in root if e["type"] == "answer_submitted"), None)
    outcome = score_question(q, sub, stop_reason=end["payload"]["stop_reason"])
    proof = verified_pb(q["question"], trace, ArtifactStore(folder / "artifacts"))
    verified = matches_proof(sub, proof)
    n_calls = sum(e["type"] == "tool_finished" for e in trace)
    forked = bool(row["branches"])
    if (
        forked != (row["reason"] is None)
        or forked
        and (
            not verified
            or end["payload"]["stop_reason"] != "submitted"
            or set(row["branches"]) != set(MODES)
        )
    ):
        raise ValueError("invalid fork")
    branches = {}
    physical = prefix["cost"]
    for mode in task["order"]:
        if not forked:
            break
        b = row["branches"][mode]
        log = load_jsonl(folder / mode / (sid + ".jsonl"))
        start = log[0]["payload"]
        if (
            log[0]["type"] != "session_start"
            or start["mode"] != mode
            or start["initial_turn"] != end["turn"]
            or start["initial_calls"] != n_calls
            or start["initial_balance"] != task["cap"] - prefix["tokens"]
            or b["initial_balance"] != start["initial_balance"]
        ):
            raise ValueError("branch starting state differs")
        if any(
            e["session_id"] != sid
            or e["type"].startswith("tool_")
            or e["type"] in ("sql_executed", "sandbox_executed", "answer_submitted")
            or (e["type"] == "model_request" and e["payload"]["tools"] != [])
            for e in log
        ):
            raise ValueError("closing is no-tools only")
        pay = ledger(log, pricing)
        total = prefix["tokens"] + pay["tokens"]
        final = log[-1]
        stop = final["payload"]["stop_reason"]
        usage = final["payload"]["usage"]
        if (
            pay["tokens"] != b["closing_tokens"]
            or total != b["total_tokens"]
            or final["type"] != "session_end"
            or total != usage["prompt_tokens"] + usage["completion_tokens"]
            or pay["cost"] != b["cost"]
            or b["stop"] != stop
            or final["turn"] != b["turns"]
        ):
            raise ValueError("closing ledger mismatch")
        physical += pay["cost"]
        checks = [e["payload"] for e in log if e["type"] == "hook_result"]
        rewrite_requests = sum(
            e["type"] == "budget_forecast" and e["payload"]["kind"] == "revision" for e in log
        )
        if (
            any(c["stage"] != "before_output" for c in checks)
            or sum(c["action"] == "revise" for c in checks) != b["revisions"]
            or not 0 <= rewrite_requests <= b["revisions"] <= 1
            or pay["requests"] > 1 + rewrite_requests
            or sum(e["type"] == "final_answer" for e in log) != int(stop == "completed")
        ):
            raise ValueError("invalid closing sequence")
        last = checks[-1] if checks else {}
        details = last.get("details") or {}
        answer = next((e["payload"]["text"] for e in log if e["type"] == "final_answer"), "")
        guard = (
            last.get("action") == "continue"
            and details.get("final_check") == {"issues": []}
            and "number_trace" in details
        )
        flagged = len(details["number_trace"]["untraced"]) if guard else None
        consistent = bool(answer and not problems(answer, proof, strict=True, legacy=legacy))
        within = total <= task["cap"] and n_calls <= 30 and b["turns"] <= 15
        passed = stop == "completed" and guard and within and consistent and outcome == "correct"
        branches[mode] = dict(
            **pay,
            stop=stop,
            initial_balance=b["initial_balance"],
            total=total,
            within=within,
            passed=passed,
            consistent=consistent,
            flags=flagged,
            guard=guard,
            issues=[
                (c.get("details") or {}).get("final_check", {}).get("issues", []) for c in checks
            ],
            revisions=b["revisions"],
            rewrite_requests=rewrite_requests,
            build_ms=b["build_ms"],
            closing_ms=b["ms"] + row["verify_ms"],
            total_ms=row["prefix_ms"] + row["verify_ms"] + b["ms"],
        )
    if not math.isclose(row["physical_cost"], physical, abs_tol=1e-10):
        raise ValueError("physical billing mismatch")
    return dict(
        **task,
        prefix=prefix,
        verified=verified,
        outcome=outcome,
        reason=row["reason"],
        prefix_ms=row["prefix_ms"],
        verify_ms=row["verify_ms"],
        physical_cost=physical,
        branches=branches,
    )


def summarize(rows):
    summaries = []
    for cap in sorted({r["cap"] for r in rows}):
        all_rows = [r for r in rows if r["cap"] == cap]
        for mode in MODES:
            bs = [r["branches"][mode] for r in all_rows if r["branches"]]
            p95 = math.ceil(len(bs) * 0.95) - 1
            summaries.append(
                dict(
                    cap=cap,
                    mode=mode,
                    planned=len(all_rows),
                    forked=len(bs),
                    passed=sum(b["passed"] for b in bs),
                    consistent=sum(b["consistent"] for b in bs),
                    flagged=sum(b["flags"] or 0 for b in bs),
                    revisions=sum(b["revisions"] for b in bs),
                    rewrite_requests=sum(b["rewrite_requests"] for b in bs),
                    over=sum(not b["within"] for b in bs),
                    input=sum(b["input"] for b in bs),
                    output=sum(b["output"] for b in bs),
                    closing_tokens=sum(b["tokens"] for b in bs),
                    closing_cost=round(sum(b["cost"] for b in bs), 8),
                    closing_p95_ms=sorted(b["closing_ms"] for b in bs)[p95] if bs else None,
                    total_p95_ms=sorted(b["total_ms"] for b in bs)[p95] if bs else None,
                    total_cost=round(
                        sum(r["prefix"]["cost"] for r in all_rows) + sum(b["cost"] for b in bs), 8
                    ),
                )
            )
    return summaries


def paired(rows):
    """按题聚合重复，精简减完整。两题的重采样区间只用于展示样本内波动。"""
    results = []
    for cap in sorted({r["cap"] for r in rows}):
        subset = [r for r in rows if r["cap"] == cap]
        diffs = {}
        savings = []
        for r in subset:
            branches = r["branches"]
            delta = 0
            if branches:
                full, compact = branches["full"], branches["compact"]
                delta = int(compact["passed"]) - int(full["passed"])
                savings.append(full["tokens"] - compact["tokens"])
            diffs.setdefault(r["question"], []).append(delta)
        by_question = {q: mean(d) for q, d in diffs.items()}
        values = list(by_question.values())
        rng = random.Random(42)
        draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10_000))
        results.append(
            dict(
                cap=cap,
                delivery_delta=mean(values),
                by_question=by_question,
                bootstrap_95=[draws[249], draws[9749]],
                pair_changes=[sum(d.count(n) for d in diffs.values()) for n in (1, 0, -1)],
                pairs_saving_tokens=sum(v > 0 for v in savings),
                tokens_saved=sum(savings),
            )
        )
    return results


def compare(base, items):
    cfg = json.loads((base / "e3_frozen.json").read_text(encoding="utf-8"))
    dev = DATA / "dev.jsonl"
    if sha256_file(dev) != cfg["hashes"][dev.relative_to(ROOT).as_posix()]:
        raise ValueError("development set changed")
    rates = cfg["pricing"]
    pr = Pricing.from_table(rates, rates["version"], rates["currency"])
    scores = load_jsonl(base / "scores.jsonl")
    if [r["key"] for r in scores] != [t["key"] for t in cfg["plan"]]:
        raise ValueError("incomplete or reordered")
    rows = [
        audit_trial(
            base, t, r, items[t["question"]], pr, legacy="domain/pb_answer.py" not in cfg["hashes"]
        )
        for t, r in zip(cfg["plan"], scores, strict=True)
    ]
    return dict(
        physical_cost=round(sum(r["physical_cost"] for r in rows), 8),
        summary=summarize(rows),
        paired=paired(rows),
        trials=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(args.base, prepare())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False), file=f)
    print("CNY", report["physical_cost"])
    for s in report["summary"]:
        print(s)


if __name__ == "__main__":
    main()
