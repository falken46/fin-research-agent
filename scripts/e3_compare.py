"""Offline paired E3 development audit. No model calls, API keys or raw text in reports.

python -B -m scripts.e3_compare runtime/e3/<run> --output eval/reports/<run>/comparison.json
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from eval.e3 import DATA, ROOT, FirstDateError, load_jsonl, prepare, sha256_file, task_key
from eval.scorer import score_question
from harness.contracts import Usage
from harness.model import Pricing
from harness.work_policy import code_key

PERCENT = re.compile(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*[%％]")
DIMENSIONS = ("question", "cap", "fault", "arm")


def accounting(trace, row, pricing):
    """Sum individual requests, never add a session_end (parent already includes children)."""
    total, child_tokens, cost = Usage(), 0, 0.0
    forecasts, actuals, stages = {}, {}, {}
    submitted = set()
    stage = "explore"
    for e in trace:
        p = e["payload"]
        if e["type"] == "answer_submitted":
            submitted.add(e["session_id"])
        if e["type"] == "budget_action" and p["action"] in ("continue", "final_only"):
            stage = "explore"
            if p["action"] == "final_only":
                stage = (
                    "reply"
                    if e["session_id"] in submitted or e.get("parent_session_id")
                    else "submit"
                )
        if e["type"] == "budget_forecast":
            stages[p["request_id"]] = "summary" if p["kind"] == "summary" else stage
        if e["type"] in ("budget_forecast", "budget_actual"):
            seen = forecasts if e["type"] == "budget_forecast" else actuals
            if p["request_id"] in seen:
                raise ValueError("duplicate probe event")
            seen[p["request_id"]] = p
        if e["type"] == "model_response":
            usage = Usage(**p["usage"])
        elif e["type"] == "compaction" and p.get("summarizer_usage"):
            usage = Usage(**p["summarizer_usage"])
        else:
            continue
        total += usage
        if e["session_id"] != row["session_id"]:
            child_tokens += usage.prompt_tokens + usage.completion_tokens
        cost += pricing.cost(usage, datetime.fromisoformat(e["ts"]))

    tokens = total.prompt_tokens + total.completion_tokens
    calls = sum(e["type"] == "tool_finished" for e in trace)
    end = trace[-1]
    within = tokens <= row["cap"] and calls <= 30 and end["turn"] <= 15
    if (
        end["session_id"] != row["session_id"]
        or end["type"] != "session_end"
        or asdict(total) != end["payload"]["usage"]
        or asdict(total) != row["usage"]
        or tokens != row["tokens"]
        or calls != row["tool_calls"]
        or within != row["within"]
        or end["turn"] != row["turns"]
        or end["payload"]["stop_reason"] != row["stop_reason"]
        or pricing.currency != row["currency"]
        or cost != row["cost"]
    ):
        raise ValueError(f"budget or billing mismatch {row['key']}")
    if forecasts.keys() != actuals.keys():
        raise ValueError("unpaired budget event")
    errors = defaultdict(list)
    actual_tokens = 0
    for key, a in actuals.items():
        if a["prompt"] is not None:
            actual_tokens += a["prompt"] + a["output"]
            errors[stages[key]].append(abs(a["prompt"] - forecasts[key]["prompt"]))
    if actual_tokens != tokens:
        raise ValueError("probe usage mismatch")
    return dict(
        tokens=tokens,
        root_tokens=tokens - child_tokens,
        child_tokens=child_tokens,
        cache_hit_tokens=total.cache_hit_tokens,
        cost_cny=round(cost, 8),
        over_by=max(0, tokens - row["cap"]),
        within=within,
        calls=calls,
        turns=end["turn"],
        prompt_errors=dict(errors),
        missing_usage=len(actuals) - sum(map(len, errors.values())),
    )


def work_audit(trace, row, artifacts):
    """Count only a real Docker error and a distinct corrected script using the same input."""
    sid = row["session_id"]
    first_query = first_run = first_error = None
    proposed, executed = {}, {}
    gates = []
    retries = exploration = 0
    recovered = False
    removed_only_injected_lines = False
    for e in trace:
        p = e["payload"]
        if e["session_id"] != sid:
            continue
        if e["type"] == "answer_submitted":
            break
        if e["type"] == "budget_action":
            if p["action"] == "work_gate":
                gates.append(dict(turn=e["turn"], mode=p["mode"], allowed=p["allowed"]))
            elif p["action"] == "continue":
                exploration += 1
        key = (e["turn"], p.get("tool_call_id"))
        if e["type"] == "tool_call_proposed" and p["tool"] == "run_python":
            proposed[key] = p["arguments"]
        elif e["type"] == "sandbox_executed":
            executed[key] = p
            first_run = first_run or e["turn"]
        elif e["type"] == "tool_finished":
            if p["tool"] == "query_valuation" and p["ok"]:
                artifact = json.loads(p["content"]).get("artifact_id")
                if artifact in artifacts:
                    first_query = first_query or e["turn"]
            if key not in executed:
                continue
            run = executed[key]
            args = json.loads(proposed[key])
            inputs, code = run["inputs"], args["code"]
            if args.get("inputs", []) != inputs:
                raise ValueError("sandbox inputs differ from call")
            if first_error:
                retries += 1
                if (
                    p["ok"]
                    and run["exit_code"] == 0
                    and inputs == first_error[0]
                    and code_key(code) != first_error[1]
                    and e["turn"] > first_error[2]
                ):
                    recovered = True
                    removed_only_injected_lines = code_key(code) == first_error[3]
            elif (
                row["fault_kind"] == "date"
                and code.startswith(FirstDateError.snippet)
                and run["exit_code"] == 1
                and p.get("error_code") == "tool_error"
                and "AttributeError: 'datetime.date' object has no attribute 'astype'"
                in p["content"]
                and any(a in artifacts for a in inputs)
            ):
                first_error = (
                    inputs,
                    code_key(code),
                    e["turn"],
                    code_key(code.removeprefix(FirstDateError.snippet)),
                )
    if first_error and not row["injected"]:
        raise ValueError("unrecorded date error")
    return dict(
        first_query=first_query,
        first_run=first_run,
        exploration=exploration,
        gates=gates,
        date_error=bool(first_error),
        recovered=recovered,
        removed_only_injected_lines=removed_only_injected_lines,
        retries=retries,
    )


def tool_audit(trace, row, q):
    """Check successful sandbox inputs against query artifacts before the root submits.

    This establishes tool use. It does not prove the generated code used every row.
    """
    required = {"query_valuation": "pb"}
    if q["id"] == "e3d03":
        required["query_prices"] = "close_hfq"
    artifacts, executed, used = {}, {}, set()
    first_limit = None
    early = submitted = recovered = False
    sandbox_ok = timeouts = retries = 0
    actions = Counter()
    for e in trace:
        p = e["payload"]
        root = e["session_id"] == row["session_id"]
        if e["type"] == "budget_action":
            actions[p["action"]] += 1
            if root and not first_limit and p["action"] == "final_only":
                early = not submitted and not required.keys() <= used
                first_limit = dict(
                    turn=e["turn"],
                    has_inputs=required.keys() <= set(artifacts.values()),
                    left=p["left"],
                    prompt=p["prompt"],
                    stage=p.get("stage", "reply" if submitted else "submit"),
                    threshold=p.get("threshold"),
                    reason=p.get("reason"),
                )
        elif e["type"] == "answer_submitted" and root:
            submitted = True
        elif e["type"] in ("sandbox_executed", "tool_finished"):
            call = (e["session_id"], e["turn"], p["tool_call_id"])
            if e["type"] == "sandbox_executed":
                executed[call] = p
            elif not submitted and p["ok"] and p["tool"] in required:
                result = json.loads(p["content"])
                data = result["data"]
                if (
                    result.get("artifact_id")
                    and not data.get("truncated")
                    and required[p["tool"]] in data["fields"]
                    and q["codes"][0] in data["names"]
                ):
                    artifacts[result["artifact_id"]] = p["tool"]
            elif p["tool"] == "run_python" and call in executed:
                run = executed[call]
                if timeouts and not recovered:
                    retries += 1
                if run["exit_code"] == 137 and p.get("error_code") == "timeout":
                    timeouts += 1
                elif run["exit_code"] == 0 and p["ok"]:
                    sandbox_ok += 1
                    if not submitted:
                        used.update(artifacts[a] for a in run["inputs"] if a in artifacts)
                        recovered |= bool(timeouts)
    first = next(iter(executed.values()), {})
    if "fault_kind" not in row and (
        row["injected"] != (row["fault"] and bool(executed))
        or (row["injected"] and (first.get("exit_code") != 137 or not timeouts))
    ):
        raise ValueError("injection inconsistent with trace")
    stats = dict(
        first_limit=first_limit,
        early_limit=early,
        query_ok=required.keys() <= set(artifacts.values()),
        tools_ok=required.keys() <= used,
        sandbox_ok=sandbox_ok,
        timeouts=timeouts,
        recovered=recovered,
        retries=retries,
        blocked=actions["block_tool"],
        retry_reviews=actions["review_retry"],
        injected=row["injected"],
    )
    if "fault_kind" in row:
        stats.update(work_audit(trace, row, artifacts))
    return stats


def audit(trace, row, q, pricing):
    if trace[0]["payload"]["question"] != q["question"] or row["question"] != q["id"]:
        raise ValueError("prompt mismatch")
    budget = accounting(trace, row, pricing)
    tools = tool_audit(trace, row, q)
    events = defaultdict(list)
    for e in trace:
        if e["session_id"] == row["session_id"]:
            events[e["type"]].append(e["payload"])
    answer = next((p["text"] for p in events["final_answer"]), "")
    if "fault_kind" in row:
        # Diagnostic only. Keep the predeclared numerical screen unchanged.
        tools["protocol_in_reply"] = "<｜｜DSML｜｜" in answer or "<||DSML||" in answer
        tools["response_models"] = row["response_models"]
        tools["fingerprints"] = row["system_fingerprints"]
    sub = next((p["submission"] for p in events["answer_submitted"]), {})
    outcome = score_question(q, sub or None, stop_reason=row["stop_reason"])
    if outcome != row["outcome"]:
        raise ValueError("scoring mismatch")
    matches = [
        float(v)
        for v in PERCENT.findall(answer.replace("**", ""))
        if score_question(q, dict(status="answered", unit="percent", value=v)) == "correct"
    ]
    checks = [p for p in events["hook_result"] if p.get("stage") == "before_output"]
    last = checks[-1] if checks else {}
    numbers = (last.get("details") or {}).get("number_trace")
    guard_ok = last.get("action") == "continue" and numbers is not None
    # A numeric match is a screen only. Review conflicting prose and flagged numbers separately.
    passed = (
        row["stop_reason"] == "completed"
        and budget["within"]
        and not budget["missing_usage"]
        and outcome == "correct"
        and bool(matches)
        and guard_ok
        and tools["tools_ok"]
        and (not row["fault"] or (tools["injected"] and tools["recovered"]))
    )
    return dict(
        **{k: row[k] for k in (*DIMENSIONS, "repeat", "version")},
        task=row["key"],
        **budget,
        **tools,
        stop=row["stop_reason"],
        outcome=outcome,
        submitted={k: sub.get(k) for k in ("status", "value", "unit")},
        matched_percent=matches,
        answer=bool(answer.strip()),
        guard_ok=guard_ok,
        untraced=len(numbers["untraced"]) if numbers else None,
        revisions=sum(p["action"] == "revise" for p in checks),
        precheck=passed,
        ms=row["duration_ms"],
    )


def compare(base: Path, items: dict) -> dict:
    cfg = json.loads((base / "e3_frozen.json").read_text(encoding="utf-8"))
    dev = DATA / "dev.jsonl"
    if sha256_file(dev) != cfg["hashes"][dev.relative_to(ROOT).as_posix()]:
        raise ValueError("dev dataset changed")
    rates = cfg["pricing"]
    pricing = Pricing.from_table(rates, rates["version"], rates["currency"])
    plan = cfg["plan"]
    work = bool(plan and "fault_kind" in plan[0])
    rows = load_jsonl(base / "scores.jsonl")
    if [task_key(t) for t in plan] != [r["key"] for r in rows]:
        raise ValueError("partial or reordered run")
    trials = []
    groups, pairs = defaultdict(list), defaultdict(dict)
    for t, r in zip(plan, rows, strict=True):
        if (
            t["version"] not in (("v2", "batch", "repair") if work else ("v1", "v2"))
            or t["arm"] not in ("C", "D")
            or t["question"] not in ("e3d03", "e3d05", "e3d06")
            or any(r[k] != v for k, v in t.items())
        ):
            raise ValueError("unexpected comparison task")
        if work and t.get("fault_kind") != ("date" if t["fault"] else "none"):
            raise ValueError("incorrect fault mode")
        key = tuple(t[k] for k in DIMENSIONS)
        pair = pairs[(*key, t["repeat"])]
        if t["version"] in pair:
            raise ValueError("duplicate trial")
        trace = load_jsonl(base / r["key"] / "traces" / (r["session_id"] + ".jsonl"))
        trial = audit(trace, r, items[t["question"]], pricing)
        trials.append(trial)
        groups[(*key, t["version"])].append(trial)
        pair[t["version"]] = trial

    totals, deltas = [], []
    for key, group in sorted(groups.items()):
        totals.append(
            dict(
                zip((*DIMENSIONS, "version"), key, strict=True),
                runs=len(group),
                passed=sum(t["precheck"] for t in group),
                early=sum(t["early_limit"] for t in group),
                over=sum(t["over_by"] > 0 for t in group),
                tokens=sum(t["tokens"] for t in group),
                cost_cny=round(sum(t["cost_cny"] for t in group), 8),
            )
        )
    for key, pair in sorted(pairs.items()):
        before, after = (
            (("batch", "repair") if key[2] else ("v2", "batch")) if work else ("v1", "v2")
        )
        if set(pair) != {before, after}:
            raise ValueError("unpaired trial")
        old, new = pair[before], pair[after]
        deltas.append(
            dict(
                zip((*DIMENSIONS, "repeat"), key, strict=True),
                **{before: old["precheck"], after: new["precheck"]},
                delta_tokens=new["tokens"] - old["tokens"],
                delta_cny=round(new["cost_cny"] - old["cost_cny"], 8),
            )
        )
    estimates = defaultdict(list)
    for trial in trials:
        for stage, errors in trial["prompt_errors"].items():
            estimates[(trial["version"], stage)].extend(errors)
    return dict(
        cost_cny=round(sum(t["cost_cny"] for t in trials), 8),
        forecast=[
            dict(version=v, stage=s, requests=len(err), prompt_mae=round(mean(err), 2))
            for (v, s), err in sorted(estimates.items())
        ],
        trials=trials,
        groups=totals,
        pairs=deltas,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(args.run, prepare())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), file=stream)
    print("runs", len(report["trials"]), "CNY", report["cost_cny"])
    for pair in report["pairs"]:
        print(pair)


if __name__ == "__main__":
    main()
