"""Export an offline fin-bundle-v1 using a field allowlist. Never export a raw trace.

Run from the repository root: python -m eval.fin_bundle TRACE.jsonl NEW_DIRECTORY
Only independently reviewed strings may be supplied as task and answer. Without those
inputs the texts are withheld. Do not publish a bundle without a separate privacy review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Mapping
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

EVENTS = {
    "session_start",
    "resume_decision",
    "resume_result",
    "budget_forecast",
    "budget_actual",
    "budget_tool",
    "budget_action",
    "model_request",
    "model_response",
    "tool_call_proposed",
    "arg_validation_failed",
    "policy_decision",
    "approval_requested",
    "approval_resolved",
    "tool_started",
    "tool_finished",
    "tool_reconciled",
    "sql_attempted",
    "sql_executed",
    "answer_submitted",
    "report_exported",
    "sandbox_executed",
    "artifact_created",
    "plan_updated",
    "skill_loaded",
    "subagent_started",
    "subagent_finished",
    "hook_result",
    "compaction",
    "closing_rejected",
    "final_answer",
    "error",
    "session_end",
}
TOOLS = {
    "query_financials",
    "query_prices",
    "query_valuation",
    "submit_answer",
    "export_report",
    "list_stocks",
    "run_python",
    "load_skill",
    "todo_write",
    "todo_update",
    "spawn_subagent",
    "query_sql",
    "inspect_artifact",
    "read_artifact",
    "other",
}
METRICS = (
    "revenue",
    "net_profit_parent",
    "gross_margin",
    "net_margin",
    "roe_weighted",
    "roe_diluted",
    "debt_to_asset",
    "operating_cash_flow",
    "eps_basic",
)
PHASES = {
    "untracked",
    "ready",
    "summary_pending",
    "summary_done",
    "model_pending",
    "tools_pending",
    "tool_pending",
    "waiting_approval",
    "tools_done",
    "output_check",
    "revising",
    "output_ready",
    "completed",
    "stopped",
}
ACTIONS = {
    "review",
    "prepare_turn",
    "prepare_request",
    "dispatch_tool",
    "await_approval",
    "finish_round",
    "check_output",
    "prepare_revision",
    "finish_output",
    "done",
    "stop",
    "request_approval",
    "check_receipt",
    "resume_child",
    "resume_batch",
}
REASONS = {
    "untracked",
    "unconfirmed",
    "approval_required",
    "terminal",
    "linked_budget",
    "missing_contract",
    "unsupported_controller",
    "runtime_changed",
    "checkpoint",
    "approval_requested",
    "receipt_pending",
    "child_checkpoint",
    "family_checkpoint",
    "missing_binding",
}
RESULTS = {
    "completed",
    "submitted",
    "max_turns",
    "budget_exceeded",
    "model_error",
    "cancelled",
    "awaiting_approval",
    "output_blocked",
    "needs_review",
}
STAGES = {"before_tool", "after_tool", "before_output"}
ERRORS = {
    "invalid_arguments",
    "tool_not_available",
    "permission_denied",
    "approval_rejected",
    "blocked_by_hook",
    "tool_error",
    "timeout",
    "unknown_skill",
    "subagent_incomplete",
}
BUDGET_ACTIONS = {"continue", "shrink", "final_only", "review_retry", "block_tool", "stop", "retry"}
NUMBER = re.compile(r"[-−]?[0-9][0-9,]*(?:\.[0-9]+)?\s*(?:亿元|万元|元/股|元|个百分点|%|％|倍)")
UNSAFE = re.compile(
    r"""(?i)(?:[a-z]:[\\/]|\\\\|/(?:home|users|root|var|mnt|tmp|etc)/|(?:https?|file)://|bearer\s|api[_-]?key|secret|token\s*[:=]|password|sk-[a-z0-9_-]{8,}|call_[\w-]+|\b\d{8}-\d{6}-[a-z0-9]+|</?(?:think|budget|reasoning|system)|(?:reasoning|[a-z_]*label|answer_key|arm|strategy|root_cause)\s*["']?\s*[:=])"""
)


def _fields(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def _invalid_number(_):
    raise ValueError("non-finite number")


def _parse(raw):
    return json.loads(
        raw, parse_float=Decimal, parse_constant=_invalid_number, object_pairs_hook=_fields
    )


def _object(v):
    if not isinstance(v, Mapping):
        raise ValueError("expected object")
    return v


def _id(v):
    if type(v) is not str or not v.strip():
        raise ValueError("missing identifier")
    return v


def _number(v, minimum=None):
    if type(v) is not int or minimum is not None and v < minimum:
        raise ValueError("invalid count")
    return v


def _enum(v, choices):
    if type(v) is not str or v not in choices:
        raise ValueError("unsupported event value")
    return v


def _reviewed(v):
    if v is not None and (not _id(v) or UNSAFE.search(v) or "\0" in v):
        raise ValueError("unsafe reviewed text")
    return v


def _metric(v):
    if v is None:
        return None
    if type(v) not in (str, int, Decimal):
        raise ValueError("use exact JSON decimals")
    try:
        d = Decimal(v)
    except InvalidOperation as exc:
        raise ValueError("invalid financial metric") from exc
    if not d.is_finite():
        raise ValueError("non-finite financial metric")
    return str(d)


def _financials(raw, entities):
    payload = _object(_parse(raw)) if isinstance(raw, str) else _object(raw)
    rows = _object(payload.get("data") or {}).get("rows")
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError("invalid financial rows")
    result = []
    for row in rows:
        code = _id(_object(row).get("code"))
        alias = entities.setdefault(code, f"e{len(entities) + 1}")
        day = date.fromisoformat(_id(row.get("report_date"))).isoformat()
        metrics = {key: _metric(row[key]) for key in METRICS if key in row}
        if not metrics:
            raise ValueError("no approved metric fields")
        result.append(dict(entity=alias, report_date=day, **metrics))
    return result


def _check(index, raw):
    def numbers(field):
        records = raw.get(field)
        if not isinstance(records, list):
            raise ValueError("invalid number trace")
        values = [_id(_object(obj).get("text")) for obj in records]
        if any(not NUMBER.fullmatch(value) for value in values):
            raise ValueError("unsafe number trace")
        return values

    traced, untraced = numbers("traced"), numbers("untraced")
    checked = _number(raw.get("checked"), 0)
    if checked != len(traced) + len(untraced):
        raise ValueError("inconsistent number trace")
    return dict(index=index, checked=checked, traced=traced, untraced=untraced)


def _checkpoint(i, kind, x):
    res = x.get("result")
    if kind == "resume_decision" and res is not None:
        raise ValueError("premature result")
    if kind == "resume_result":
        res = _enum(res, RESULTS)
    return dict(
        index=i,
        phase=_enum(x.get("phase"), PHASES),
        action=_enum(x.get("action"), ACTIONS),
        reason=_enum(x.get("reason"), REASONS),
        remaining_tokens=_number(x.get("remaining_tokens")),
        remaining_tools=_number(x.get("remaining_tools")),
        result=res,
    )


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def export_fin_bundle(
    events: Iterable[Mapping[str, Any]],
    destination: Path,
    *,
    reviewed_question: str | None = None,
    reviewed_answer: str | None = None,
) -> dict:
    """Validate the entire stream before creating a new private directory."""
    question = _reviewed(reviewed_question)
    answer = _reviewed(reviewed_answer)
    ids, parents, last, entities, calls, requests, children = {}, {}, {}, {}, {}, {}, {}
    pending, tool_names = set(), {}
    trace, financials, checks, checkpoints = [], [], [], []
    missing = set()
    if question is None:
        missing.add("question")
    if answer is None:
        missing.add("answer")
    snapshot = None
    for i, event in enumerate(events, 1):
        kind = _enum(_object(event).get("type"), EVENTS)
        payload = _object(event.get("payload"))
        sid = _id(event.get("session_id"))
        if "parent_session_id" not in event:
            raise ValueError("missing parent key")
        pid = event["parent_session_id"]
        if pid is not None:
            if _id(pid) not in last or parents[pid] is not None or pid == sid:
                raise ValueError("invalid parent session")
        elif last and sid not in last:
            raise ValueError("more than one root session")
        if children.get(sid, pid) != pid or parents.setdefault(sid, pid) != pid:
            raise ValueError("inconsistent parent session")
        seq = _number(event.get("seq"), 1)
        if seq != last.get(sid, 0) + 1:
            raise ValueError("missing, repeated or unordered event")
        last[sid] = seq
        alias = ids.setdefault(sid, f"s{len(ids) + 1}")
        item = dict(
            index=i,
            session_id=alias,
            parent_session_id=ids.get(pid),
            seq=seq,
            turn=_number(event.get("turn"), 0),
            type=kind,
        )
        trace.append(item)
        if kind in ("subagent_started", "subagent_finished"):
            child = _id(payload.get("child_session_id"))
            if parents[sid] is not None or child == sid or children.setdefault(child, sid) != sid:
                raise ValueError("invalid subagent link")
            item["child_id"] = ids.setdefault(child, f"s{len(ids) + 1}")
        if "tool" in payload:
            tool = _id(payload["tool"])
            item["tool"] = tool if tool in TOOLS else "other"
        if "tool_call_id" in payload:
            ref = (sid, item["turn"], _id(payload["tool_call_id"]))
            item["call_id"] = calls.setdefault(ref, f"c{len(calls) + 1}")
            if "tool" in item and tool_names.setdefault(ref, payload["tool"]) != payload["tool"]:
                raise ValueError("tool changed for the same call")
        if kind == "session_start":
            val = payload.get("snapshot_sha")
            if not val:
                missing.add("snapshot")
            else:
                fp = hashlib.sha256(_id(val).encode()).hexdigest()
                if snapshot is not None and snapshot != fp:
                    raise ValueError("conflicting snapshots")
                snapshot = fp
        elif kind in ("budget_forecast", "budget_actual"):
            key = (sid, _id(payload.get("request_id")))
            if kind == "budget_forecast":
                if key in requests or sid in pending:
                    raise ValueError("repeated or overlapping budget forecast")
                pending.add(sid)
                q = dict(
                    request_id=f"q{len(requests) + 1}",
                    forecast=i,
                    remaining_tokens=_number(payload.get("remaining_tokens")),
                    prompt=_number(payload.get("prompt"), 0),
                    estimate=_number(payload.get("estimate"), 0),
                )
                requests[key] = q
            else:
                q = requests.get(key)
                if not q or "actual" in q:
                    raise ValueError("orphan or repeated budget actual")
                prompt = payload.get("prompt")
                output = payload.get("output")
                if prompt is None and output is None:
                    missing.add("budget")
                else:
                    _number(prompt, 0)
                    _number(output, 0)
                total = prompt + output if prompt is not None else None
                for field, delta in (
                    (
                        "over_by",
                        max(0, total - q["remaining_tokens"]) if total is not None else None,
                    ),
                    ("prompt_error", prompt - q["prompt"] if prompt is not None else None),
                    ("total_error", total - q["estimate"] if total is not None else None),
                ):
                    if field in payload and (
                        type(payload[field]) is not type(delta) or payload[field] != delta
                    ):
                        raise ValueError("inconsistent budget diagnostic")
                pending.remove(sid)
                q.update(actual=i, actual_prompt=prompt, output=output)
        elif kind == "budget_action":
            item["action"] = _enum(payload.get("action"), BUDGET_ACTIONS)
        elif kind == "tool_finished":
            ok = payload.get("ok")
            if not item.get("tool") or type(ok) is not bool:
                raise ValueError("invalid tool result")
            item["ok"] = ok
            if payload.get("error_code") is not None:
                if ok:
                    raise ValueError("contradictory tool result")
                item["error_code"] = _enum(payload["error_code"], ERRORS)
            if ok and item["tool"] == "query_financials":
                rows = _financials(payload.get("content") or {}, entities)
                if not rows:
                    missing.add("financials")
                financials.append(dict(index=i, rows=rows))
        elif kind == "hook_result":
            item["stage"] = _enum(payload.get("stage"), STAGES)
            if item["stage"] == "before_output":
                fact = _object(payload.get("details") or {}).get("number_trace")
                if fact is None:
                    missing.add("number_checks")
                else:
                    checks.append(_check(i, _object(fact)))
        elif kind in ("resume_decision", "resume_result"):
            checkpoints.append(_checkpoint(i, kind, payload))
        elif kind == "tool_reconciled":
            if "tool" not in item or "call_id" not in item:
                raise ValueError("unlinked receipt")
            item["decision"] = _enum(payload.get("decision"), {"verified", "rejected"})
    if not trace or set(ids) != set(last):
        raise ValueError("empty stream or absent child")
    budget = list(requests.values())
    if pending:
        raise ValueError("missing budget actual")
    if "snapshot" in missing:
        snapshot = None
    for value, label in (
        (budget, "budget"),
        (checks, "number_checks"),
        (financials, "financials"),
        (checkpoints, "checkpoints"),
        (snapshot, "snapshot"),
    ):
        if not value:
            missing.add(label)
    contents = {
        "task.json": _encode(dict(question=question)),
        "answer.md": answer or "",
        "trace.jsonl": "".join(map(_encode, trace)),
        "budget.json": _encode(budget),
        "checkpoints.jsonl": "".join(map(_encode, checkpoints)),
        "evidence.json": _encode(dict(financials=financials, number_checks=checks)),
    }
    counts = dict(
        events=len(trace),
        sessions=len(last),
        budget_pairs=len(budget),
        queries=len(financials),
        rows=sum(len(g["rows"]) for g in financials),
        checks=len(checks),
        checkpoints=len(checkpoints),
    )
    manifest = dict(
        version="fin-bundle-v1",
        run_id=uuid.uuid4().hex,
        snapshot=snapshot,
        missing=sorted(missing),
        counts=counts,
        sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in contents.items()},
    )
    destination.mkdir(parents=True, exist_ok=False)
    # Publish the manifest last. Without it an interrupted export cannot be imported.
    for name, text in [*contents.items(), ("manifest.json", _encode(manifest))]:
        with (destination / name).open("xb") as f:
            f.write(text.encode())
    return manifest


def export_file(source: Path, destination: Path) -> dict:
    with source.open(encoding="utf-8-sig") as stream:
        return export_fin_bundle((_parse(line) for line in stream), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_file(args.trace, args.directory)["counts"]))
