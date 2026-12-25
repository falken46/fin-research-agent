"""E3.2 固定 C 的批量探索，提交后在同一余额上独立生成两种无工具回复。"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, replace

from domain.assembly import new_session
from domain.final_answer import FinalCheck, verified_pb
from eval.e3 import (
    EVAL_DB_PATH,
    AgentExecutor,
    OpenAICompatibleModel,
    dump,
    freeze,
    load_jsonl,
    load_model_settings,
    persist,
    policy,
    prepare,
)
from eval.run_paths import private_output, runs_root
from eval.runner_case import load_trace, trace_cost
from eval.scorer import normalize_number
from harness.budget_probe import BudgetProbe, remaining
from harness.context import TOKENS_PER_CHAR, message_chars, validate_messages
from harness.events import JsonlTrace, emit
from harness.model import ModelError

MODES = ("full", "compact")
INSTRUCTION = (
    "提交阶段已结束。本轮只输出一句简短中文答复，不要调用工具或输出计划。"
    "只依据下列已核验事实，写公司名、股票代码、起止年份、按交易日计权的日度 PB "
    "与当年均值或中位数的严格比较方向、分子/分母和两位小数百分数。"
    "年份用起始年—终止年，代码只写一次。"
    "不要附加其他数字、等式或投资推断。\n"
)


def schedule():
    return [
        dict(
            key=f"{q}_{cap}_C_{rep}",
            question=q,
            cap=cap,
            repeat=rep,
            order=list(MODES if (i + rep) % 2 else reversed(MODES)),
        )
        for rep in (1, 2)
        for i, (q, cap) in enumerate(
            [("e3d05", 21000), ("e3d06", 28000), ("e3d06", 21000), ("e3d05", 28000)]
        )
    ]


def matches_proof(sub, proof):
    if not proof or not sub or sub.get("status") != "answered":
        return False
    try:
        value = normalize_number(sub.get("value"), sub.get("unit"), "percent")
    except ValueError:
        return False
    return abs(value - proof.value) <= 0.00501


def build_view(mode, s, question, proof):
    evidence = INSTRUCTION + proof.card()
    if mode == "full":
        view = copy.deepcopy(s.messages) + [dict(role="user", content=evidence)]
    elif mode == "compact":
        view = [dict(role="user", content=question + "\n\n" + evidence)]
    else:
        raise ValueError("unknown branch")
    if validate_messages(view):
        raise ValueError("invalid closing view")
    return view


def close(agent, parent, question, proof, mode, folder):
    """模型只看分支视图。两个检查器共用同一份提交时的原始工具证据。"""
    started = time.perf_counter()
    s = copy.deepcopy(parent)
    view = build_view(mode, s, question, proof)
    trace = JsonlTrace(folder / mode)
    hooks = replace(agent.hooks, before_output=[FinalCheck(proof), *agent.hooks.before_output])
    runner = replace(agent, events=trace, store=None, hooks=hooks)
    init_left = remaining(s)[0]
    emit(
        trace,
        s,
        "session_start",
        mode=mode,
        initial_balance=init_left,
        initial_turn=s.turn,
        initial_calls=s.budget.used_tool_calls,
        tools=[],
    )
    built_ms = round((time.perf_counter() - started) * 1000, 3)
    probe = BudgetProbe(output_reserve=512)
    stop = "output_blocked"
    answer = None
    for attempt in range(2):
        if s.turn >= s.budget.max_turns:
            stop = "max_turns"
            break
        estimate = int((len(runner.system_prompt) + message_chars(view)) * TOKENS_PER_CHAR)
        if remaining(s)[0] < estimate + 512:
            stop = "budget_exceeded"
            break
        s.turn += 1
        forecast = probe.start(trace, s, "revision" if attempt else "closing", estimate)
        emit(trace, s, "model_request", messages=len(view), tools=[])
        try:
            reply = runner.model.complete(system=runner.system_prompt, messages=view, tools=[])
        except ModelError:
            forecast.finish(trace, s, None)
            stop = "model_error"
            break
        runner._record(s, reply, len(view))
        forecast.finish(trace, s, reply.usage)
        if reply.usage.prompt_tokens <= 0:
            stop = "model_error"
            break
        if remaining(s)[0] < 0:
            stop = "budget_exceeded"
            break
        if reply.tool_calls:
            # 无工具阶段，连看似合法的调用也不能执行。
            emit(
                trace,
                s,
                "hook_result",
                stage="before_output",
                action="block",
                details={"final_check": {"issues": ["unexpected_tool_calls"]}},
            )
            break
        verdict = runner._before_output(reply.text, s)
        if verdict.action == "continue":
            answer = verdict.replacement or reply.text
            emit(trace, s, "final_answer", text=answer)
            stop = "completed"
            break
        # 仅在本机实验轨迹保存拒绝的草稿，便于区分错误和误拦。不得当作交付或加入改写请求。
        emit(trace, s, "closing_rejected", attempt=attempt + 1, text=reply.text)
        if verdict.action != "revise" or attempt or s.output_revisions:
            break
        s.output_revisions += 1
        # 不把错误正文或工具标记再次拼进请求。
        view = [
            *view,
            dict(role="user", content=f"<revision_request>{verdict.message}</revision_request>"),
        ]
    runner._finish(s, stop, answer)
    elapsed = round((time.perf_counter() - started) * 1000)
    events = load_trace(trace.path_of(s.id))
    cost, currency = trace_cost(events)
    if not any(e["type"] == "model_response" for e in events):
        cost, currency = 0.0, "CNY"
    if cost is None or currency != "CNY":
        raise ValueError("unpriced closing request")
    return dict(
        stop=stop,
        build_ms=built_ms,
        ms=elapsed,
        initial_balance=init_left,
        closing_tokens=init_left - remaining(s)[0],
        total_tokens=s.budget.used_tokens,
        cost=cost,
        turns=s.turn,
        revisions=s.output_revisions - parent.output_revisions,
    )


def trial(task, question, model, folder):
    cfg = policy("C", "batch")
    executor = AgentExecutor(
        model,
        EVAL_DB_PATH,
        policy=cfg,
        budget_probe=BudgetProbe(output_reserve=cfg.output, closing_tool=cfg.submit),
    )
    bundle = executor._bundle("constrained", task["repeat"], folder)
    agent = bundle.agent
    s = new_session(bundle)
    s.budget.max_session_tokens = task["cap"]
    s.enabled_tools = s.enabled_tools | {cfg.submit}
    t = time.perf_counter()
    result = agent.run(s, question, pause_on_submit=True)
    prefix_ms = round((time.perf_counter() - t) * 1000)
    events = load_trace(bundle.trace.path_of(s.id))
    cost, currency = trace_cost(events)
    if cost is None or currency != "CNY":
        raise ValueError("unpriced prefix")
    sub = agent.dispatcher.config["submissions"].get(s.id)
    start = time.perf_counter()
    proof = verified_pb(question, events, agent.dispatcher.artifacts)
    reason = None
    if result.stop_reason != "submitted":
        reason = result.stop_reason
    elif not proof:
        reason = "unverified_source"
    elif not matches_proof(sub, proof):
        reason = "submission_mismatch"
    elif s.budget.used_tokens > task["cap"] or s.budget.used_tool_calls > s.budget.max_tool_calls:
        reason = "budget_exceeded"
    verify_ms = round((time.perf_counter() - start) * 1000, 3)
    branches = {}
    if reason is None:
        for mode in task["order"]:
            branches[mode] = close(agent, s, question, proof, mode, folder)
    return dict(
        **task,
        session=s.id,
        reason=reason,
        prefix_tokens=s.budget.used_tokens,
        prefix_cost=cost,
        prefix_ms=prefix_ms,
        verify_ms=verify_ms,
        branches=branches,
        physical_cost=cost + sum(v["cost"] for v in branches.values()),
    )


def run(base, config, items, model):
    base = private_output(base)
    base.mkdir(parents=True, exist_ok=True)
    frozen = base / "e3_frozen.json"
    if not frozen.exists():
        if any(base.iterdir()):
            raise ValueError("nonempty directory")
        persist(frozen, dump(config) + "\n")
    if json.loads(frozen.read_text(encoding="utf-8")) != config:
        raise ValueError("freeze changed")
    scores = base / "scores.jsonl"
    rows = load_jsonl(scores) if scores.exists() else []
    plan = config["plan"]
    if [r["key"] for r in rows] != [t["key"] for t in plan[: len(rows)]]:
        raise ValueError("invalid resume order")
    for task in plan[len(rows) :]:
        if sum(r["physical_cost"] for r in rows) >= config["max_cny"]:
            break
        folder = base / task["key"]
        folder.mkdir()
        row = trial(task, items[task["question"]]["question"], model, folder)
        rows.append(row)
        persist(scores, "".join(dump(r) + "\n" for r in rows))
        print(
            task["key"],
            row["prefix_tokens"],
            row["reason"],
            row["physical_cost"],
            {k: (v["stop"], v["closing_tokens"]) for k, v in row["branches"].items()},
            flush=True,
        )
        if row["reason"] == "model_error" or any(
            b["stop"] == "model_error" for b in row["branches"].values()
        ):
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--run-id", default="closing01")
    parser.add_argument("--max-cny", type=float)
    args = parser.parse_args()
    items = prepare()
    print("E3.2 shared prefixes", len(schedule()), flush=True)
    if not args.live:
        return
    if not args.run_id.isalnum() or not args.max_cny or not 0 < args.max_cny <= 1:
        parser.error("use an alphanumeric run ID and --max-cny in (0,1]")
    settings = load_model_settings()
    cfg = freeze(settings, args.max_cny)
    cfg.update(plan=schedule(), policies=[asdict(policy("C", "batch"))], closing_reserve=512)
    run(runs_root() / args.run_id, cfg, items, OpenAICompatibleModel(settings))


if __name__ == "__main__":
    main()
