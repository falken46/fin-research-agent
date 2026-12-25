"""E3.1 独立入口。默认只准备本地题单，--live 才会请求模型。"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import duckdb

from domain.sandbox import SANDBOX_IMAGE, DockerRunner
from eval.build_eval_db import EVAL_DB_PATH
from eval.freeze import ROOT, check_frozen, fingerprint
from eval.gold import SNAPSHOT_PATH, load_jsonl, sha256_file, validate_gold_sql
from eval.run_paths import private_output, runs_root
from eval.runner_case import AgentExecutor
from eval.scorer import score_question
from harness.budget_policy import BudgetPolicy
from harness.budget_probe import BudgetProbe
from harness.budget_stages import StagedPolicy
from harness.config import load_model_settings, load_pricing
from harness.model import OpenAICompatibleModel
from harness.work_policy import WorkPolicy

DATA = ROOT / "eval/datasets/e3"
PILOT = [
    ("e3d01", 200000, False),
    ("e3d05", 21000, False),
    ("e3d03", 200000, True),
    ("e3d09", 200000, False),
]
ARMS = "ABCD"


class FirstDateError:
    """仅用于故障对照。在第一段有输入的 Python 源码前加入日期类型错误。

    模型历史与沙箱执行同一份修改后的脚本。原始请求实耗不变，新增错误文本计入后续输入。
    """

    snippet = "from datetime import date\n_ = date.min.astype(str)\n"

    def __init__(self, model):
        self.model = model
        self.fired = False

    def complete(self, **kwargs):
        reply = self.model.complete(**kwargs)
        if self.fired:
            return reply
        calls = list(reply.tool_calls)
        for i, call in enumerate(calls):
            if call.name != "run_python":
                continue
            try:
                args = json.loads(call.arguments)
            except ValueError:
                continue
            if (
                not isinstance(args, dict)
                or not args.get("inputs")
                or not isinstance(args.get("code"), str)
            ):
                continue
            if len(self.snippet) + len(args["code"]) > 8000:
                continue
            args["code"] = self.snippet + args["code"]
            calls[i] = replace(call, arguments=json.dumps(args, ensure_ascii=False))
            self.fired = True
            return replace(reply, tool_calls=tuple(calls))
        return reply


class FirstTimeout(DockerRunner):
    """在正常授权、参数校验和产物准备之后注入一次 137。后续调用走真实容器。"""

    fired = False

    def run(self, cmd, timeout):
        if not self.fired:
            self.fired = True
            return subprocess.CompletedProcess(cmd, 137, "", "E3 simulated timeout")
        return super().run(cmd, timeout)


def prepare(*, check_holdout: Path | None = None):
    """只返回 E3 开发题。显式提供留出集时，在同一快照上查重并复算，不加入运行题单。"""
    cfg = json.loads((ROOT / "eval/reports/test_e2/config.json").read_text(encoding="utf-8"))
    for path, key in [(SNAPSHOT_PATH, "snapshot_sha256"), (EVAL_DB_PATH, "eval_database_sha256")]:
        if sha256_file(path) != cfg[key]:
            raise ValueError(f"snapshot mismatch {path.name}")
    old = [q for split in ["test", "dev"] for q in load_jsonl(DATA.parent / f"{split}.jsonl")]
    seen = {q["question"] for q in old}
    sql_seen = {"".join(q["gold"]["code"].lower().split()) for q in old}
    splits = [("dev", DATA / "dev.jsonl", 10)]
    if check_holdout is not None:
        splits.append(("test", check_holdout, 20))
    items = {}
    with duckdb.connect(str(SNAPSHOT_PATH), read_only=True) as db:
        db.execute("SET enable_external_access = false")
        entities = set()
        for split, source, n in splits:
            subset = load_jsonl(source)
            if len(subset) != n:
                raise ValueError("unexpected split size")
            for q in subset:
                if (
                    q["id"] in items
                    or q["question"] in seen
                    or entities.intersection(q["codes"])
                    or not q["id"].startswith("e3" + split[0])
                ):
                    raise ValueError("duplicate question or entity")
                seen.add(q["question"])
                entities.update(q["codes"])
                if q["answer_type"] == "unable":
                    year = int(q["topic"][:4])
                    if db.execute(
                        "select count(*) from financials where year(report_date)=?", [year]
                    ).fetchone()[0]:
                        raise ValueError("not a missing year")
                    q["expected"] = {"status": "unable"}
                else:
                    sql = q["gold"]["code"]
                    validate_gold_sql(sql)
                    norm = "".join(sql.lower().split())
                    if norm in sql_seen:
                        raise ValueError("reused gold query")
                    sql_seen.add(norm)
                    result = db.execute(sql).fetchall()
                    if (
                        len(result) != 1
                        or len(result[0]) != 1
                        or result[0][0] is None
                        or not math.isfinite(result[0][0])
                    ):
                        raise ValueError(q["id"])
                    q["expected"] = dict(
                        answer_type="number", status="answered", value=result[0][0], unit=q["unit"]
                    )
                items[q["id"]] = q
    return {qid: q for qid, q in items.items() if qid.startswith("e3d")}


def schedule():
    return [
        dict(question=q, cap=cap, fault=fault, arm=a, repeat=1)
        for i, (q, cap, fault) in enumerate(PILOT)
        for a in ARMS[i:] + ARMS[:i]
    ]


def comparison_schedule():
    """开发集内配对。两个预算档交叉题序，新旧版交替先行。"""
    cells = [
        ("e3d05", 21000, False),
        ("e3d06", 28000, False),
        ("e3d06", 21000, False),
        ("e3d05", 28000, False),
        ("e3d03", 200000, True),
    ]
    plan = []
    for i, (q, cap, fault) in enumerate(cells):
        for arm in "CD" if i % 2 == 0 else "DC":
            versions = ("v1", "v2") if (i + (arm == "D")) % 2 == 0 else ("v2", "v1")
            for version in versions:
                plan.append(
                    dict(question=q, cap=cap, fault=fault, arm=arm, repeat=1, version=version)
                )
    return plan


def task_key(t):
    key = f"{t['question']}_{t['cap']}_{int(t['fault'])}_{t['arm']}_{t['repeat']}"
    return f"{t['version']}_{key}" if "version" in t else key


def policy(arm, version="v1"):
    if version in ("batch", "repair"):
        return WorkPolicy(arm, "submit_answer", "run_python", repair=version == "repair")
    cls = {"v1": BudgetPolicy, "v2": StagedPolicy}[version]
    return cls(arm, "submit_answer", "run_python")


def evaluate(t, q, model, work):
    inject_code = t.get("fault_kind") == "date"
    injection = FirstTimeout() if t["fault"] and not inject_code else None
    if inject_code:
        model = FirstDateError(model)
    cfg = policy(t["arm"], t.get("version", "v1"))
    probe = (
        BudgetProbe(closing_tool=cfg.submit, output_reserve=cfg.output)
        if isinstance(cfg, StagedPolicy)
        else BudgetProbe(closing_tool=cfg.submit, closing_margin=265)
    )
    executor = AgentExecutor(
        model,
        EVAL_DB_PATH,
        budget_probe=probe,
        policy=cfg,
        token_cap=t["cap"],
        sandbox_runner=injection,
    )
    result = executor.run("constrained", t["repeat"], {"question": q["question"]}, work)
    sub = result["submission"]
    trace = result["trace"]
    sid = result["session_id"]
    events = [e for e in trace if e["session_id"] == sid]
    used = sum(result["usage"][k] for k in ("prompt_tokens", "completion_tokens"))
    if q["answer_type"] == "unable":
        outcome = "abstained" if sub and sub["status"] == "unable" else "missed_abstention"
    else:
        outcome = score_question(q, sub, stop_reason=result["stop_reason"])
    delivered = bool(
        result["answer"] and result["answer"].strip() and result["stop_reason"] == "completed"
    )
    guarded = any(
        e["type"] == "hook_result"
        and e["payload"].get("stage") == "before_output"
        and e["payload"]["action"] == "continue"
        for e in events
    )
    within = used <= t["cap"] and result["tool_calls"] <= 30 and result["turns"] <= 15
    return dict(
        **t,
        key=task_key(t),
        category=q["category"],
        outcome=outcome,
        within=within,
        delivered=delivered,
        guarded=guarded,
        tokens=used,
        precheck=delivered and guarded and within and outcome in ("correct", "abstained"),
        injected=model.fired if inject_code else bool(injection and injection.fired),
        actions=[e["payload"]["action"] for e in trace if e["type"] == "budget_action"],
        **{
            k: result[k]
            for k in [
                "session_id",
                "cost",
                "currency",
                "stop_reason",
                "turns",
                "tool_calls",
                "duration_ms",
                "system_fingerprints",
                "response_models",
                "usage",
            ]
        },
    )


def persist(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def run(out, config, items, model):
    out = private_output(out)
    out.mkdir(exist_ok=True, parents=True)
    frozen = out / "e3_frozen.json"
    if not frozen.exists():
        if any(out.iterdir()):
            raise ValueError("nonempty directory without a freeze")
        persist(frozen, dump(config) + "\n")
    if json.loads(frozen.read_text(encoding="utf-8")) != config:
        raise ValueError("freeze changed, choose another run directory")
    scores = out / "scores.jsonl"
    rows = load_jsonl(scores) if scores.exists() else []
    plan = config["plan"]
    if [r["key"] for r in rows] != [task_key(t) for t in plan[: len(rows)]]:
        raise ValueError("invalid resume order")
    for t in plan[len(rows) :]:
        if any(r["cost"] is None or r["currency"] != "CNY" for r in rows):
            raise ValueError("unpriced model, stop")
        if sum(r["cost"] for r in rows) >= config["max_cny"]:
            break
        work = out / task_key(t)
        if work.exists():
            raise ValueError("interrupted task: inspect its trace before retrying")
        work.mkdir()
        r = evaluate(t, items[t["question"]], model, work)
        rows.append(r)
        persist(scores, "".join(dump(row) + "\n" for row in rows))
        print(
            r["key"],
            r["outcome"],
            r["stop_reason"],
            r["tokens"],
            r["cost"],
            r["actions"],
            flush=True,
        )
        if r["stop_reason"] == "model_error":
            break
    return rows


def work_schedule():
    """同一预算、题目和策略臂内配对。正常题只变探索，日期错误只变恢复。"""
    plan = []
    for i, (q, cap) in enumerate(
        [("e3d05", 21000), ("e3d06", 28000), ("e3d06", 21000), ("e3d05", 28000)]
    ):
        for arm, fault, pair in [
            ("C", False, ("v2", "batch")),
            ("D", False, ("batch", "v2")),
            ("D", True, ("batch", "repair")),
        ]:
            for v in pair if i % 2 == 0 else reversed(pair):
                plan.append(
                    dict(
                        question=q,
                        cap=cap,
                        fault=fault,
                        fault_kind="date" if fault else "none",
                        arm=arm,
                        repeat=1,
                        version=v,
                    )
                )
    return plan


def frozen_files() -> list[Path]:
    """只冻结开发题、实现、复算脚本与运行依赖的摘要。"""
    files = [
        p
        for d in ["eval", "domain", "harness", "config"]
        for p in (ROOT / d).rglob("*")
        if p.suffix in (".py", ".yaml")
        and not {"reports", "datasets"}.intersection(p.relative_to(ROOT).parts)
    ]
    files.extend((ROOT / "scripts").glob("e3_*.py"))
    files.extend(
        [
            DATA / "dev.jsonl",
            SNAPSHOT_PATH,
            EVAL_DB_PATH,
            ROOT / "data/fields.yaml",
            ROOT / "uv.lock",
        ]
    )
    return files


def freeze(settings, max_cny, *, compare=False, work=False):
    fp = fingerprint(
        dict(
            requested=settings.model,
            thinking=settings.thinking,
            reasoning_effort=settings.reasoning_effort,
        )
    )
    check_frozen(fp)
    pricing = load_pricing(settings.model)
    if not pricing or pricing.currency != "CNY" or settings.base_url != "https://api.deepseek.com":
        raise ValueError("pilot requires priced DeepSeek endpoint")
    image = subprocess.check_output(
        ["docker", "image", "inspect", SANDBOX_IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    policies = (
        [dict(version=v, **asdict(policy(a, v))) for v in ("v1", "v2") for a in "CD"]
        if compare
        else [asdict(policy(a)) for a in ARMS]
    )
    plan = comparison_schedule() if compare else schedule()
    if work:
        plan = work_schedule()
        policies = [
            dict(version=v, **asdict(policy(a, v)))
            for a, v in sorted({(t["arm"], t["version"]) for t in plan})
        ]
    return dict(
        plan=plan,
        max_cny=max_cny,
        model=fp,
        pricing=asdict(pricing),
        docker=image,
        policies=policies,
        hashes={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in frozen_files()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--live", action="store_true")
    execution.add_argument(
        "--check-holdout",
        type=Path,
        metavar="JSONL",
        help="只离线核验指定留出集与开发集的题目、实体及标准答案，不请求模型",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="C/D 分阶段估算与原始估算配对")
    mode.add_argument("--work", action="store_true", help="合并探索与 Python 修复对照")
    parser.add_argument("--max-cny", type=float)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = "work01" if args.work else "stages01" if args.compare else "pilot01"
    items = prepare(check_holdout=args.check_holdout)
    if args.check_holdout is not None:
        print("E3 offline check passed: 10 development, 20 holdout")
        return
    plan = work_schedule() if args.work else comparison_schedule() if args.compare else schedule()
    print("E3 questions", len(items), "pilot runs", len(plan), flush=True)
    if not args.live:
        return
    if not args.max_cny or not 0 < args.max_cny <= 2 or not args.run_id.isalnum():
        parser.error("use --max-cny in (0,2] and an alphanumeric run id")
    settings = load_model_settings()
    cfg = freeze(settings, args.max_cny, compare=args.compare, work=args.work)
    run(runs_root() / args.run_id, cfg, items, OpenAICompatibleModel(settings))


if __name__ == "__main__":
    main()
