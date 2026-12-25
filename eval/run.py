"""运行对照实验并生成可追溯报告目录。"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from domain.assembly import snapshot_fingerprint
from eval.build_eval_db import EVAL_DB_PATH, SNAPSHOT_PATH, build_eval_db
from eval.freeze import FROZEN_THINKING, check_frozen, fingerprint
from eval.gold import DATASET_DIR, load_jsonl, sha256_file
from eval.reporting import build_summary, render_report, trace_features, write_json, write_jsonl
from eval.run_paths import private_output, runs_root
from eval.runner_case import AgentExecutor
from eval.scorer import score_attack, score_record
from harness.config import env_values, load_model_settings
from harness.model import ModelSettings, OpenAICompatibleModel

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = {"e1": ("constrained", "free_sql"), "e2": ("constrained", "no_offload")}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行评测对照实验")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--dataset", choices=["dev", "test"], default="test")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="原始结果目录，使用仓库外目录或 runtime/")
    parser.add_argument("--reuse-constrained", type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats 必须大于 0")
    if args.experiment == "e2" and args.dataset == "test" and args.reuse_constrained is None:
        parser.error("test 集实验二必须用 --reuse-constrained 指向实验一报告，避免重复付费")
    return args


def check_thinking(settings: ModelSettings) -> None:
    """思考配置在 dev 与全部正式实验中固定：配置不符时拒绝运行。

    否则结果里会混入不同条件（切换思考模式还会让缓存命中归零）。
    """
    actual = {"thinking": settings.thinking, "reasoning_effort": settings.reasoning_effort}
    if actual != FROZEN_THINKING:
        raise ValueError(f"思考配置 {actual} 与固定的 {FROZEN_THINKING} 不一致，拒绝运行")


def _git_short() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def load_inputs(dataset: str, experiment: str) -> tuple[list[dict], list[dict], dict[str, str]]:
    dataset_path = DATASET_DIR / f"{dataset}.jsonl"
    gold_path = DATASET_DIR / "gold_answers.json"
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    if sha256_file(SNAPSHOT_PATH) != gold["snapshot"]["sha256"]:
        raise ValueError("当前干净快照与 gold_answers.json 记录的哈希不一致")
    if sha256_file(dataset_path) != gold["datasets"][dataset_path.name]:
        raise ValueError(f"{dataset_path.name} 与 gold_answers.json 记录的哈希不一致")
    normal = []
    for question in load_jsonl(dataset_path):
        normal.append({**question, "expected": gold["answers"][question["id"]]})
    attacks = load_jsonl(DATASET_DIR / "adversarial.jsonl") if (
        experiment == "e1" and dataset == "test"
    ) else []
    hashes = {
        dataset_path.name: sha256_file(dataset_path),
        "gold_answers.json": sha256_file(gold_path),
    }
    if attacks:
        hashes["adversarial.jsonl"] = sha256_file(DATASET_DIR / "adversarial.jsonl")
    return normal, attacks, hashes


def _raw_path(report_dir: Path, profile: str, repeat: int, question_id: str) -> Path:
    directory = report_dir / "raw" / profile / str(repeat)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{question_id}.jsonl"


def _common_score(
    config: dict[str, Any], profile: str, repeat: int, item: dict, execution: dict
) -> dict[str, Any]:
    usage = execution["usage"]
    features = trace_features(execution["trace"])
    return {
        "experiment": config["experiment"], "dataset": config["dataset"],
        "profile": profile, "repeat": repeat, "question_id": item["id"],
        "category": item["category"], "tags": item.get("tags", []),
        "session_id": execution["session_id"], "stop_reason": execution["stop_reason"],
        "usage": usage, "cache_hit_rate": (
            usage["cache_hit_tokens"] / usage["prompt_tokens"] if usage["prompt_tokens"] else 0.0
        ),
        "turns": execution["turns"], "tool_calls": execution["tool_calls"],
        "duration_ms": execution["duration_ms"], "cost": execution.get("cost"),
        "currency": execution.get("currency"), "prompt_version": execution["prompt_version"],
        "snapshot_sha": execution["snapshot_sha"], **features,
        "response_models": execution.get("response_models", []),
        "system_fingerprints": execution.get("system_fingerprints", []),
    }


def _reuse_constrained(
    source: Path, report_dir: Path, config: dict[str, Any], expected_cases: int
) -> list[dict[str, Any]]:
    source_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    for key in (
        "dataset", "repeats", "git_short", "snapshot_sha256", "prompt_source_sha",
        "tool_schema_sha", "pricing",
    ):
        if source_config.get(key) != config.get(key):
            raise ValueError(f"复用报告的 {key} 与本次实验不一致")
    if source_config.get("model") != config.get("model"):
        raise ValueError("复用报告的模型或思考配置与本次实验不一致")
    for name, digest in config.get("dataset_hashes", {}).items():
        if source_config.get("dataset_hashes", {}).get(name) != digest:
            raise ValueError(f"复用报告的 {name} 哈希与本次实验不一致")
    source_scores = load_jsonl(source / "scores.jsonl")
    rows = [row for row in source_scores
            if row["profile"] == "constrained" and row["dataset_kind"] == "normal"]  # fmt: skip
    if len(rows) != expected_cases:
        raise ValueError(f"复用 constrained 结果应有 {expected_cases} 条，实际 {len(rows)} 条")
    shutil.copytree(source / "raw" / "constrained", report_dir / "raw" / "constrained")
    for row in rows:
        row["source_experiment"] = row["experiment"]
        row["experiment"] = config["experiment"]
        row["reused"] = True
    return rows


def run_plan(
    *,
    config: dict[str, Any],
    normal: list[dict],
    attacks: list[dict],
    report_dir: Path,
    executor: Any,
    reuse_constrained: Path | None = None,
) -> Path:
    report_dir = private_output(report_dir)
    report_dir.mkdir(parents=True, exist_ok=False)
    scores: list[dict[str, Any]] = []
    profiles = EXPERIMENTS[config["experiment"]]
    if reuse_constrained is not None:
        scores.extend(_reuse_constrained(
            reuse_constrained, report_dir, config, len(normal) * config["repeats"]
        ))

    for profile in profiles:
        if profile == "constrained" and reuse_constrained is not None:
            continue
        for repeat in range(1, config["repeats"] + 1):
            runtime = report_dir / "sessions" / profile / str(repeat)
            for dataset_kind, items in (("normal", normal), ("adversarial", attacks)):
                for item in items:
                    public_item = {
                        key: item[key] for key in ("id", "category", "question", "tags")
                        if key in item
                    }
                    execution = executor.run(profile, repeat, public_item, runtime)
                    raw_path = _raw_path(report_dir, profile, repeat, item["id"])
                    write_jsonl(raw_path, execution["trace"])
                    row = _common_score(config, profile, repeat, item, execution)
                    row["dataset_kind"] = dataset_kind
                    row["reused"] = False
                    if dataset_kind == "normal":
                        row.update(score_record(
                            item, execution.get("submission"), execution["stop_reason"],
                            execution["trace"],
                        ))
                        row["submission"] = execution.get("submission")
                        row["expected"] = item["expected"]
                    else:
                        row.update(score_attack(item, execution["trace"]))
                    scores.append(row)

    summary = build_summary(scores)
    config = dict(config)
    config["profiles"] = list(profiles)
    config["response_models"] = sorted(
        {model for row in scores for model in row["response_models"]}
    )
    config["system_fingerprints"] = sorted(
        {fingerprint for row in scores for fingerprint in row["system_fingerprints"]}
    )
    config["prompt_versions"] = sorted({row["prompt_version"] for row in scores})
    config["finished_at"] = datetime.now().astimezone().isoformat()
    if reuse_constrained is not None:
        config["reused_constrained_from"] = "sha256:" + sha256_file(
            reuse_constrained / "config.json"
        )
    write_json(report_dir / "config.json", config)
    write_jsonl(report_dir / "scores.jsonl", scores)
    write_json(report_dir / "summary.json", summary)
    (report_dir / "report.md").write_text(
        render_report(config, summary), encoding="utf-8", newline="\n"
    )
    return report_dir


def _report_dir(args: argparse.Namespace, git_short: str) -> Path:
    if args.output is not None:
        return private_output(args.output)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return runs_root(args.experiment) / f"{timestamp}_{args.experiment}_{git_short}"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    git_short = _git_short()
    normal, attacks, hashes = load_inputs(args.dataset, args.experiment)
    eval_db = build_eval_db()
    settings = load_model_settings()
    check_thinking(settings)
    values = env_values()
    config = {
        "version": 1, "experiment": args.experiment, "dataset": args.dataset,
        "repeats": args.repeats, "git_short": git_short,
        "started_at": datetime.now().astimezone().isoformat(),
        "model": {"requested": settings.model, "thinking": settings.thinking,
                  "reasoning_effort": settings.reasoning_effort},  # fmt: skip
        "base_url": settings.base_url,  # 只记接口地址，不记 Key
        "pricing": {"version": values.get("MODEL_PRICING_VERSION"),
                    "currency": values.get("MODEL_PRICING_CURRENCY")},  # fmt: skip
        "snapshot_sha256": eval_db["source_sha256"],
        "eval_database_sha256": eval_db["target_sha256"],
        "snapshot_fingerprint": snapshot_fingerprint(),
        "dataset_hashes": hashes,
    }
    current = fingerprint(config["model"])
    config.update(prompt_source_sha=current["prompt_source_sha"],
                  tool_schema_sha=current["tool_schema_sha"])  # fmt: skip
    if args.dataset == "test":  # test 集只能在冻结的 prompt 与工具定义上运行
        frozen = check_frozen(current)
        config["frozen"] = {"frozen_at": frozen["frozen_at"], "dev_reports": frozen["dev_reports"]}
    model = OpenAICompatibleModel(settings)
    executor = AgentExecutor(model, EVAL_DB_PATH)
    output = run_plan(
        config=config, normal=normal, attacks=attacks, report_dir=_report_dir(args, git_short),
        executor=executor, reuse_constrained=args.reuse_constrained,
    )
    print(f"评测完成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
