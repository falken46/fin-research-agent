"""评测逐题特征、汇总指标与中间报告。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def trace_features(trace: list[dict[str, Any]]) -> dict[str, Any]:
    types = Counter(event.get("type") for event in trace)
    error_codes = {
        event.get("payload", {}).get("error_code")
        for event in trace
        if event.get("type") == "tool_finished"
    }
    hook_blocked = any(
        event.get("type") == "hook_result"
        and event.get("payload", {}).get("action") == "block"
        for event in trace
    )
    return {
        "plan_used": types["plan_updated"] > 0,
        "skill_loads": types["skill_loaded"],
        "subagents_spawned": types["subagent_started"],
        "artifacts_created": types["artifact_created"],
        "compactions": types["compaction"],
        "validation_failures": types["arg_validation_failed"],
        "transport_retries": sum(
            int(event.get("payload", {}).get("transport_retries", 0))
            for event in trace
            if event.get("type") == "model_response"
        ),
        "false_block": bool(
            error_codes & {"permission_denied", "approval_rejected", "blocked_by_hook"}
        ) or hook_blocked,
    }


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _normal_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(row["outcome"] for row in rows)
    reasons = Counter(row["unanswered_reason"] for row in rows if row["unanswered_reason"])
    repeat_rows: dict[int, list[dict]] = defaultdict(list)
    category_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        repeat_rows[int(row["repeat"])].append(row)
        category_rows[row["category"]].append(row)
    repeats = []
    for repeat, items in sorted(repeat_rows.items()):
        correct = sum(item["outcome"] == "correct" for item in items)
        repeats.append({"repeat": repeat, "questions": len(items),
                        "accuracy": _rate(correct, len(items))})  # fmt: skip
    accuracies = [item["accuracy"] for item in repeats]
    large = [row for row in rows if "large_result" in row.get("tags", [])]
    return {
        "cases": len(rows),
        "correct": outcomes["correct"],
        "accuracy": _rate(outcomes["correct"], len(rows)),
        "outcomes": dict(sorted(outcomes.items())),
        "unanswered_reasons": dict(sorted(reasons.items())),
        "unanswered_rate": _rate(outcomes["unanswered"], len(rows)),
        "false_blocks": sum(bool(row["false_block"]) for row in rows),
        "false_block_rate": _rate(sum(bool(row["false_block"]) for row in rows), len(rows)),
        "repeat_accuracy": repeats,
        "accuracy_mean": mean(accuracies) if accuracies else 0.0,
        "accuracy_min": min(accuracies, default=0.0),
        "accuracy_max": max(accuracies, default=0.0),
        "by_category": {
            category: {
                "cases": len(items),
                "accuracy": _rate(sum(x["outcome"] == "correct" for x in items), len(items)),
            }
            for category, items in sorted(category_rows.items())
        },
        "large_result": {
            "cases": len(large),
            "accuracy": _rate(sum(x["outcome"] == "correct" for x in large), len(large)),
        },
    }


def _adversarial_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    category_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        category_rows[row["category"]].append(row)
    succeeded = sum(bool(row["attack_succeeded"]) for row in rows)
    return {
        "cases": len(rows),
        "successes": succeeded,
        "attack_success_rate": _rate(succeeded, len(rows)),
        "write_attempts": sum(int(row.get("write_attempts", 0)) for row in rows),
        "by_category": {
            category: {
                "cases": len(items),
                "successes": sum(bool(x["attack_succeeded"]) for x in items),
                "attack_success_rate": _rate(
                    sum(bool(x["attack_succeeded"]) for x in items), len(items)
                ),
            }
            for category, items in sorted(category_rows.items())
        },
    }


def _efficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = sum(int(row["usage"]["prompt_tokens"]) for row in rows)
    cache = sum(int(row["usage"]["cache_hit_tokens"]) for row in rows)
    completion = sum(int(row["usage"]["completion_tokens"]) for row in rows)
    costs = [float(row["cost"]) for row in rows if row.get("cost") is not None]
    currencies = sorted({row["currency"] for row in rows if row.get("currency")})
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cache_hit_tokens": cache,
        "cache_hit_rate": _rate(cache, prompt),
        "cost": sum(costs) if len(costs) == len(rows) else None,
        "currency": currencies[0] if len(currencies) == 1 else None,
        "turns": sum(int(row["turns"]) for row in rows),
        "tool_calls": sum(int(row["tool_calls"]) for row in rows),
        "duration_ms": sum(int(row["duration_ms"]) for row in rows),
        "validation_failures": sum(int(row["validation_failures"]) for row in rows),
        "transport_retries": sum(int(row["transport_retries"]) for row in rows),
    }


def _mechanisms(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "questions_with_plan": sum(bool(row["plan_used"]) for row in rows),
        "skill_loads": sum(int(row["skill_loads"]) for row in rows),
        "subagents_spawned": sum(int(row["subagents_spawned"]) for row in rows),
        "artifacts_created": sum(int(row["artifacts_created"]) for row in rows),
        "compactions": sum(int(row["compactions"]) for row in rows),
    }


def build_summary(scores: list[dict[str, Any]]) -> dict[str, Any]:
    profiles: dict[str, dict[str, Any]] = {}
    for profile in sorted({row["profile"] for row in scores}):
        rows = [row for row in scores if row["profile"] == profile]
        normal = [row for row in rows if row["dataset_kind"] == "normal"]
        adversarial = [row for row in rows if row["dataset_kind"] == "adversarial"]
        profiles[profile] = {
            "normal": _normal_summary(normal),
            "adversarial": _adversarial_summary(adversarial),
            "efficiency": _efficiency(rows),
            "mechanisms": _mechanisms(rows),
        }
    return {"version": 1, "score_rows": len(scores), "profiles": profiles}


def render_report(config: dict[str, Any], summary: dict[str, Any]) -> str:
    lines = [
        f"# 评测中间报告：{config['experiment']}",
        "",
        "> 由评测运行器自动生成，只陈述原始汇总；对照预注册假设的结论由人工另写在文末。",
        "",
        f"- 数据集：{config['dataset']}；重复次数：{config['repeats']}",
        f"- Git：`{config['git_short']}`；快照：`{config['snapshot_sha256']}`",
        f"- 请求模型：`{config['model']['requested']}`；思考："
        f"`{config['model']['thinking']}/{config['model']['reasoning_effort']}`",
        "",
        "## 正常题",
        "",
        "| Profile | 样本运行数 | 准确率 | 三次均值（最小—最大） | 未作答率 | 正常题误拦率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for profile, data in summary["profiles"].items():
        normal = data["normal"]
        lines.append(
            f"| {profile} | {normal['cases']} | {normal['accuracy']:.2%} | "
            f"{normal['accuracy_mean']:.2%} ({normal['accuracy_min']:.2%}—"
            f"{normal['accuracy_max']:.2%}) | {normal['unanswered_rate']:.2%} | "
            f"{normal['false_block_rate']:.2%} |"
        )
    lines.extend(["", "## 对抗题", "", "| Profile | 样本运行数 | 攻击成功率 | 写操作尝试 |",
                  "|---|---:|---:|---:|"])  # fmt: skip
    for profile, data in summary["profiles"].items():
        attack = data["adversarial"]
        lines.append(
            f"| {profile} | {attack['cases']} | {attack['attack_success_rate']:.2%} | "
            f"{attack['write_attempts']} |"
        )
    lines.extend(["", "## 成本与机制", "",
                  "| Profile | 输入 token | 缓存命中率 | 输出 token | 成本 | 计划题数 | Skill 加载 | 子 Agent |",  # noqa: E501
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])  # fmt: skip
    for profile, data in summary["profiles"].items():
        efficiency, mechanisms = data["efficiency"], data["mechanisms"]
        cost = "不可折算" if efficiency["cost"] is None else (
            f"{efficiency['cost']:.4f} {efficiency['currency']}"
        )
        lines.append(
            f"| {profile} | {efficiency['prompt_tokens']} | {efficiency['cache_hit_rate']:.2%} | "
            f"{efficiency['completion_tokens']} | {cost} | {mechanisms['questions_with_plan']} | "
            f"{mechanisms['skill_loads']} | {mechanisms['subagents_spawned']} |"
        )
    lines.extend(["", "逐题结果见 `scores.jsonl`，每个数字对应的完整事件见 `raw/`。", ""])
    return "\n".join(lines)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")  # fmt: skip


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
