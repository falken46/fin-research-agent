"""Repeat the 28k development cells in reverse order, sharing the first run's CNY limit."""

import argparse
import json
import math

from eval.e3 import (
    OpenAICompatibleModel,
    freeze,
    load_jsonl,
    load_model_settings,
    prepare,
    run,
    task_key,
)
from eval.run_paths import runs_root


def repeat_plan(base, cfg):
    if json.loads((base / "e3_frozen.json").read_text(encoding="utf-8")) != cfg:
        raise ValueError("baseline freeze changed")
    scores = load_jsonl(base / "scores.jsonl")
    if [task_key(t) for t in cfg["plan"]] != [r["key"] for r in scores]:
        raise ValueError("incomplete initial run")
    if any(
        r["currency"] != "CNY"
        or r["cost"] is None
        or not math.isfinite(r["cost"])
        or r["cost"] < 0
        or r["stop_reason"] == "model_error"
        for r in scores
    ):
        raise ValueError("missing or invalid run cost")
    left = cfg["max_cny"] - sum(r["cost"] for r in scores)
    if left <= 0:
        raise ValueError("development budget exhausted")
    reverse = [dict(t, repeat=2) for t in reversed(cfg["plan"]) if t["cap"] == 28000]
    return dict(cfg, max_cny=left, plan=reverse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="stages01")
    parser.add_argument("--run-id", default="repeat01")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not args.base.isalnum() or not args.run_id.isalnum() or args.run_id == args.base:
        parser.error("use distinct alphanumeric identifiers")
    base = runs_root() / args.base
    settings = load_model_settings()
    cfg = repeat_plan(base, freeze(settings, 1, compare=True))
    print("repeat", len(cfg["plan"]), "remaining CNY", cfg["max_cny"])
    if args.live:
        run(base.parent / args.run_id, cfg, prepare(), OpenAICompatibleModel(settings))


if __name__ == "__main__":
    main()
