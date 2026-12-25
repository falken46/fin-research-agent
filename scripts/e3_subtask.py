"""Reproduce the four supplemental child-session trials against the same pilot freeze."""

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


def supplement(base, config):
    if config != json.loads((base / "e3_frozen.json").read_text(encoding="utf-8")):
        raise ValueError("pilot configuration changed")
    rows = load_jsonl(base / "scores.jsonl")
    if [r["key"] for r in rows] != [task_key(t) for t in config["plan"]]:
        raise ValueError("complete the initial pilot first")
    if any(
        r["cost"] is None or not math.isfinite(r["cost"]) or r["cost"] < 0 or r["currency"] != "CNY"
        for r in rows
    ):
        raise ValueError("missing or invalid pilot cost")
    left = config["max_cny"] - sum(r["cost"] for r in rows)
    if left <= 0:
        raise ValueError("no remaining pilot budget")
    plan = [dict(t, question="e3d07") for t in config["plan"][:4]]
    return dict(config, max_cny=left, plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", default="pilot01")
    parser.add_argument("--run-id", default="subtask01")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if not args.pilot.isalnum() or not args.run_id.isalnum() or args.run_id == args.pilot:
        parser.error("use distinct alphanumeric identifiers")
    base = runs_root() / args.pilot
    items = prepare()
    settings = load_model_settings()
    cfg = supplement(base, freeze(settings, 1))
    print("supplemental trials", len(cfg["plan"]), "remaining CNY", cfg["max_cny"])
    if args.live:
        run(base.parent / args.run_id, cfg, items, OpenAICompatibleModel(settings))


if __name__ == "__main__":
    main()
