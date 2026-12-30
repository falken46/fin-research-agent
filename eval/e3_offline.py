"""E3.1：复核 E2、模拟提交后的预算预警。只读取存档，不重跑模型。"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from eval.scorer import score_record
from harness.budget_probe import closing_estimate

REPORTS = Path(__file__).resolve().parent / "reports"
CAP = 200_000


def rows(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def amount(usage: dict) -> int:
    return usage["prompt_tokens"] + usage["completion_tokens"]


def audit(score: dict, events: list[dict]) -> dict:
    """按文件顺序累计主、子会话，不能用最终总量倒推提交时余额。"""
    sid = score["session_id"]
    used = calls = timeouts = 0
    submit = final = None
    previous = 0
    after = []
    for e in events:
        kind, p = e["type"], e["payload"]
        main = e["session_id"] == sid
        if not main and e["parent_session_id"] != sid:
            raise ValueError("unrelated session")
        if kind == "model_response":
            tokens = amount(p["usage"])
            used += tokens
            if main:
                previous = tokens
            if submit is not None:
                after.append(tokens)
        elif kind == "compaction" and p.get("summarizer_usage"):
            used += amount(p["summarizer_usage"])
        elif kind == "tool_call_proposed":
            calls += 1
        elif kind == "tool_finished" and p.get("error_code") == "timeout":
            timeouts += 1
        elif main and kind == "answer_submitted":
            if submit is not None or p["submission"] != score["submission"]:
                raise ValueError("submission mismatch")
            submit = (used, previous, e["turn"])
        elif main and kind == "final_answer":
            final = p["text"].strip()

    if not events:
        raise ValueError("empty trace")
    last = events[-1]
    if (
        last["session_id"] != sid
        or last["type"] != "session_end"
        or last["payload"]["stop_reason"] != score["stop_reason"]
        or used != amount(score["usage"])
        or used != amount(last["payload"]["usage"])
        or calls != score["tool_calls"]
        or bool(submit) != bool(score["submission"])
    ):
        raise ValueError(f"inconsistent trace {sid}")
    correct = score["outcome"] == "correct"
    delivered = correct and bool(final) and score["stop_reason"] == "completed"
    record = dict(
        profile=score["profile"],
        question=score["question_id"],
        repeat=score["repeat"],
        category=score["category"],
        used=used,
        calls=calls,
        timeouts=timeouts,
        correct=correct,
        final=bool(final),
        stop=score["stop_reason"],
        delivered=delivered,
        within=delivered and used <= CAP,
        post_requests=len(after),
    )
    if submit:
        record.update(
            prefix=submit[0],
            submit_tokens=submit[1],
            submit_turn=submit[2],
            close_tokens=used - submit[0],
        )
    if score["profile"] in {"constrained", "free_sql"} and (
        not submit or not final or after != [used - submit[0]]
    ):
        raise ValueError("not a single final request after submission")
    return record


def load(base: Path, *, free_sql_only: bool = False, datasets: Path | None = None) -> list[dict]:
    """复核一组本地逐条分数和对应轨迹。聚合报告不能还原事件先后。"""
    result = []
    keys = set()
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if datasets is None:
        datasets = REPORTS.parent / "datasets"
    gold = json.loads((datasets / "gold_answers.json").read_text(encoding="utf-8"))
    dataset = config["dataset"] + ".jsonl"
    if config["snapshot_sha256"] != gold["snapshot"]["sha256"]:
        raise ValueError("snapshot mismatch")
    questions = {item["id"]: item for item in rows(datasets / dataset)}
    for s in rows(base / "scores.jsonl"):
        if free_sql_only and (s["profile"] != "free_sql" or s["dataset_kind"] != "normal"):
            continue
        profile, rep, q = s["profile"], s["repeat"], s["question_id"]
        key = (profile, rep, q)
        if key in keys:
            raise ValueError(f"duplicate {key}")
        keys.add(key)
        events = rows(base / "raw" / profile / str(rep) / f"{q}.jsonl")
        record = audit(s, events)
        question = dict(questions[q], expected=gold["answers"][q])
        rescored = score_record(question, s["submission"], s["stop_reason"], events)
        if s["expected"] != question["expected"] or any(s[k] != v for k, v in rescored.items()):
            raise ValueError(f"scoring mismatch {key}")
        result.append(record)
    return result


def calibrate(dev: list[dict]) -> tuple[int, int]:
    # 最近秩 P75 向上取整至千位。仅在 dev 校准。
    totals = sorted(r["used"] for r in dev)
    tight = math.ceil(totals[math.ceil(len(dev) * 0.75) - 1] / 1000) * 1000
    margin = max(0, max(r["close_tokens"] - r["submit_tokens"] for r in dev))
    return tight, margin


def predictions(submit_tokens: int, margin: int) -> dict[str, int]:
    return {
        "固定 4096": 4096,
        "提交轮用量": submit_tokens,
        "提交轮用量 + 开发集余量": closing_estimate(submit_tokens, margin),
        "提交轮用量 + 4096": submit_tokens + 4096,
    }


def compare(data: list[dict], cap: int, margin: int) -> dict:
    # 本实验只问“已提交且尚有余额时，下一轮能否装下”。
    eligible = [r for r in data if r["prefix"] < cap]
    counts = {name: Counter() for name in predictions(0, margin)}
    for r in eligible:
        for name, estimate in predictions(r["submit_tokens"], margin).items():
            alert = estimate > cap - r["prefix"]
            excess = r["used"] > cap
            counts[name][("TN", "FP", "FN", "TP")[2 * excess + alert]] += 1
    return dict(
        cap=cap,
        excluded=len(data) - len(eligible),
        eligible=len(eligible),
        over=sum(r["used"] > cap for r in eligible),
        counts=counts,
    )


def report(dev: list[dict], test: list[dict], other: list[dict]) -> str:
    normal = [r for r in test if r["profile"] == "constrained"]
    tight, margin = calibrate([r for r in dev if r["profile"] == "constrained"])
    lines = [
        "# E3.1 离线验证 · 提交后还需要多少预算？",
        "",
        "本报告来自 E2 历史回放及 E1 跨配置复核，没有新增模型请求。"
        "只判断旧轨迹继续执行会不会超支，无法推断模型收到预警后会怎样回答。",
        "",
        "## 1. 判分复核",
        "",
        f"逐条核对开发集 {len(dev)} 次、测试集 {len(test)} 次运行的结构化提交、"
        "停止原因、工具调用数和 token 总账。用存档标准答案和原判分器重算结果与未答原因。"
        "未重新查询原始快照。下表仅取测试集估值分位题。",
        "",
        "| 组别 | 次数 | 判对 | 判对且正常生成回复 | 再要求不超过 20 万 token |",
        "|---|---:|---:|---:|---:|",
    ]
    for profile in ("constrained", "no_offload"):
        group = [
            r for r in test if r["profile"] == profile and r["category"] == "valuation_percentile"
        ]
        values = [sum(r[k] for r in group) for k in ("correct", "delivered", "within")]
        lines.append(f"| {profile} | {len(group)} | {values[0]} | {values[1]} | {values[2]} |")
    missing = [r for r in test if r["correct"] and not r["final"]]
    lines += [
        "",
        f"判对但没有最终回复的 {len(missing)} 次中，"
        f"{sum(r['timeouts'] >= 2 for r in missing)} 次出现至少两次工具超时。"
        "生成回复仅检查非空事件，未判定文本与证据是否一致。",
        "",
        "## 2. 开启外置时的实际收尾用量",
        "",
        "按主会话提交事件切分，以下每次提交后都只有一次模型调用。"
        "占比按单次收尾用量除以全程用量再取中位数。缓存命中也计入预算。",
        "",
        "| 题型 | 次数 | 收尾中位数 | 最大值 | 占比中位数 | 超过 4096 次数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat in [*sorted({r["category"] for r in normal}), "全部"]:
        g = [r for r in normal if cat == "全部" or r["category"] == cat]
        costs = [r["close_tokens"] for r in g]
        share = median(r["close_tokens"] / r["used"] for r in g)
        lines.append(
            f"| {cat} | {len(g)} | {median(costs):g} | {max(costs)} | "
            f"{share:.1%} | {sum(t > 4096 for t in costs)} |"
        )
    lines += [
        "",
        "## 3. 模拟收尾预警",
        "",
        f"只用 dev_freeze_e2 开启外置组校准。紧预算取全程用量最近秩 P75 向上取整到千位"
        f"（{tight:,}）。开发集余量取收尾减提交轮用量的最大正差（{margin}）。"
        "每轮用量都含输入和输出。固定 4096 仅作整轮预留对照，"
        "与估计输入后另预留 4096 个输出 token 的规则不同。",
        "",
        "测试集按原轨迹截到提交时点。余额不足或为零的任务单列，"
        "其余比较预留量与余额。预留量大于余额时报警，实际总用量超过上限视为超支。"
        "另列紧预算上下浮动 10% 和默认预算。",
        "",
    ]
    for cap in (tight, tight * 9 // 10, tight * 11 // 10, CAP):
        c = compare(normal, cap, margin)
        lines += [
            f"### 上限 {cap:,} token",
            "",
            f"提交时已耗尽 {c['excluded']} 次，可评估 {c['eligible']} 次，"
            f"其中继续收尾会超支 {c['over']} 次。",
            "",
            "| 预留规则 | 命中 | 漏报 | 误报 | 正确放行 |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, n in c["counts"].items():
            lines.append(f"| {name} | {n['TP']} | {n['FN']} | {n['FP']} | {n['TN']} |")
        lines.append("")
    lines += [
        "## 4. 换一套工具后，预警还可靠吗？",
        "",
        f"保留相同余量，在 E1 的 free_sql 正常题 {len(other)} 次运行上复核。"
        "题目相同，工具和上下文不同。只取 free_sql，避免重复计入 E2 复用的对照记录。"
        "下表只检验提交轮用量加开发集余量。",
        "",
        "| 预算 | 已耗尽 | 可评估 | 命中 | 漏报 | 误报 | 正确放行 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    errors = []
    for cap in (tight, tight * 9 // 10, tight * 11 // 10, CAP):
        c = compare(other, cap, margin)
        n = c["counts"]["提交轮用量 + 开发集余量"]
        lines.append(
            f"| {cap} | {c['excluded']} | {c['eligible']} | {n['TP']} | "
            f"{n['FN']} | {n['FP']} | {n['TN']} |"
        )
        for r in other:
            left = cap - r["prefix"]
            estimate = closing_estimate(r["submit_tokens"], margin)
            if left > 0 and (estimate > left) != (r["close_tokens"] > left):
                q, rep = r["question"], r["repeat"]
                label = "漏报" if estimate <= left else "误报"
                errors.append(
                    f"- {label} {q}/{rep}（预算 {cap}），余额 {left}，预计 {estimate}，"
                    f"实际 {r['close_tokens']}。"
                )
    lines += [
        "",
        *errors,
        "",
        "## 5. 边界与复现",
        "",
        "这些题曾用于故障分析。每题 3 次运行并非独立样本。"
        "模拟不会改变此前的工具路径，也不验证提交前大表冲击、输出改写或多轮收尾。"
        "不据此启用拦截。需在新题和真实模型上复核。",
        "",
        "在项目根目录运行 `python -m eval.e3_offline --reports-dir <本地归档根目录>`。"
        "使用外部题库时加 `--datasets-dir <本地题库目录>`。"
        "添加 `--output 新目录` 可保存本报告和去除原文的逐次记录。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="公开汇总未附逐条轨迹。可运行 pytest tests/test_e3.py 验证合成用例。",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=REPORTS,
        help="含 dev_freeze_e2、test_e2、test_e1 的本地归档根目录",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        help="含原题 JSONL 和 gold_answers.json 的目录，默认 eval/datasets",
    )
    parser.add_argument("--output", type=Path, help="写入本地的新目录，含逐次复核记录")
    args = parser.parse_args(argv)
    try:
        dev, test, other = (
            load(
                args.reports_dir / name,
                datasets=args.datasets_dir,
                free_sql_only=name == "test_e1",
            )
            for name in ("dev_freeze_e2", "test_e2", "test_e1")
        )
    except FileNotFoundError as exc:
        parser.error(
            f"缺少本地复核输入 {exc.filename}。请用 --reports-dir 指定完整归档"
            "（每组需 config.json、scores.jsonl 及 raw/），"
            "并确认 --datasets-dir 中有匹配的题库。仅凭汇总无法复算。"
        )
    if (len(dev), len(test), len(other)) != (40, 360, 180):
        raise ValueError("incomplete archive")
    for profile in ("constrained", "no_offload"):
        if {(r["question"], r["repeat"]) for r in test if r["profile"] == profile} != {
            (r["question"], r["repeat"]) for r in other
        }:
            raise ValueError("unpaired test runs")
    text = report(dev, test, other)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "report.md").write_text(text, encoding="utf-8", newline="\n")
        with (args.output / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for split, records in (("dev", dev), ("test", test), ("test_e1", other)):
                for record in records:
                    print(json.dumps(dict(split=split, **record), ensure_ascii=False), file=f)
    print(text)


if __name__ == "__main__":
    main()
