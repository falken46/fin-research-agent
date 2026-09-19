"""验证 DeepSeek 模型的工具调用行为（docs/architecture.md §10 第 1—3 项）。

逐项验证：
1. tool_calls 的格式；arguments 是否为合法 JSON；有 tool_calls 时 finish_reason 是什么
2. 是否会在一次回复里返回多个调用
3. 思考模式：回复是否带 reasoning_content；带工具时回传 / 不回传是否被接受
   （官方文档：带工具的请求必须完整回传所有历史 reasoning_content，否则返回 400）
4. 工具结果之后追加一条 user 提醒消息，接口是否接受
5. 关闭思考模式后是否不再返回 reasoning_content
6. usage 里缓存命中的字段名；同一前缀连续请求是否确实命中

运行：uv run python -m scripts.probe_model --model deepseek-flash
需要 .env 中的 DEEPSEEK_API_KEY。每次运行的请求、响应与结论写入 runs/model_probe/<时间>/。
探针里的财务数值是虚构的，只用于走通协议。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from openai import APIStatusError, OpenAI

from harness.contracts import Usage
from harness.model import BEIJING, Pricing, is_peak

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "runs" / "model_probe"

# 足够长的静态前缀，用来观察服务端前缀缓存是否命中
SYSTEM_PROMPT = "你是投研数据助手，只能通过工具获取数据，不得编造数字。\n" + "\n".join(
    f"口径规则 {i}：引用第 {i} 类指标时，先说明报告期、单位与计算口径，再给出数值与出处。"
    for i in range(1, 121)
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_financials",
            "description": "查询股票池内公司的年度财务指标",
            "parameters": {
                "type": "object",
                "properties": {
                    "codes": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["gross_margin", "roe_weighted"]},
                    },
                    "year": {"type": "integer", "minimum": 2019, "maximum": 2025},
                },
                "required": ["codes", "metrics", "year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_name",
            "description": "根据 6 位股票代码查询公司简称，一次只查一个代码",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
]


class Probe:
    def __init__(self, client: OpenAI, model: str, pricing: Pricing | None, out_dir: Path):
        self.client = client
        self.model = model
        self.pricing = pricing
        self.out_dir = out_dir
        self.usage = Usage()
        self.cost = 0.0
        self.peak_calls = 0

    def call(
        self, case: str, messages: list[dict[str, Any]], *, thinking: str = "enabled"
    ) -> dict[str, Any]:
        """发一次带工具的请求并原样留档。接口报错不中断，记录状态码与报错信息。"""
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": TOOLS,
            "extra_body": {"thinking": {"type": thinking}},
        }
        if thinking == "enabled":
            request["reasoning_effort"] = "high"
        at = datetime.now(BEIJING)
        record: dict[str, Any] = {"case": case, "at": at.isoformat(), "request": request}
        try:
            response = self.client.chat.completions.create(**request)
            record["response"] = response.model_dump()
            u = record["response"].get("usage") or {}
            usage = Usage(
                prompt_tokens=u.get("prompt_tokens", 0),
                completion_tokens=u.get("completion_tokens", 0),
                cache_hit_tokens=u.get("prompt_cache_hit_tokens") or 0,
            )
            self.usage = self.usage + usage
            self.peak_calls += is_peak(at)
            if self.pricing:
                self.cost += self.pricing.cost(usage, at)
        except APIStatusError as exc:
            record["error"] = {"status_code": exc.status_code, "message": str(exc)[:500]}
        path = self.out_dir / f"{case}.json"
        text = json.dumps(record, ensure_ascii=False, indent=2)
        path.write_text(text, encoding="utf-8", newline="\n")
        return record


def message_of(record: dict[str, Any]) -> dict[str, Any]:
    return record["response"]["choices"][0]["message"] if "response" in record else {}


def as_history(message: dict[str, Any], *, keep_reasoning: bool = True) -> dict[str, Any]:
    """把响应里的 message 转成可回传的 assistant 历史消息。"""
    history: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if keep_reasoning and message.get("reasoning_content"):
        history["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        history["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": c["function"]}
            for c in message["tool_calls"]
        ]
    return history


def fake_tool_results(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = json.dumps(
        {"ok": True, "data": {"note": "探针虚构数据", "gross_margin": 12.34}}, ensure_ascii=False
    )
    return [
        {"role": "tool", "tool_call_id": c["id"], "content": content}
        for c in message.get("tool_calls") or []
    ]


def outcome(record: dict[str, Any]) -> str:
    if "error" in record:
        return f"error {record['error']['status_code']}"
    return "accepted"


def is_json(text: str) -> bool:
    try:
        json.loads(text)
    except (TypeError, ValueError):
        return False
    return True


def load_pricing(model: str) -> Pricing | None:
    values = {**dotenv_values(ROOT / ".env.example"), **dotenv_values(ROOT / ".env")}
    table = json.loads(values.get("MODEL_PRICING") or "{}").get(model)
    if not table:
        return None
    return Pricing.from_table(
        table, values.get("MODEL_PRICING_VERSION", ""), values.get("MODEL_PRICING_CURRENCY", "")
    )


def run(probe: Probe) -> dict[str, Any]:
    system = {"role": "system", "content": SYSTEM_PROMPT}
    user1 = {"role": "user", "content": "查询 600519 在 2023 年的毛利率。"}
    summary: dict[str, Any] = {}

    single = probe.call("01_single_call", [system, user1])
    msg1 = message_of(single)
    calls1 = msg1.get("tool_calls") or []
    response = single.get("response") or {}
    summary["01_single_call"] = {
        "outcome": outcome(single),
        "response_model": response.get("model"),
        "system_fingerprint": response.get("system_fingerprint"),
        "finish_reason": (response.get("choices") or [{}])[0].get("finish_reason"),
        "tool_calls": [[c["function"]["name"], c["function"]["arguments"]] for c in calls1],
        "arguments_valid_json": all(is_json(c["function"]["arguments"]) for c in calls1),
        "has_reasoning_content": bool(msg1.get("reasoning_content")),
        "usage_keys": sorted(response.get("usage") or {}),
    }

    multi = probe.call("02_multi_call", [system, {
        "role": "user", "content": "600519 和 000858 分别是哪家公司？请用工具查询。"}])
    calls2 = message_of(multi).get("tool_calls") or []
    summary["02_multi_call"] = {
        "outcome": outcome(multi),
        "tool_calls": [c["function"]["name"] for c in calls2],
    }

    if not calls1:
        summary["note"] = "第 1 项没有返回工具调用，跳过回传类检查"
        return summary

    tools1 = fake_tool_results(msg1)
    with_r = probe.call("03_round_trip_with_reasoning", [system, user1, as_history(msg1), *tools1])
    without_r = probe.call(
        "04_round_trip_without_reasoning",
        [system, user1, as_history(msg1, keep_reasoning=False), *tools1],
    )
    reminder = {"role": "user", "content": "<reminder>请先更新分析计划再继续。</reminder>"}
    remind = probe.call(
        "05_reminder_after_tool", [system, user1, as_history(msg1), *tools1, reminder]
    )
    summary["03_round_trip_with_reasoning"] = outcome(with_r)
    summary["04_round_trip_without_reasoning"] = outcome(without_r)
    summary["05_reminder_after_tool"] = outcome(remind)

    if "response" in with_r:
        final1 = message_of(with_r)
        user2 = {"role": "user", "content": "再查 000858 同一年的毛利率。"}
        base = [system, user1, as_history(msg1), *tools1]
        full = probe.call("06_next_question_all_reasoning", [*base, as_history(final1), user2])
        missing = probe.call(
            "07_next_question_missing_final_reasoning",
            [*base, as_history(final1, keep_reasoning=False), user2],
        )
        summary["06_next_question_all_reasoning"] = outcome(full)
        summary["07_next_question_missing_final_reasoning"] = outcome(missing)

    off = probe.call("08_thinking_disabled", [system, user1], thinking="disabled")
    summary["08_thinking_disabled"] = {
        "outcome": outcome(off),
        "has_reasoning_content": bool(message_of(off).get("reasoning_content")),
        "tool_call_count": len(message_of(off).get("tool_calls") or []),
    }

    user9 = {"role": "user", "content": "用一句话说明你能做什么。"}
    cache_runs = []
    for i in range(3):
        rec = probe.call(f"09_cache_repeat_{i + 1}", [system, user9])
        usage = (rec.get("response") or {}).get("usage") or {}
        cache_runs.append({k: v for k, v in usage.items() if "cache" in k or k == "prompt_tokens"})
        time.sleep(3)
    summary["09_cache_repeat_usage"] = cache_runs
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="验证模型工具调用行为")
    parser.add_argument("--model", help="默认读 .env 的 MODEL_NAME")
    args = parser.parse_args()

    env = dotenv_values(ROOT / ".env")
    model = args.model or env.get("MODEL_NAME") or "deepseek-flash"
    client = OpenAI(
        api_key=env["DEEPSEEK_API_KEY"],
        base_url=env.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
        timeout=120,
        max_retries=2,
    )
    out_dir = OUT_ROOT / datetime.now(BEIJING).strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    probe = Probe(client, model, load_pricing(model), out_dir)

    summary: dict[str, Any] = {"model": model, "run_dir": out_dir.relative_to(ROOT).as_posix()}
    summary.update(run(probe))
    summary["total_usage"] = vars(probe.usage)
    summary["peak_calls"] = probe.peak_calls
    if probe.pricing:
        summary["estimated_cost"] = {
            "amount": round(probe.cost, 6),
            "currency": probe.pricing.currency,
            "pricing_version": probe.pricing.version,
        }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out_dir / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
