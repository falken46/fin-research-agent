"""模型接入：OpenAI 兼容接口。docs/architecture.md §5.1。

迁移状态：mini-claude-code 的模型调用散落在 loop.py、context.py、subagent.py 里，
直接使用 Anthropic SDK。现在主循环、历史压缩、子 Agent 都经本模块走 OpenAI 兼容接口。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol

import openai

from harness.contracts import ModelReply, ToolCall, Usage

# DeepSeek 高峰时段：北京时间周一至周五 9:00-12:00、14:00-18:00，其余为空闲时段（价格减半）
BEIJING = timezone(timedelta(hours=8))
PEAK_WINDOWS = ((9, 12), (14, 18))


@dataclass(frozen=True)
class ModelSettings:
    """模型连接配置，来自 .env（DEEPSEEK_* / MODEL_NAME / THINKING / REASONING_EFFORT / LLM_*）。

    思考模式默认开启。开启时 temperature 不生效；请求带工具时，历史里每条 assistant 消息的
    reasoning_content 都必须完整回传，否则接口返回 400（官方文档 Thinking Mode 一节）。
    """

    api_key: str
    base_url: str
    model: str
    thinking: Literal["enabled", "disabled"] = "enabled"
    reasoning_effort: Literal["low", "high", "max"] = "high"
    timeout_s: float = 60.0
    max_transport_retries: int = 3


def is_peak(at: datetime) -> bool:
    """判断某个时刻是否处于高峰时段。at 必须带时区。"""
    local = at.astimezone(BEIJING)
    return local.weekday() < 5 and any(start <= local.hour < end for start, end in PEAK_WINDOWS)


@dataclass(frozen=True)
class Rates:
    """每百万 token 的单价。"""

    input_cache_hit: float
    input_cache_miss: float
    output: float

    def cost(self, usage: Usage) -> float:
        """按缓存命中输入、未命中输入、输出三部分折算金额。"""
        cache_miss = max(usage.prompt_tokens - usage.cache_hit_tokens, 0)
        total = (
            usage.cache_hit_tokens * self.input_cache_hit
            + cache_miss * self.input_cache_miss
            + usage.completion_tokens * self.output
        )
        return total / 1_000_000


@dataclass(frozen=True)
class Pricing:
    """单个模型的价格，分空闲与高峰两档。version 写进评测报告，保证成本可复核。"""

    version: str
    currency: str
    off_peak: Rates
    peak: Rates

    @classmethod
    def from_table(cls, table: dict[str, dict[str, float]], version: str, currency: str) -> Pricing:
        """table 是 .env 中 MODEL_PRICING 的单个模型条目：{"off_peak": {...}, "peak": {...}}。"""
        return cls(
            version=version,
            currency=currency,
            off_peak=Rates(**table["off_peak"]),
            peak=Rates(**table["peak"]),
        )

    def cost(self, usage: Usage, at: datetime) -> float:
        """按调用发生的时刻选择价格档位。"""
        return (self.peak if is_peak(at) else self.off_peak).cost(usage)


class ChatModel(Protocol):
    """主循环依赖的模型接口。单元测试用假实现，运行时用 OpenAICompatibleModel。"""

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply: ...


class ModelError(RuntimeError):
    """模型调用失败：传输重试耗尽，或接口返回不可重试的错误（如 400）。"""


# 可重试的传输类错误：超时、连接失败、429、5xx。其余 4xx 属于请求本身有问题，重试没有意义
TRANSPORT_ERRORS = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)


def normalize(response: Any, transport_retries: int = 0) -> ModelReply:
    """把 chat completions 响应归一化为 ModelReply。思考内容与实际模型名一并保留。"""
    data = response.model_dump() if hasattr(response, "model_dump") else response
    choice = data["choices"][0]
    message = choice["message"]
    calls = tuple(
        ToolCall(
            id=call["id"],
            name=call["function"]["name"],
            arguments=call["function"].get("arguments") or "",
        )
        for call in message.get("tool_calls") or []
    )
    usage = data.get("usage") or {}
    return ModelReply(
        text=message.get("content") or "",
        tool_calls=calls,
        usage=Usage(
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            cache_hit_tokens=usage.get("prompt_cache_hit_tokens") or 0,
        ),
        finish_reason=choice.get("finish_reason") or "",
        reasoning=message.get("reasoning_content") or "",
        model=data.get("model") or "",
        system_fingerprint=data.get("system_fingerprint") or "",
        transport_retries=transport_retries,
        reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    )


class OpenAICompatibleModel:
    """走 OpenAI chat completions 协议的模型实现（DeepSeek、本地 vLLM）。"""

    def __init__(
        self,
        settings: ModelSettings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        # SDK 自带重试关掉，由这里统一重试并计数，才能区分传输失败与参数错误
        self._client = client or openai.OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_s,
            max_retries=0,
        )
        self._sleep = sleep
        self._output_limit: int | None = None

    def with_output_limit(self, limit: int) -> OpenAICompatibleModel:
        """并发子任务共享传输客户端，每个请求独立设置输出上限。"""
        from copy import copy

        if limit < 1:
            raise ValueError("输出额度必须为正")
        child = copy(self)
        # 超时发生在服务端确认之前，无法排除首次请求已经计费。
        child.settings = replace(self.settings, max_transport_retries=0)
        # 请求限额只能收紧。调用方预设的更小上限不能被父预算覆盖。
        child._output_limit = min(limit, getattr(self, "_output_limit", None) or limit)
        return child

    def build_request(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """system 放在最前、工具列表原样传入，保持前缀稳定以命中缓存（§5.5）。"""
        request: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "extra_body": {"thinking": {"type": self.settings.thinking}},
        }
        if self._output_limit is not None:
            request["max_tokens"] = self._output_limit
        if tools:
            request["tools"] = tools
        if self.settings.thinking == "enabled":
            request["reasoning_effort"] = self.settings.reasoning_effort
        return request

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply:
        """非流式调用。

        传输失败（超时、429、5xx）在这里指数退避重试；参数校验失败不在这里处理，
        由 dispatcher 回传给模型。两类失败分开计数。
        """
        request = self.build_request(system=system, messages=messages, tools=tools)
        retries = 0
        while True:
            try:
                response = self._client.chat.completions.create(**request)
                return normalize(response, transport_retries=retries)
            except TRANSPORT_ERRORS as exc:
                if retries >= self.settings.max_transport_retries:
                    raise ModelError(f"传输失败，已重试 {retries} 次：{exc}") from exc
                self._sleep(2**retries)
                retries += 1
            except openai.APIStatusError as exc:
                raise ModelError(f"接口返回 {exc.status_code}：{str(exc)[:300]}") from exc

    def stream(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelReply:
        """流式调用：tool_calls 增量按 index 累积，流结束后再解析 JSON。评测不走这条路径。"""
        raise NotImplementedError("流式输出尚未实现")
