"""模型接入层：响应归一化、请求结构、传输重试与配置读取。"""

from pathlib import Path

import httpx2  # openai 3.x 的传输层依赖（不再是 httpx）
import openai
import pytest
from openai.types.chat import ChatCompletion

from harness.config import load_model_settings, load_pricing, load_profile
from harness.model import ModelError, ModelSettings, OpenAICompatibleModel, normalize

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ModelSettings(api_key="test", base_url="https://example.invalid", model="deepseek-flash")
REQUEST = httpx2.Request("POST", "https://example.invalid/chat/completions")

# 独立构造兼容接口的合成数据，包含工具参数、缓存命中和一段占位文本。
RESPONSE = {
    "id": "synthetic-response",
    "object": "chat.completion",
    "created": 0,
    "model": "synthetic-local",
    "system_fingerprint": "synthetic-version",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "合成测试占位文本",
                "tool_calls": [
                    {
                        "id": "synthetic-call",
                        "type": "function",
                        "function": {"name": "synthetic_lookup", "arguments": '{"sample": 3}'},
                    }
                ],
            },
        }
    ],
    "usage": {
        "prompt_tokens": 901,
        "completion_tokens": 27,
        "total_tokens": 928,
        "prompt_cache_hit_tokens": 768,
        "prompt_cache_miss_tokens": 133,
    },
}


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(outcomes)


def model_with(outcomes, sleeps=None):
    sleeps = [] if sleeps is None else sleeps  # 不能写 sleeps or []：空列表为假会换成新列表
    return OpenAICompatibleModel(SETTINGS, client=FakeClient(outcomes), sleep=sleeps.append)


def test_normalize_keeps_reasoning_tool_calls_and_cache_hits():
    reply = normalize(ChatCompletion.model_validate(RESPONSE))

    assert reply.reasoning == "合成测试占位文本"
    assert reply.tool_calls[0].name == "synthetic_lookup"
    assert reply.tool_calls[0].arguments == '{"sample": 3}'
    assert reply.tool_calls[0].id == "synthetic-call"
    assert reply.usage.prompt_tokens == 901
    assert reply.usage.completion_tokens == 27
    assert reply.usage.cache_hit_tokens == 768
    assert (reply.model, reply.system_fingerprint, reply.finish_reason) == (
        "synthetic-local",
        "synthetic-version",
        "tool_calls",
    )


def test_request_puts_system_first_and_sets_thinking():
    request = model_with([]).build_request(
        system="系统提示", messages=[{"role": "user", "content": "问"}], tools=[]
    )

    assert request["messages"][0] == {"role": "system", "content": "系统提示"}
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    assert request["reasoning_effort"] == "high"
    assert "tools" not in request  # 没有工具时不传空列表


def test_transport_errors_are_retried_with_backoff():
    sleeps: list[float] = []
    model = model_with(
        [
            openai.APIConnectionError(request=REQUEST),
            openai.APITimeoutError(request=REQUEST),
            ChatCompletion.model_validate(RESPONSE),
        ],
        sleeps,
    )

    reply = model.complete(system="s", messages=[], tools=[])

    assert reply.transport_retries == 2
    assert sleeps == [1, 2]


def test_retries_exhausted_raise_model_error():
    errors = [openai.APIConnectionError(request=REQUEST) for _ in range(4)]

    with pytest.raises(ModelError, match="已重试 3 次"):
        model_with(errors).complete(system="s", messages=[], tools=[])


def test_bad_request_is_not_retried():
    bad = openai.BadRequestError(
        message="bad", response=httpx2.Response(400, request=REQUEST), body=None
    )
    model = model_with([bad])

    with pytest.raises(ModelError, match="400"):
        model.complete(system="s", messages=[], tools=[])
    assert len(model._client.chat.completions.requests) == 1


def test_settings_require_api_key_and_apply_defaults():
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load_model_settings({})

    settings = load_model_settings({"DEEPSEEK_API_KEY": "k"})

    assert (settings.model, settings.thinking, settings.max_transport_retries) == (
        "deepseek-flash",
        "enabled",
        3,
    )


def test_pricing_is_looked_up_by_actual_model_name():
    values = {
        "MODEL_PRICING": '{"deepseek-flash": {"off_peak": {"input_cache_hit": 0.02, '
        '"input_cache_miss": 1.0, "output": 4.0}, "peak": {"input_cache_hit": 0.04, '
        '"input_cache_miss": 2.0, "output": 8.0}}}',
        "MODEL_PRICING_VERSION": "v",
        "MODEL_PRICING_CURRENCY": "CNY",
    }

    assert load_pricing("deepseek-flash", values).off_peak.output == 4.0
    assert load_pricing("deepseek-v4-flash", values) is None  # 旧名不在价格表里


def test_profile_combines_data_and_common_tools():
    profile = load_profile("constrained", ROOT)

    assert profile.tools[:2] == ("list_stocks", "query_financials")
    assert "todo_write" in profile.tools
    assert profile.database == ROOT / "data" / "snapshot" / "fin.duckdb"
