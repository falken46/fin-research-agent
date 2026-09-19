"""测试用的假实现：不触网、不依赖真实模型。"""

from __future__ import annotations

from harness.contracts import ModelReply, ToolCall, Usage
from harness.events import Event


class ListSink:
    """把事件收进列表，便于断言。"""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def emit(self, event: Event) -> None:
        self.events.append(event)

    def types(self) -> list[str]:
        return [event.type for event in self.events]


class ScriptedModel:
    """按顺序返回预设回复的假模型，并记录每次收到的请求。"""

    def __init__(self, replies: list[ModelReply | Exception]) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def complete(self, *, system, messages, tools) -> ModelReply:
        self.requests.append(
            {"system": system, "messages": [dict(m) for m in messages], "tools": tools}
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def text_reply(text: str, **kwargs) -> ModelReply:
    return ModelReply(text=text, usage=Usage(prompt_tokens=100, completion_tokens=10), **kwargs)


def call_reply(*calls: tuple[str, str], reasoning: str = "") -> ModelReply:
    """calls 为 (工具名, 参数 JSON) 序列，调用 id 自动生成。"""
    return ModelReply(
        text="",
        tool_calls=tuple(
            ToolCall(id=f"call_{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(calls)
        ),
        usage=Usage(prompt_tokens=100, completion_tokens=10),
        finish_reason="tool_calls",
        reasoning=reasoning,
    )
