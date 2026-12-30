"""上下文 token 估算与历史压缩。docs/architecture.md §5.5。

迁移状态：mini-claude-code 的 ContextManager 按「4 字符 = 1 token」估算，超过 70% 时让模型
把较早历史摘要成一条消息、只留最后 4 条，另对长工具结果掐头去尾截断。
本模块保留「超阈值 → 模型摘要旧历史」的骨架，改动：
- 截断改为 artifacts.py 的无损外置，本模块不再改动任何工具结果
- 估算以上一次响应的 usage.prompt_tokens 为基准，只估算之后新增的消息；系数按实测取 0.45
- 切点只落在 user / assistant 消息上，不落在 tool 消息上：assistant 的 tool_calls 与对应 tool 消息
  要么一起进摘要、要么一起保留（OpenAI 格式下拆开，接口直接报错；旧实现按条数切，可能拆开）
- 用户的问题、当前计划、产物编号由代码原样写进摘要；模型只负责概括过程，概括失败时退回调用清单
- 压缩结果先用 validate_messages 检查，不合法就放弃本次压缩、保留原历史
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from harness import planning
from harness.budget_probe import BudgetProbe
from harness.events import emit
from harness.model import ModelError

if TYPE_CHECKING:
    from harness.contracts import ModelReply
    from harness.events import EventSink
    from harness.model import ChatModel
    from harness.session import Session

TOKENS_PER_CHAR = 0.45  # 实测约 0.40（0.37—0.43），宁早勿晚
TRIGGER_RATIO = 0.7
KEEP_RECENT_MESSAGES = 6  # 至少保留最近这么多条，再向前找合法切点
MIN_SUMMARIZED_MESSAGES = 4  # 能进摘要的旧消息太少就不压缩，免得每轮都花一次摘要调用
TRANSCRIPT_MAX_CHARS = 60_000
SUMMARY_MAX_CHARS = 2_000
QUESTION_MAX_CHARS = 500
FALLBACK_MAX_CALLS = 30
SUMMARY_OPEN, SUMMARY_CLOSE = "<history_summary>", "</history_summary>"
QUESTIONS_HEADING = "## 用户的问题"
ARTIFACT_REF = re.compile(r"(?<![0-9A-Za-z_])a_[0-9a-f]{8}(?![0-9A-Za-z_])")
SUMMARIZER_SYSTEM = (
    "你在为一个仍在进行的分析会话压缩较早的历史。用不超过 400 字概括：查过哪些数据、"
    "得到的关键数字（数值与单位原样保留）、已经做出的判断、还没完成的事。"
    "只写历史中出现过的内容，不补充、不推测。"
)


def message_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


def estimate_tokens(session: Session, prefix_chars: int) -> int:
    """有上一次响应的 usage 时，以它为基准只估算之后新增的消息；否则连同前缀全部估算。"""
    baseline = session.context_baseline
    if baseline is not None and baseline[1] <= len(session.messages):
        prompt_tokens, sent = baseline
        return prompt_tokens + int(message_chars(session.messages[sent:]) * TOKENS_PER_CHAR)
    return int((prefix_chars + message_chars(session.messages)) * TOKENS_PER_CHAR)


def validate_messages(messages: list[dict[str, Any]]) -> list[str]:
    """检查消息序列能否原样发给 OpenAI 兼容接口，返回问题列表，空表示合法。

    规则：第一条是 user；assistant 的每个 tool_call 之后、下一条非 tool 消息之前，都有对应的
    tool 消息；每条 tool 消息都对应一个尚未回应的调用；末尾没有悬空的调用。
    """
    if not messages:
        return ["消息序列为空"]
    problems = [] if messages[0].get("role") == "user" else ["第一条消息必须是 user"]
    pending: set[str] = set()
    for i, message in enumerate(messages):
        role = message.get("role")
        if role not in ("user", "assistant", "tool"):
            problems.append(f"messages[{i}] 角色不对：{role}")
            continue
        if pending and role != "tool":
            problems.append(f"messages[{i}] 之前还有工具调用没有结果：{sorted(pending)}")
            pending = set()
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                problems.append(f"messages[{i}] 的 tool_call_id 没有对应的调用：{call_id}")
            pending.discard(call_id)
        elif role == "assistant":
            pending = {call["id"] for call in message.get("tool_calls") or []}
    if pending:
        problems.append(f"末尾还有工具调用没有结果：{sorted(pending)}")
    return problems


def find_cut(messages: list[dict[str, Any]], keep_recent: int = KEEP_RECENT_MESSAGES) -> int | None:
    """保留部分的起点：不晚于倒数第 keep_recent 条，且不是 tool 消息。

    合法序列里，任何 user / assistant 消息之前的调用都已经有了结果，所以在它前面切不会拆开调用。
    """
    for cut in range(len(messages) - keep_recent, MIN_SUMMARIZED_MESSAGES - 1, -1):
        if messages[cut].get("role") != "tool":
            return cut
    return None


def collect_questions(old: list[dict[str, Any]]) -> list[str]:
    """用户问题原样保留。以 < 开头的 user 消息是系统追加的提醒或改写要求，跳过；
    上一次压缩的摘要里记下的问题连同摘要后面拼接的原消息一起沿用。"""
    questions: list[str] = []
    for message in old:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, str):
            continue
        if content.startswith(SUMMARY_OPEN):
            head, _, tail = content.partition(SUMMARY_CLOSE)
            section = head.partition(QUESTIONS_HEADING + "\n")[2].partition("\n## ")[0]
            questions += [line[2:] for line in section.splitlines() if line.startswith("- ")]
            content = tail.strip()
        if content and not content.startswith("<"):
            questions.append(content[:QUESTION_MAX_CHARS])
    return list(dict.fromkeys(questions))


def collect_artifacts(old: list[dict[str, Any]]) -> list[str]:
    text = "\n".join(json.dumps(m, ensure_ascii=False) for m in old)
    return list(dict.fromkeys(ARTIFACT_REF.findall(text)))


def build_summary(old: list[dict[str, Any]], plan: list[dict[str, str]], narrative: str) -> str:
    questions = collect_questions(old)
    artifacts = collect_artifacts(old)
    return "\n".join(
        [
            SUMMARY_OPEN,
            "以下是较早对话的摘要。问题、计划与产物编号由系统原样写入，过程概括由模型生成。",
            QUESTIONS_HEADING,
            *([f"- {q}" for q in questions] or ["（无）"]),
            "## 当前分析计划",
            planning.render(plan),
            "## 已产生的产物（完整数据可用 read_artifact 读取）",
            *([f"- {a}" for a in artifacts] or ["（无）"]),
            "## 过程概括",
            narrative,
            SUMMARY_CLOSE,
        ]
    )


def transcript(old: list[dict[str, Any]]) -> str:
    """给摘要模型看的文本。思考内容不放进去；过长时保留末尾。"""
    lines = []
    for message in old:
        role = message.get("role")
        if role == "assistant":
            if message.get("content"):
                lines.append(f"[助手] {message['content']}")
            for call in message.get("tool_calls") or []:
                lines.append(f"[调用] {call['function']['name']} {call['function']['arguments']}")
        elif role == "tool":
            lines.append(f"[结果] {message.get('content')}")
        else:
            lines.append(f"[用户] {message.get('content')}")
    return "\n".join(lines)[-TRANSCRIPT_MAX_CHARS:]


def fallback_narrative(old: list[dict[str, Any]]) -> str:
    calls = [
        f"- {call['function']['name']} {call['function']['arguments'][:200]}"
        for message in old
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    ]
    return "\n".join(["（未经模型概括，只列出调用过的工具）", *calls[-FALLBACK_MAX_CALLS:]])


class ContextManager:
    """每次调用模型前整理 session.messages。summarizer 为空时只用代码生成的调用清单。"""

    def __init__(
        self, summarizer: ChatModel | None = None, events: EventSink | None = None
    ) -> None:
        self.summarizer = summarizer
        self.events = events

    def prepare(
        self,
        session: Session,
        prefix_chars: int,
        probe: BudgetProbe | None = None,
        *,
        before_summary: Callable[[], None] | None = None,
    ) -> bool:
        """估算超过上下文预算的 70% 时压缩；发生压缩返回 True。"""
        before = estimate_tokens(session, prefix_chars)
        if before <= session.budget.context_budget_tokens * TRIGGER_RATIO:
            return False
        cut = find_cut(session.messages)
        if cut is None:
            return False
        old, kept = session.messages[:cut], session.messages[cut:]
        if self.summarizer is not None and before_summary is not None:
            before_summary()
        narrative, reply = self._narrate(old, session, probe)
        summary = build_summary(old, session.plan, narrative)
        if kept[0]["role"] == "user":  # 不制造相邻的两条 user 消息，把摘要并进这一条
            kept = [{**kept[0], "content": f"{summary}\n\n{kept[0]['content']}"}, *kept[1:]]
        else:
            kept = [{"role": "user", "content": summary}, *kept]

        problems = validate_messages(kept)
        if problems:
            emit(self.events, session, "compaction", ok=False, problems=problems,
                 before_tokens=before)  # fmt: skip
            return False
        if session.compactions == 0 and old and old[0].get("role") == "user":
            # 交付核验只读原始问题，不能从可能截断或丢失换行的摘要重建。
            original = old[0].get("content")
            if isinstance(original, str):
                session.compacted_question = original
        session.messages[:] = kept
        session.context_baseline = None
        session.compactions += 1
        emit(
            self.events,
            session,
            "compaction",
            ok=True,
            before_tokens=before,
            after_tokens=estimate_tokens(session, prefix_chars),
            summarized_messages=len(old),
            kept_messages=len(kept),
            artifacts=collect_artifacts(old),
            summarizer_usage=asdict(reply.usage) if reply else None,
            summarizer_model=reply.model if reply else None,  # 成本统计按实际模型折算
            summary=summary,
        )
        return True

    def _narrate(
        self, old: list[dict[str, Any]], session: Session, probe: BudgetProbe | None
    ) -> tuple[str, ModelReply | None]:
        """模型概括过程，用量计入会话；模型不可用或出错时退回调用清单。"""
        if self.summarizer is None:
            return fallback_narrative(old), None
        messages = [{"role": "user", "content": transcript(old)}]
        forecast = None
        if probe:
            estimate = int((len(SUMMARIZER_SYSTEM) + message_chars(messages)) * TOKENS_PER_CHAR)
            forecast = probe.start(self.events, session, "summary", estimate)
        try:
            reply = self.summarizer.complete(
                system=SUMMARIZER_SYSTEM,
                messages=messages,
                tools=[],
            )
        except ModelError as exc:
            if forecast:
                forecast.finish(self.events, session, None)
            return f"{fallback_narrative(old)}\n（模型概括失败：{exc}）", None
        if forecast:
            forecast.finish(self.events, session, reply.usage)
        session.usage = session.usage + reply.usage
        session.budget.charge(tokens=reply.usage.prompt_tokens + reply.usage.completion_tokens)
        narrative = reply.text.strip()[:SUMMARY_MAX_CHARS] or fallback_narrative(old)
        return narrative, reply
