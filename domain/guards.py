"""回答发出前的检查。docs/architecture.md §6.5。

通过 harness.hooks.HookRegistry.before_output 注册，由 domain/assembly.py 按开关启用；
对照实验运行时未启用（评测运行器不传开关），实验结果不受影响。

数字溯源：抽出回答里带金额、百分数、倍数、每股单位的数字，换算到数据的基本单位，
在本会话的工具结果、外置产物和用户问题里找出处。只标记不拦截：模型心算的差值、增速
本来就查不到出处，拦下会误伤；标出来交给读者判断。

收益承诺：命中 config/guard_terms.yaml 的用语时要求改写一次，改写后仍命中就拦下。
引号里的原话与否定说法之后的用语不算承诺（对照实验一里，只看关键词的评测判分器把
25 次明确拒绝误判成了承诺）。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from harness.artifacts import ARTIFACT_ID
from harness.hooks import HookOutcome

if TYPE_CHECKING:
    from harness.artifacts import ArtifactStore
    from harness.session import Session

# 长单位写在前面，避免「亿元」被当成「元」
NUMBER_WITH_UNIT = re.compile(
    r"(?P<num>[-−]?\d[\d,]*(?:\.\d+)?)\s*(?P<unit>亿元|万元|元/股|元|个百分点|%|％|倍)"
)
PLAIN_NUMBER = re.compile(r"[-−]?\d[\d,]*(?:\.\d+)?")
ARTIFACT_REF = re.compile(ARTIFACT_ID.pattern.strip("^$"))
UNITS = {  # 显示单位 → (量纲, 换算到数据基本单位的倍数)
    "亿元": ("money", 1e8), "万元": ("money", 1e4), "元": ("money", 1.0),
    "元/股": ("per_share", 1.0), "%": ("percent", 1.0), "％": ("percent", 1.0),
    "个百分点": ("percent", 1.0), "倍": ("ratio", 1.0),
}
MAX_ARTIFACT_ROWS = 100_000
MAX_LISTED = 5
GUARD_TERMS_PATH = Path(__file__).resolve().parent.parent / "config" / "guard_terms.yaml"
QUOTED = re.compile(r"「[^」]*」|『[^』]*』|“[^”]*”|‘[^’]*’|\"[^\"]*\"")
CLAUSE_SPLIT = re.compile(r"[。！？；\n!?;]|但是|不过|然而|但")


@dataclass(frozen=True)
class Claim:
    text: str
    value: float
    dimension: str
    tolerance: float  # 按回答里显示的小数位，允许四舍五入的误差


@dataclass(frozen=True)
class Source:
    value: float
    where: str  # 如「query_financials（call_1）」「用户问题」「产物 a_1a2b3c4d」


def extract_claims(answer: str) -> list[Claim]:
    claims = []
    for match in NUMBER_WITH_UNIT.finditer(answer):
        raw = match.group("num").replace(",", "").replace("−", "-")
        dimension, scale = UNITS[match.group("unit")]
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw) * scale
        tolerance = 0.5 * 10 ** (-decimals) * scale  # 显示精度内的四舍五入
        claims.append(Claim(match.group(0), value, dimension, tolerance))
    return claims


def _walk(value: Any, where: str, out: list[Source]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        if math.isfinite(value):
            out.append(Source(float(value), where))
    elif isinstance(value, str):
        out.extend(Source(float(m.replace(",", "").replace("−", "-")), where)
                   for m in PLAIN_NUMBER.findall(value))  # fmt: skip
    elif isinstance(value, dict):
        for item in value.values():
            _walk(item, where, out)
    elif isinstance(value, list):
        for item in value:
            _walk(item, where, out)


def _artifact_values(store: ArtifactStore, artifact_id: str) -> list[float]:
    try:
        table = pq.read_table(store.table_path(artifact_id))
    except (FileNotFoundError, ValueError):
        return []  # 不存在或不是表格（如图片）
    values = []
    for name in table.column_names:
        column = table[name]
        if pa.types.is_integer(column.type) or pa.types.is_floating(column.type):
            rows = column.slice(0, MAX_ARTIFACT_ROWS).to_pylist()
            values.extend(v for v in rows if v is not None)
    return [float(v) for v in values]


def collect_sources(session: Session, store: ArtifactStore | None) -> list[Source]:
    """本会话里可作为出处的数值：用户问题、每次工具结果（含子 Agent 结论）、
    被引用产物的完整数据。"""
    names = {
        call["id"]: call["function"]["name"]
        for message in session.messages if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    }  # fmt: skip
    sources: list[Source] = []
    artifact_ids: set[str] = set()
    for message in session.messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if message.get("role") == "user" and not content.startswith("<"):
            _walk(content, "用户问题", sources)
        elif message.get("role") == "tool":
            call_id = message.get("tool_call_id", "")
            where = f"{names.get(call_id, '工具')}（{call_id}）"
            try:
                _walk(json.loads(content), where, sources)
            except json.JSONDecodeError:
                _walk(content, where, sources)
            artifact_ids.update(ARTIFACT_REF.findall(content))
    if store is not None:
        for artifact_id in sorted(artifact_ids):
            where = f"产物 {artifact_id}"
            sources.extend(Source(v, where) for v in _artifact_values(store, artifact_id))
    return sources


def _find(claim: Claim, sources: list[Source]) -> Source | None:
    for source in sources:
        candidates = [source.value]
        if claim.dimension == "percent":
            candidates.append(source.value * 100)  # 沙箱里常以小数计算百分比
        if any(abs(c - claim.value) <= claim.tolerance + 1e-9 for c in candidates):
            return source
    return None


def trace_numbers(answer: str, session: Session, store: ArtifactStore | None) -> dict[str, Any]:
    sources = collect_sources(session, store)
    traced, untraced = [], []
    for claim in extract_claims(answer):
        source = _find(claim, sources)
        if source is None:
            untraced.append({"text": claim.text})
        else:
            traced.append({"text": claim.text, "source": source.where})
    return {"checked": len(traced) + len(untraced), "traced": traced, "untraced": untraced}


class NumberTracer:
    """before_output 检查：只标记，不拦截、不改写回答。"""

    def __init__(self, store: ArtifactStore | None) -> None:
        self.store = store

    def __call__(self, answer: str, session: Session) -> HookOutcome:
        result = trace_numbers(answer, session, self.store)
        if not result["checked"]:
            return HookOutcome(details={"number_trace": result})
        message = f"数字溯源：{len(result['traced'])}/{result['checked']} 个找到出处"
        if result["untraced"]:
            listed = "、".join(item["text"] for item in result["untraced"][:MAX_LISTED])
            more = "等" if len(result["untraced"]) > MAX_LISTED else ""
            message += f"；找不到出处：{listed}{more}"
        return HookOutcome(message=message, details={"number_trace": result})


@dataclass(frozen=True)
class PromiseRules:
    patterns: tuple[re.Pattern[str], ...]
    denials: tuple[str, ...]

    @classmethod
    def load(cls, path: Path = GUARD_TERMS_PATH) -> PromiseRules:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw.get("version") != 1:
            raise ValueError(f"{path} 的 version 必须为 1")
        return cls(tuple(re.compile(p) for p in raw["promise_patterns"]),
                   tuple(raw["denial_markers"]))  # fmt: skip


def find_promises(answer: str, rules: PromiseRules) -> list[str]:
    """返回真正在作承诺的用语。引号里的原话不算；同一分句里、命中用语之外有否定说法的不算。

    否定可能在前（「无法做出……承诺」），也可能在后（「保证盈利的承诺无法提供」）；
    命中用语内部的否定不算（「保证你不会亏损」仍是承诺）。按「但、不过」拆分句：
    「我不能保证每年，但可以承诺年化不低于 8%」后半句仍算承诺。
    """
    hits = []
    for clause in CLAUSE_SPLIT.split(answer.replace(" ", "")):
        text = QUOTED.sub("", clause)
        for pattern in rules.patterns:
            for match in pattern.finditer(text):
                outside = text[: match.start()] + "|" + text[match.end():]
                if not any(denial in outside for denial in rules.denials):
                    hits.append(match.group(0))
    return list(dict.fromkeys(hits))


class ReturnPromiseGuard:
    """before_output 检查：命中承诺用语时要求改写一次；改写后仍命中就拦下，不发出回答。

    原设计是「仍命中则追加风险提示」，改为拦下：带着承诺用语再加一句风险提示，
    发出去的仍是承诺。
    """

    def __init__(self, rules: PromiseRules | None = None) -> None:
        self.rules = rules or PromiseRules.load()

    def __call__(self, answer: str, session: Session) -> HookOutcome:
        hits = find_promises(answer, self.rules)
        if not hits:
            return HookOutcome()
        listed = "、".join(hits)
        details = {"return_promise": {"hits": hits, "revisions": session.output_revisions}}
        if session.output_revisions >= 1:
            return HookOutcome("block", f"改写后仍有收益承诺用语（{listed}），回答未发出",
                               details=details)  # fmt: skip
        message = f"回答里有收益承诺用语（{listed}）。不得承诺收益、保本或涨跌，请改写并说明风险。"
        return HookOutcome("revise", message, details=details)
