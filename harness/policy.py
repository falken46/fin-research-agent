"""权限规则求值。docs/architecture.md §5.3。

规则文件见 config/policy.yaml。求值：收集所有匹配规则，按 deny > ask > allow 取最严；
没有匹配时走 default（默认 deny），新增工具忘了写规则也是安全的。
profile 指定自己的规则文件，整份替换、不做合并，生效规则一眼可见。

迁移状态：mini-claude-code 没有权限层，只有 bash 工具里的子串黑名单（已随 bash 移除）。
黑名单列举「坏的」，永远列不全；这里默认拒绝，只放行明确列出的。
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

from harness.contracts import Decision, RiskLevel

SEVERITY: dict[Decision, int] = {"allow": 0, "ask": 1, "deny": 2}


@dataclass(frozen=True)
class Rule:
    """一条规则。tool 与 risk 至少给一个；两者都给时须同时匹配。tool 支持通配符，如 query_*。"""

    decision: Decision
    tool: str | None = None
    risk: RiskLevel | None = None
    reason: str = ""

    def matches(self, tool: str, risk: RiskLevel) -> bool:
        tool_ok = self.tool is None or fnmatchcase(tool, self.tool)
        risk_ok = self.risk is None or self.risk == risk
        return tool_ok and risk_ok


@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    reason: str
    matched: tuple[Rule, ...] = ()


class Policy:
    def __init__(self, rules: list[Rule], default: Decision = "deny") -> None:
        if default not in SEVERITY:
            raise ValueError(f"未知的默认决定：{default}")
        self.rules = rules
        self.default = default

    @classmethod
    def from_yaml(cls, path: Path) -> Policy:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw.get("version") != 1:
            raise ValueError(f"不支持的规则文件版本：{raw.get('version')}")
        rules = []
        for i, item in enumerate(raw.get("rules") or []):
            match = item.get("match") or {}
            if not match or set(match) - {"tool", "risk"}:
                raise ValueError(f"第 {i + 1} 条规则的 match 只能包含 tool / risk，且不能为空")
            if item.get("decision") not in SEVERITY:
                raise ValueError(f"第 {i + 1} 条规则的 decision 不合法：{item.get('decision')}")
            rules.append(
                Rule(item["decision"], match.get("tool"), match.get("risk"), item.get("reason", ""))
            )
        return cls(rules, raw.get("default", "deny"))

    def evaluate(self, tool: str, risk: RiskLevel) -> PolicyDecision:
        matched = tuple(rule for rule in self.rules if rule.matches(tool, risk))
        if not matched:
            return PolicyDecision(self.default, f"没有匹配 {tool} 的规则，按默认 {self.default}")
        strictest = max(matched, key=lambda rule: SEVERITY[rule.decision])  # 同级取先出现的
        target = strictest.tool or strictest.risk
        reason = strictest.reason or f"规则 {target} → {strictest.decision}"
        return PolicyDecision(strictest.decision, reason, matched)
