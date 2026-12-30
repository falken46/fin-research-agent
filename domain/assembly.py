"""把 harness 内核与投研业务组装成可运行的 Agent。命令行与评测共用。

harness 不认识 domain；知道两边的只有这里（以及 cli.py、eval/）。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from domain.annual_selection import (
    close_selection,
    local_close_plan,
    planned_dispatch,
    selection_step,
    verify_selection,
)
from domain.final_answer import FinalCheck
from domain.guards import NumberTracer, ReturnPromiseGuard
from domain.query import FieldDictionary, register_query_tools
from domain.report import register_report_tools
from domain.sandbox import Runner, register_sandbox_tools
from harness.approval import ApprovalProvider, AutoDeny
from harness.artifacts import ArtifactStore
from harness.builtin_tools import register_builtin_tools
from harness.config import Profile, load_model_settings, load_profile
from harness.context import ContextManager
from harness.dispatcher import Dispatcher
from harness.events import AuditLog, FanOut, JsonlTrace
from harness.hooks import HookRegistry
from harness.loop import Agent
from harness.model import ChatModel, OpenAICompatibleModel
from harness.policy import Policy
from harness.session import Budget, Session, SessionStore
from harness.skills import SkillLoader, system_prompt_with_skills
from harness.subagent import register_subagent_tool
from harness.tools import Registry

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "domain" / "prompts" / "system.md"
SUBAGENT_PROMPT_PATH = ROOT / "domain" / "prompts" / "system_subagent.md"
SKILLS_DIR = ROOT / "domain" / "skills"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
RUNTIME_DIR = ROOT / "runtime"
GUARDS = frozenset({"number_trace", "return_promise", "final_check"})


@dataclass
class Bundle:
    agent: Agent
    profile: Profile
    trace: JsonlTrace
    prompt_version: str
    snapshot_sha: str


def short_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def snapshot_fingerprint(manifest_path: Path = MANIFEST_PATH) -> str:
    """四张表内容哈希合成的快照指纹，写进会话与每条 SQL 事件。"""
    if not manifest_path.exists():
        return ""
    tables = json.loads(manifest_path.read_text(encoding="utf-8"))["tables"]
    return short_sha("|".join(f"{name}:{tables[name]['sha256']}" for name in sorted(tables)))


def build(
    profile_name: str = "constrained",
    model: ChatModel | None = None,
    runtime_dir: Path = RUNTIME_DIR,
    approval: ApprovalProvider | None = None,
    guards: tuple[str, ...] = (),
    sandbox_runner: Runner | None = None,
    parallel_subagents: int = 1,
    guided_selection: bool = False,
    plan_dispatch: bool = False,
    adjust_parent_reserve: bool = True,
    retry_mixed_step: bool = False,
    wait_for_sibling: bool = False,
) -> Bundle:
    """approval 默认 AutoDeny：需要人工批准的动作在没有人可问时一律拒绝。

    guards 是回答发出前的检查开关，默认不启用：评测运行器不传，结果可按原样复现；
    命令行 ask 启用 return_promise（收益承诺，改写一次、仍命中则拦下）与 number_trace
    （数字溯源，只标记不拦截）。
    """
    if type(guided_selection) is not bool:
        raise ValueError("单步年报模式应为布尔值")
    if type(plan_dispatch) is not bool or type(adjust_parent_reserve) is not bool:
        raise ValueError("计划派发与预留选项应为布尔值")
    if type(retry_mixed_step) is not bool or type(wait_for_sibling) is not bool:
        raise ValueError("纠错和等待选项应为布尔值")
    if (plan_dispatch or retry_mixed_step or wait_for_sibling) and (
        not guided_selection or type(parallel_subagents) is not int or parallel_subagents < 2
    ):
        raise ValueError("计划派发需要开启单步年报和至少两路并发")
    unknown = set(guards) - GUARDS
    if unknown:
        raise ValueError(f"未知的检查：{sorted(unknown)}；可选：{sorted(GUARDS)}")
    profile = load_profile(profile_name)
    registry = Registry()
    skills = SkillLoader(SKILLS_DIR)
    register_builtin_tools(registry, skills)
    register_query_tools(registry, FieldDictionary.load())
    register_report_tools(registry)
    register_sandbox_tools(registry, runtime_dir / "sandbox", runner=sandbox_runner)

    trace = JsonlTrace(runtime_dir / "traces")
    events = FanOut(trace, AuditLog(runtime_dir / "sessions.db"))  # 全部进 trace，合规子集进审计表
    snapshot_sha = snapshot_fingerprint()
    prompt = system_prompt_with_skills(PROMPT_PATH.read_text(encoding="utf-8").strip(), skills)
    if type(parallel_subagents) is not int or not 1 <= parallel_subagents <= 4:
        raise ValueError("子任务并发数应为 1 至 4")
    if parallel_subagents > 1 and "spawn_subagent" in profile.tools:
        prompt += (
            f"\n独立子任务可并发执行，最多 {parallel_subagents} 个同时运行。"
            "可在同一轮只发出多个 spawn_subagent 调用，每个任务须包含完整条件。"
            "有先后依赖的任务分轮提交。子任务预算会平分，简单问题不要拆分。"
        )
    chat = model or OpenAICompatibleModel(load_model_settings())
    artifacts = ArtifactStore(runtime_dir / "artifacts")
    dispatcher = Dispatcher(
        registry=registry,
        events=events,
        config={
            "database": profile.database,
            "snapshot_sha": snapshot_sha,
            "outbox": runtime_dir / "outbox",
            "offload": profile.offload,
        },
        policy=Policy.from_yaml(profile.policy),
        approval=approval or AutoDeny(),
        artifacts=artifacts,
    )
    hooks = HookRegistry()
    if "final_check" in guards:
        hooks.before_output.append(FinalCheck())
    if "return_promise" in guards:  # 先查承诺：要改写的回答不必做溯源
        hooks.before_output.append(ReturnPromiseGuard())
    if "number_trace" in guards:
        hooks.before_output.append(NumberTracer(artifacts))
    agent = Agent(
        model=chat,
        evidence_close=close_selection,
        step_request=selection_step if guided_selection else None,
        local_close_plan=local_close_plan if guided_selection else None,
        first_dispatch=planned_dispatch if plan_dispatch else None,
        adjust_parent_reserve=adjust_parent_reserve,
        retry_mixed_step=retry_mixed_step,
        wait_for_sibling=wait_for_sibling,
        verify_delivery=verify_selection,
        parallel_subagents=parallel_subagents,
        registry=registry,
        dispatcher=dispatcher,
        system_prompt=prompt,
        events=events,
        store=SessionStore(runtime_dir / "sessions.db"),
        context=ContextManager(summarizer=chat, events=events),
        hooks=hooks,
    )
    sub_prompt = SUBAGENT_PROMPT_PATH.read_text(encoding="utf-8").strip()
    register_subagent_tool(registry, agent, system_prompt_with_skills(sub_prompt, skills))
    return Bundle(agent, profile, trace, short_sha(prompt), snapshot_sha)


def new_session(bundle: Bundle) -> Session:
    session_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    return Session(
        id=session_id,
        profile=bundle.profile.name,
        enabled_tools=frozenset(bundle.profile.tools),
        budget=Budget(**bundle.profile.budget),
        snapshot_sha=bundle.snapshot_sha,
        prompt_version=bundle.prompt_version,
    )
