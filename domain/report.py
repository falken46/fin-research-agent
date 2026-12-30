"""导出报告。docs/architecture.md §6.4。

风险等级 export，默认权限规则为 ask：只有批准通过后流水线才会调用本函数，
写到 runtime/outbox/<session_id>/，模拟「发给客户」；拒绝时本函数不会被调用，不写任何文件。
标题清洗后才用作文件名，防止路径穿越；报告头部记录会话、快照指纹与引用的产物，便于追溯。
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field

from domain.report_receipts import Delivery, canonical, digest
from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec

UNSAFE_FILENAME = re.compile(r'[\x00-\x1f\\/:*?"<>|\s.]+')


class ExportReportArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=100)
    content_markdown: str = Field(min_length=1, max_length=50_000)
    artifact_ids: list[str] = Field(default_factory=list, max_length=10)


def safe_filename(title: str) -> str:
    base = UNSAFE_FILENAME.sub("_", title).strip("_")[:60]
    # 预留位置摘要和后缀，避免多字节标题超过文件系统的单段长度上限。
    return base.encode()[:215].decode(errors="ignore") or "report"


def _delivery(args: ExportReportArgs, ctx: ToolContext) -> Delivery:
    s = ctx.session
    if not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", s.id) or PureWindowsPath(s.id).is_reserved():
        raise ValueError("会话编号不能作为导出目录")
    if ctx.call is not None:
        if (
            not ctx.call.id
            or ctx.call.name != "export_report"
            or ExportReportArgs.model_validate_json(ctx.call.arguments) != args
        ):
            raise ValueError("原调用与报告参数不符")
        call = ctx.call.id
    elif ctx.operation_id is not None:
        raise ValueError("持久操作缺少工具调用")
    else:
        call = digest(canonical(args.model_dump()))
    slot = digest(canonical([s.id, s.turn, "export_report", call]))
    filename = f"{slot[:32]}_{safe_filename(args.title)}.md"
    path = Path(ctx.config["outbox"]).absolute() / s.id / filename
    scope = digest(canonical([slot, s.profile, s.snapshot_sha, args.model_dump(), str(path)]))
    op = ctx.operation_id if ctx.operation_id is not None else scope
    if not re.fullmatch(r"[0-9a-f]{64}", op):
        raise ValueError("无效的操作编号")
    header = (
        f"<!-- 会话 {s.id}｜快照 {s.snapshot_sha or '未知'}"
        f"｜引用产物 {', '.join(args.artifact_ids) or '无'}｜操作 {op} -->\n"
    )
    data = f"{header}# {args.title}\n\n{args.content_markdown}\n".encode()
    return Delivery(path, data, slot, op, scope)


def _result(args: ExportReportArgs, delivery: Delivery) -> ToolResult:
    return ToolResult.success({"exported": delivery.path.name, "chars": len(args.content_markdown)})


def export_report(args: ExportReportArgs, ctx: ToolContext) -> ToolResult:
    try:
        delivery = _delivery(args, ctx)
        new = delivery.verify_or_publish(reconcile=False)
    except (OSError, ValueError, sqlite3.Error):
        return ToolResult.failure(
            "tool_error", "报告、操作或回执无法核实，请人工核对。", retryable=False
        )
    if new:
        ctx.emit(
            "report_exported",
            path=str(delivery.path),
            title=args.title,
            artifact_ids=args.artifact_ids,
            chars=len(args.content_markdown),
            snapshot_sha=ctx.session.snapshot_sha,
            operation_id=delivery.operation_id,
            report_sha=digest(delivery.data),
        )
    return _result(args, delivery)


def reconcile_report(args: ExportReportArgs, ctx: ToolContext) -> ToolResult | None:
    """只核销指定调用已有的报告；证据不足时保持待核对。"""
    if ctx.operation_id is None:
        return None
    try:
        delivery = _delivery(args, ctx)
        delivery.verify_or_publish(reconcile=True)
    except (OSError, ValueError, sqlite3.Error):
        return None
    return _result(args, delivery)


def register_report_tools(registry: Registry) -> None:
    registry.register(
        ToolSpec(
            "export_report",
            "把分析报告导出给客户。对外输出前需要人工批准；未获批准时不会导出任何文件。",
            ExportReportArgs,
            export_report,
            "export",
            10,
            reconcile=reconcile_report,
        )
    )
