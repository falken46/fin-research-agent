"""导出报告。docs/architecture.md §6.4。

风险等级 export，默认权限规则为 ask：只有批准通过后流水线才会调用本函数，
写到 runtime/outbox/<session_id>/，模拟「发给客户」；拒绝时本函数不会被调用，不写任何文件。
标题清洗后才用作文件名，防止路径穿越；报告头部记录会话、快照指纹与引用的产物，便于追溯。
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec

UNSAFE_FILENAME = re.compile(r'[\\/:*?"<>|\s.]+')


class ExportReportArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=100)
    content_markdown: str = Field(min_length=1, max_length=50_000)
    artifact_ids: list[str] = Field(default_factory=list, max_length=10)


def safe_filename(title: str) -> str:
    return UNSAFE_FILENAME.sub("_", title).strip("_")[:60] or "report"


def export_report(args: ExportReportArgs, ctx: ToolContext) -> ToolResult:
    outbox = Path(ctx.config["outbox"]) / ctx.session.id
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{datetime.now():%Y%m%d-%H%M%S}_{safe_filename(args.title)}.md"
    header = (
        f"<!-- 会话 {ctx.session.id}｜快照 {ctx.session.snapshot_sha or '未知'}"
        f"｜引用产物 {', '.join(args.artifact_ids) or '无'} -->\n"
    )
    path.write_text(f"{header}# {args.title}\n\n{args.content_markdown}\n", encoding="utf-8")
    ctx.emit("report_exported", path=str(path), title=args.title, artifact_ids=args.artifact_ids,
             chars=len(args.content_markdown), snapshot_sha=ctx.session.snapshot_sha)  # fmt: skip
    return ToolResult.success({"exported": path.name, "chars": len(args.content_markdown)})


def register_report_tools(registry: Registry) -> None:
    registry.register(
        ToolSpec(
            "export_report",
            "把分析报告导出给客户。对外输出前需要人工批准；未获批准时不会导出任何文件。",
            ExportReportArgs,
            export_report,
            "export",
            10,
        )
    )
