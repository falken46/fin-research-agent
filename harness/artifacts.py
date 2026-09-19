"""大结果外置与分页读取。docs/architecture.md §5.5。

迁移状态：mini-claude-code 对长工具结果掐头去尾截断（原 context.py 的 _truncate_tool_results）。
财务数据截掉一行就可能算错，这里改为无损外置：完整数据存 Parquet，模型只拿摘要与编号，
需要时用 read_artifact 分页读取，或在 run_python 里把产物传进沙箱。

约定：工具把表格数据放在 ToolResult.data["rows"]（list[dict]），流水线据此判断是否外置。
产物按编号存放，不按会话分目录：子 Agent 产生的产物，主 Agent 可以继续使用。
产物有两类：表格（Parquet，可分页读取）与文件（沙箱输出的图表等，只登记、传递，不分页）。
每个产物旁有一份 <编号>.json 元数据，记录来源会话、工具与实际文件名。
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec

OFFLOAD_MAX_ROWS = 20
OFFLOAD_MAX_CHARS = 3000
PREVIEW_ROWS = 5
READ_PAGE_MAX_LIMIT = 50
ARTIFACT_ID = re.compile(r"^a_[0-9a-f]{8}$")
SAFE_SUFFIX = re.compile(r"^\.[a-z0-9]{1,8}$")


def should_offload(rows: int, serialized_chars: int) -> bool:
    """超过 20 行或序列化后超过 3000 字符就外置。"""
    return rows > OFFLOAD_MAX_ROWS or serialized_chars > OFFLOAD_MAX_CHARS


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path_of(self, artifact_id: str) -> Path:
        """编号须符合格式，杜绝借编号做路径穿越。"""
        if not ARTIFACT_ID.match(artifact_id):
            raise ValueError(f"产物编号格式不对：{artifact_id}")
        meta_path = self.root / f"{artifact_id}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"产物不存在：{artifact_id}")
        path = self.root / json.loads(meta_path.read_text(encoding="utf-8"))["file"]
        if not path.exists():
            raise FileNotFoundError(f"产物不存在：{artifact_id}")
        return path

    def save_rows(self, session_id: str, tool: str, rows: list[dict[str, Any]]) -> str:
        artifact_id = self._new_id()
        pq.write_table(_to_table(rows), self.root / f"{artifact_id}.parquet")
        self._write_meta(artifact_id, session_id, tool, f"{artifact_id}.parquet", rows=len(rows))
        return artifact_id

    def save_file(self, session_id: str, tool: str, source: Path) -> str:
        """登记一个文件（如沙箱输出的 PNG / Parquet）。后缀不合规时不保留后缀。"""
        artifact_id = self._new_id()
        suffix = source.suffix.lower() if SAFE_SUFFIX.match(source.suffix.lower()) else ""
        shutil.copyfile(source, self.root / f"{artifact_id}{suffix}")
        self._write_meta(artifact_id, session_id, tool, f"{artifact_id}{suffix}",
                         name=source.name, bytes=source.stat().st_size)  # fmt: skip
        return artifact_id

    def _new_id(self) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        return f"a_{uuid.uuid4().hex[:8]}"

    def _write_meta(self, artifact_id: str, session_id: str, tool: str, file: str, **extra):
        meta = {"session_id": session_id, "tool": tool, "file": file,
                "created_at": datetime.now(UTC).isoformat(), **extra}  # fmt: skip
        meta_path = self.root / f"{artifact_id}.json"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def table_path(self, artifact_id: str) -> Path:
        path = self.path_of(artifact_id)
        if path.suffix != ".parquet":
            raise ValueError(f"产物 {artifact_id} 是文件（{path.suffix or '无后缀'}），不是表格")
        return path

    def summarize(self, artifact_id: str) -> dict[str, Any]:
        """给模型看的摘要：行数、列类型、前 5 行、数值列的最小 / 最大 / 平均值、读取提示。"""
        table = pq.read_table(self.table_path(artifact_id))
        stats = {}
        for name in table.column_names:
            column = table[name]
            if pa.types.is_integer(column.type) or pa.types.is_floating(column.type):
                bounds = pc.min_max(column).as_py()
                mean = pc.mean(column).as_py()
                stats[name] = {"min": bounds["min"], "max": bounds["max"],
                               "mean": round(mean, 6) if mean is not None else None}  # fmt: skip
        return {
            "rows": table.num_rows,
            "columns": {name: str(table[name].type) for name in table.column_names},
            "preview": table.slice(0, PREVIEW_ROWS).to_pylist(),
            "stats": stats,
            "hint": "完整数据未放进上下文：用 read_artifact 分页读取，"
            "或在 run_python 的 inputs 中传入",
        }

    def read_page(self, artifact_id: str, offset: int, limit: int) -> dict[str, Any]:
        table = pq.read_table(self.table_path(artifact_id))
        limit = min(limit, READ_PAGE_MAX_LIMIT)
        return {
            "rows": table.slice(offset, limit).to_pylist(),
            "offset": offset,
            "total": table.num_rows,
            "has_more": offset + limit < table.num_rows,
        }


def _to_table(rows: list[dict[str, Any]]) -> pa.Table:
    """按所有行的键的并集建列，缺的键记为空值。

    不用 pa.Table.from_pylist：它只按第一行推断列，第一行缺的列会被整列丢掉
    （例如银行股排在第一行、毛利率已被剔除时）。同一列类型混杂时抛异常，由流水线转成错误。
    """
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return pa.Table.from_pydict({name: [row.get(name) for row in rows] for name in columns})


def offload_if_large(store: ArtifactStore, session_id: str, tool: str, result: ToolResult):
    """流水线第 8 步：data["rows"] 过大时外置，返回 (新结果, 产物编号或 None)。"""
    rows = (result.data or {}).get("rows") if result.ok else None
    if not isinstance(rows, list) or not rows:
        return result, None
    if not should_offload(len(rows), len(json.dumps(rows, ensure_ascii=False, default=str))):
        return result, None
    artifact_id = store.save_rows(session_id, tool, rows)
    rest = {key: value for key, value in result.data.items() if key != "rows"}
    summary = store.summarize(artifact_id)
    return ToolResult.success(rest, artifact_id=artifact_id, summary=summary), artifact_id


class ReadArtifactArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact_id: str = Field(pattern=r"^a_[0-9a-f]{8}$", description="产物编号，如 a_1a2b3c4d")
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=READ_PAGE_MAX_LIMIT, ge=1, le=READ_PAGE_MAX_LIMIT)


def read_artifact(args: ReadArtifactArgs, ctx: ToolContext) -> ToolResult:
    if ctx.artifacts is None:
        return ToolResult.failure("tool_error", "当前环境没有配置产物存储", retryable=False)
    try:
        page = ctx.artifacts.read_page(args.artifact_id, args.offset, args.limit)
    except (FileNotFoundError, ValueError) as exc:
        return ToolResult.failure("invalid_arguments", str(exc), retryable=False)
    return ToolResult.success(page)


def register_artifact_tools(registry: Registry) -> None:
    registry.register(
        ToolSpec(
            "read_artifact",
            "分页读取外置的大结果（每页最多 50 行）。结果外置时，工具返回里会给出 artifact_id。",
            ReadArtifactArgs,
            read_artifact,
            "read",
            10,
        )
    )
