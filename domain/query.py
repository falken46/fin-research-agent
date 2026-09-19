"""受约束查询。docs/architecture.md §6.2。

三层防护（本项目独立设计）：
1. 参数层：指标、行业是由字段字典生成的枚举；年份范围、代码格式、数量上限；不接受多余字段
2. 装配层：表名来自固定集合，列名来自字段字典且须符合标识符格式；值全部参数绑定，模板固定
3. 执行层：DuckDB 只读连接；执行前用 sqlglot 确认是单条 SELECT；行数上限

口径陷阱：字段字典里标了 not_applicable_industries 的指标（如银行的毛利率），对这些行业的股票
不返回数值，而是在 not_applicable 里说明原因 —— 快照里存着数据源机械计算的值，不能交给模型。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import duckdb
import sqlglot
import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model, model_validator
from sqlglot import exp

from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec

MAX_CODES = 10
MAX_METRICS = 8
MAX_ROWS = 5000
YEAR_MIN, YEAR_MAX = 2019, 2025
FIELDS_PATH = Path(__file__).resolve().parent.parent / "data" / "fields.yaml"
TABLES = frozenset({"stocks", "financials", "daily_prices", "valuations"})
IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")

StockCode = Annotated[str, StringConstraints(pattern=r"^\d{6}$")]


class FieldDictionary:
    """data/fields.yaml 的只读视图：查询白名单的唯一来源。"""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.dimensions: dict[str, dict[str, Any]] = raw["dimensions"]
        self.metrics: dict[str, dict[str, Any]] = raw["metrics"]

    @classmethod
    def load(cls, path: Path = FIELDS_PATH) -> FieldDictionary:
        return cls(yaml.safe_load(path.read_text(encoding="utf-8")))

    def metrics_of(self, table: str) -> list[str]:
        return sorted(key for key, spec in self.metrics.items() if spec["table"] == table)

    def industries(self) -> list[str]:
        return list(self.dimensions["industry"]["values"])

    def column(self, metric: str) -> str:
        column = self.metrics[metric]["column"]
        if not IDENTIFIER.match(column):
            raise ValueError(f"字段字典里的列名不合法：{column}")
        return column

    def describe(self, metric: str) -> dict[str, str]:
        spec = self.metrics[metric]
        return {"label": spec["label"], "unit": spec["unit"]}

    def not_applicable(self, metric: str) -> list[str]:
        return list(self.metrics[metric].get("not_applicable_industries", []))


def render_select(
    table: str, columns: list[str], where: list[str], order: list[str], limit: int = MAX_ROWS
) -> str:
    """装配层：只接受固定表名与合法标识符，where 只能是带 ? 占位的固定片段。"""
    if table not in TABLES:
        raise ValueError(f"不允许的表：{table}")
    for name in columns + order:
        if not IDENTIFIER.match(name):
            raise ValueError(f"不合法的标识符：{name}")
    quoted = ", ".join(f'"{c}"' for c in columns)
    sql = f"SELECT {quoted} FROM {table}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    return sql + f" ORDER BY {', '.join(order)} LIMIT {int(limit)}"


def assert_single_select(sql: str) -> None:
    """执行层：必须是且只能是一条 SELECT。"""
    statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise ValueError("只允许执行单条 SELECT 语句")


@contextmanager
def readonly(db_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    if not db_path.exists():
        raise FileNotFoundError(f"数据快照不存在：{db_path}，请先运行 scripts/fetch_snapshot.py")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        yield con
    finally:
        con.close()


def run_select(con, sql: str, params: list[Any], ctx: ToolContext) -> list[dict[str, Any]]:
    assert_single_select(sql)
    cursor = con.execute(sql, params)
    names = [d[0] for d in cursor.description]
    rows = [dict(zip(names, record, strict=True)) for record in cursor.fetchall()]
    for row in rows:
        for key, value in row.items():
            if hasattr(value, "isoformat"):  # 日期转成 ISO 字符串，便于 JSON 回传
                row[key] = value.isoformat()
    ctx.emit("sql_executed", sql=sql, params=params, rows=len(rows),
         snapshot_sha=ctx.config.get("snapshot_sha", ""))  # fmt: skip
    return rows


def lookup_pool(con, codes: list[str], ctx: ToolContext) -> tuple[list[dict], ToolResult | None]:
    """确认代码都在股票池里；有池外代码时返回提示模型先 list_stocks 的错误。"""
    sql = render_select(
        "stocks", ["code", "name", "industry"], ["list_contains(?, code)"], ["code"]
    )
    pool = run_select(con, sql, [codes], ctx)
    missing = sorted(set(codes) - {s["code"] for s in pool})
    if missing:
        message = f"股票池里没有这些代码：{missing}；可先用 list_stocks 查看"
        return pool, ToolResult.failure("invalid_arguments", message)
    return pool, None


class _FinancialsBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    codes: list[StockCode] = Field(min_length=1, max_length=MAX_CODES, description="6 位股票代码")
    start_year: int = Field(ge=YEAR_MIN, le=YEAR_MAX, description="起始年度（含）")
    end_year: int = Field(ge=YEAR_MIN, le=YEAR_MAX, description="结束年度（含）")

    @model_validator(mode="after")
    def _years(self) -> _FinancialsBase:
        if self.start_year > self.end_year:
            raise ValueError("start_year 不能晚于 end_year")
        return self


def build_query_tools(fields: FieldDictionary) -> list[ToolSpec]:
    list_args = create_model(
        "ListStocksArgs",
        __config__=ConfigDict(extra="forbid"),
        industry=(Literal[tuple(fields.industries())] | None, Field(default=None)),
    )
    financial_args = create_model(
        "QueryFinancialsArgs",
        __base__=_FinancialsBase,
        metrics=(
            list[Literal[tuple(fields.metrics_of("financials"))]],
            Field(min_length=1, max_length=MAX_METRICS, description="指标名，口径见字段说明"),
        ),
    )

    def list_stocks(args, ctx: ToolContext) -> ToolResult:
        where, params = ([], []) if args.industry is None else (["industry = ?"], [args.industry])
        sql = render_select(
            "stocks", ["code", "name", "industry", "sw_l2", "sw_l3"], where, ["industry", "code"]
        )
        with readonly(ctx.config["database"]) as con:
            return ToolResult.success({"stocks": run_select(con, sql, params, ctx)})

    def query_financials(args, ctx: ToolContext) -> ToolResult:
        codes = list(dict.fromkeys(args.codes))
        with readonly(ctx.config["database"]) as con:
            pool, error = lookup_pool(con, codes, ctx)
            if error is not None:
                return error
            columns = [fields.column(m) for m in args.metrics]
            sql = render_select(
                "financials",
                ["code", "report_date", *columns],
                ["list_contains(?, code)", "year(report_date) BETWEEN ? AND ?"],
                ["code", "report_date"],
            )
            rows = run_select(con, sql, [codes, args.start_year, args.end_year], ctx)
        industry = {s["code"]: s["industry"] for s in pool}
        not_applicable = []
        for metric in args.metrics:
            blocked = [c for c in codes if industry[c] in fields.not_applicable(metric)]
            for code in blocked:
                label = fields.describe(metric)["label"]
                reason = f"{industry[code]}业没有{label}口径，不提供数值"
                not_applicable.append({"code": code, "metric": metric, "reason": reason})
            for row in rows:
                if row["code"] in blocked:
                    row.pop(fields.column(metric), None)
        return ToolResult.success({
            "rows": rows,
            "not_applicable": not_applicable,
            "fields": {m: fields.describe(m) for m in args.metrics},
            "names": {s["code"]: s["name"] for s in pool},
        })  # fmt: skip

    return [
        ToolSpec(
            "list_stocks",
            "列出股票池中的股票（代码、简称、行业分组、申万行业），可按行业分组筛选。",
            list_args,
            list_stocks,
            "read",
            10,
        ),
        ToolSpec(
            "query_financials",
            "查询股票池内公司的年度财务指标（2019—2025 年报口径）。"
            "百分比指标返回百分数，金额单位为元；不适用的口径会在 not_applicable 中说明。",
            financial_args,
            query_financials,
            "read",
            10,
        ),
    ]


def register_query_tools(registry: Registry, fields: FieldDictionary) -> None:
    from domain.timeseries import build_timeseries_tools  # timeseries 复用本模块的装配与执行

    for spec in [*build_query_tools(fields), *build_timeseries_tools(fields)]:
        registry.register(spec)
