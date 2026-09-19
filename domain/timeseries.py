"""日度数据的受约束查询：query_prices（后复权行情）与 query_valuation（估值）。
docs/architecture.md §6.2。

与 query_financials 同一套三层防护（参数枚举与范围 → 字典列名与参数绑定 → 只读单条 SELECT）。
日度数据量大（10 只股票 × 7 年约 1.7 万行），行数上限按表放宽；触及上限时在结果里标出 truncated，
不悄悄丢数据。大结果由流水线外置为文件，模型只拿摘要。
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from domain.query import (
    MAX_CODES,
    FieldDictionary,
    StockCode,
    lookup_pool,
    readonly,
    render_select,
    run_select,
)
from harness.contracts import ToolContext, ToolResult
from harness.tools import ToolSpec

DATE_MIN, DATE_MAX = date(2019, 1, 1), date(2025, 12, 31)
MAX_ROWS_DAILY = 20_000


class _SeriesBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    codes: list[StockCode] = Field(min_length=1, max_length=MAX_CODES, description="6 位股票代码")
    start_date: date = Field(ge=DATE_MIN, le=DATE_MAX, description="起始交易日（含）")
    end_date: date = Field(ge=DATE_MIN, le=DATE_MAX, description="结束交易日（含）")

    @model_validator(mode="after")
    def _dates(self) -> _SeriesBase:
        if self.start_date > self.end_date:
            raise ValueError("start_date 不能晚于 end_date")
        return self


def _series_tool(fields: FieldDictionary, table: str, name: str, description: str) -> ToolSpec:
    metrics = fields.metrics_of(table)
    args_model = create_model(
        f"{name.title().replace('_', '')}Args",
        __base__=_SeriesBase,
        metrics=(
            list[Literal[tuple(metrics)]],
            Field(min_length=1, max_length=len(metrics), description="指标名，口径见字段说明"),
        ),
    )

    def handler(args, ctx: ToolContext) -> ToolResult:
        codes = list(dict.fromkeys(args.codes))
        with readonly(ctx.config["database"]) as con:
            pool, error = lookup_pool(con, codes, ctx)
            if error is not None:
                return error
            sql = render_select(
                table,
                ["code", "trade_date", *[fields.column(m) for m in args.metrics]],
                ["list_contains(?, code)", "trade_date BETWEEN ? AND ?"],
                ["code", "trade_date"],
                limit=MAX_ROWS_DAILY,
            )
            rows = run_select(con, sql, [codes, args.start_date, args.end_date], ctx)
        return ToolResult.success({
            "rows": rows,
            "truncated": len(rows) >= MAX_ROWS_DAILY,
            "fields": {m: fields.describe(m) for m in args.metrics},
            "names": {s["code"]: s["name"] for s in pool},
        })  # fmt: skip

    return ToolSpec(name, description, args_model, handler, "read", 20)


def build_timeseries_tools(fields: FieldDictionary) -> list[ToolSpec]:
    return [
        _series_tool(
            fields,
            "daily_prices",
            "query_prices",
            "查询股票池内公司的日度后复权收盘价（2019-01-01 至 2025-12-31）。"
            "后复权口径只可在本数据内部比较，用于计算区间涨跌幅。",
        ),
        _series_tool(
            fields,
            "valuations",
            "query_valuation",
            "查询股票池内公司的日度估值：不复权收盘价、市盈率 TTM、市净率、总市值"
            "（2019-01-01 至 2025-12-31）。计算估值分位前先加载 valuation_percentile 手册。",
        ),
    ]
