"""数据快照的来源适配器（docs/architecture.md §6.1）。

每个函数返回整理成本项目列名的 DataFrame。原始返回缓存到 runtime/snapshot_cache/（不入库），
重跑时优先读缓存，避免反复请求被数据源限流；--refresh 时重新拉取。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "runtime" / "snapshot_cache"
YEARS = list(range(2019, 2026))
START, END = "20190101", "20251231"
REQUEST_GAP_S = 2.0

# 新浪关键指标的指标名 → 本项目列名（口径说明见 data/fields.yaml）
SINA_FINANCIAL_ROWS = {
    "营业总收入": "revenue",
    "归母净利润": "net_profit_parent",
    "毛利率": "gross_margin",
    "销售净利率": "net_margin",
    "净资产收益率(ROE)": "roe_weighted",  # 已对照年报核验为加权平均净资产收益率
    "摊薄净资产收益率": "roe_diluted",
    "资产负债率": "debt_to_asset",
    "经营现金流量净额": "operating_cash_flow",
    "基本每股收益": "eps_basic",
}
FINANCIAL_COLUMNS = list(SINA_FINANCIAL_ROWS.values())


def with_retry(fn: Callable[[], pd.DataFrame], tries: int = 3, wait_s: int = 10) -> pd.DataFrame:
    for attempt in range(1, tries):
        try:
            return fn()
        except Exception:
            time.sleep(wait_s * attempt)
    return fn()


def cached(source: str, code: str, fn: Callable[[], pd.DataFrame], refresh: bool) -> pd.DataFrame:
    path = CACHE_DIR / source / f"{code}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, dtype=str)
    df = with_retry(fn)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    time.sleep(REQUEST_GAP_S)
    return pd.read_csv(path, dtype=str)  # 与读缓存走同一条路径，保证两次运行处理一致


def annual_date(year: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=12, day=31)


def financials_sina(code: str, refresh: bool) -> tuple[pd.DataFrame, list[str]]:
    """新浪关键指标宽表 → 年度长表。同名指标出现多行且取值不同时，记入 notes。"""
    fetch = lambda: ak.stock_financial_abstract(code)  # noqa: E731
    raw = cached("sina_financial_abstract", code, fetch, refresh)
    notes: list[str] = []
    record: dict[str, list] = {"code": [], "report_date": []}
    for column in FINANCIAL_COLUMNS:
        record[column] = []
    for year in YEARS:
        record["code"].append(code)
        record["report_date"].append(annual_date(year))
        col = f"{year}1231"
        for name, column in SINA_FINANCIAL_ROWS.items():
            rows = raw[raw["指标"] == name]
            values = pd.to_numeric(rows[col], errors="coerce") if col in raw else pd.Series()
            distinct = values.dropna().round(6).unique()
            if len(distinct) > 1:
                notes.append(f"{code} {year} {name} 同名指标 {len(distinct)} 个不同取值，取第一行")
            record[column].append(values.iloc[0] if len(values) else None)
    return pd.DataFrame(record), notes


def financials_em(code: str, exchange: str, refresh: bool) -> pd.DataFrame:
    """东方财富财务指标（按报告期，取 12-31 年报行），仅用于跨来源核对。

    indicator 只接受「按报告期」「按单季度」：传其他值时 akshare 不报错，静默返回单季度数据。
    开发中曾因传入「按年度」拿到单季度数值，被跨来源核对发现。
    """
    secucode = f"{code}.{exchange}"
    raw = cached(
        "em_financial_indicator",
        code,
        lambda: ak.stock_financial_analysis_indicator_em(secucode, indicator="按报告期"),
        refresh,
    )
    df = pd.DataFrame(
        {
            "code": code,
            "report_date": pd.to_datetime(raw["REPORT_DATE"]).dt.normalize(),
            "revenue": pd.to_numeric(raw["TOTALOPERATEREVE"], errors="coerce"),
            "net_profit_parent": pd.to_numeric(raw["PARENTNETPROFIT"], errors="coerce"),
            "eps_basic": pd.to_numeric(raw["EPSJB"], errors="coerce"),
            "roe_weighted": pd.to_numeric(raw["ROEJQ"], errors="coerce"),  # 东方财富加权 ROE
        }
    )
    return df[df["report_date"].isin([annual_date(y) for y in YEARS])]


def valuations_em(code: str, refresh: bool) -> pd.DataFrame:
    raw = cached("em_value", code, lambda: ak.stock_value_em(symbol=code), refresh)
    df = pd.DataFrame(
        {
            "code": code,
            "trade_date": pd.to_datetime(raw["数据日期"]),
            "close": pd.to_numeric(raw["当日收盘价"], errors="coerce"),
            "pe_ttm": pd.to_numeric(raw["PE(TTM)"], errors="coerce"),
            "pb": pd.to_numeric(raw["市净率"], errors="coerce"),
            "total_mv": pd.to_numeric(raw["总市值"], errors="coerce"),
        }
    )
    return df[df["trade_date"].between(pd.Timestamp(START), pd.Timestamp(END))]


def daily_prices_hfq(code: str, exchange: str, refresh: bool) -> pd.DataFrame:
    """后复权日行情，只用新浪一个来源。

    不回退到腾讯：对比 600519 发现两者成交量、成交额一致，但后复权收盘价之比在
    1.22—1.31 之间且随时间变化（复权算法不同），混用会让区间涨跌幅失真。
    拉取失败直接抛错，已拉到的部分有缓存，重跑可续。
    """
    prefixed = f"{exchange.lower()}{code}"
    raw = cached(
        "sina_daily_hfq",
        code,
        lambda: ak.stock_zh_a_daily(prefixed, START, END, adjust="hfq"),
        refresh,
    )
    df = pd.DataFrame(
        {
            "code": code,
            "trade_date": pd.to_datetime(raw["date"]),
            "close_hfq": pd.to_numeric(raw["close"], errors="coerce"),
            "volume": pd.to_numeric(raw["volume"], errors="coerce"),
            "amount": pd.to_numeric(raw["amount"], errors="coerce"),
        }
    )
    return df
