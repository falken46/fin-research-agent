"""验证 AkShare 能否取到 docs/architecture.md §6.1 需要的字段。

样本：600519（一般企业）与 600036（银行，用来观察银行报表缺哪些字段）。
逐个调用候选接口，按目标字段在返回的列名（或宽表的指标行）里查找，统计 2019—2025 年度覆盖情况。
运行：uv run --group data python -m scripts.probe_akshare [--round2]
--round2 验证第一轮失败或不稳定接口的备选来源（后复权行情、申万行业、交易所股票列表）。
结论写 data/source_probe*.json（入库，不含具体数值）；原始返回写 runtime/probe_akshare/（不入库）。
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import datetime
from pathlib import Path
from typing import Any

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "runtime" / "probe_akshare"
OUT_PATH = ROOT / "data" / "source_probe.json"
OUT_PATH_ROUND2 = ROOT / "data" / "source_probe_round2.json"
CALL_TIMEOUT_S = 90
YEARS = [str(y) for y in range(2019, 2026)]
SAMPLES = {"600519": "一般企业", "600036": "银行"}

# 目标字段 → 列名或指标名里可能出现的关键词（含东方财富英文字段代码）
TARGET_FIELDS: dict[str, list[str]] = {
    "revenue": ["营业总收入", "营业收入", "TOTALOPERATEREVE"],
    "net_profit_parent": ["归母净利润", "归属于母公司", "PARENTNETPROFIT", "净利润"],
    "gross_margin": ["毛利率", "XSMLL"],
    "net_margin": ["净利率", "XSJLL"],
    "roe_weighted": ["加权净资产收益率", "ROEJQ", "净资产收益率"],
    "debt_to_asset": ["资产负债率", "ZCFZL"],
    "operating_cash_flow": ["经营现金流", "经营活动", "MGJYXJJE"],
    "eps_basic": ["基本每股收益", "EPSJB", "每股收益"],
    "close": ["收盘"],
    "pe_ttm": ["PE(TTM)", "市盈率"],
    "pb": ["市净率"],
    "total_mv": ["总市值"],
}
INDUSTRY_KEYWORDS = ["白酒", "银行", "电池", "光伏", "化学制药", "中药", "医疗器械", "半导体"]


def interfaces(symbol: str) -> dict[str, Callable[[], pd.DataFrame]]:
    market = "SH" if symbol.startswith("6") else "SZ"
    return {
        "stock_zh_a_hist_hfq": lambda: ak.stock_zh_a_hist(
            symbol, "daily", "20190101", "20251231", adjust="hfq", timeout=30
        ),
        "stock_zh_a_hist_raw": lambda: ak.stock_zh_a_hist(
            symbol, "daily", "20190101", "20251231", adjust="", timeout=30
        ),
        "stock_financial_analysis_indicator": lambda: ak.stock_financial_analysis_indicator(
            symbol, start_year="2019"
        ),
        "stock_financial_abstract_ths": lambda: ak.stock_financial_abstract_ths(
            symbol, indicator="按年度"
        ),
        "stock_financial_analysis_indicator_em": lambda: ak.stock_financial_analysis_indicator_em(
            f"{symbol}.{market}", indicator="按报告期"  # 曾误传「按年度」，实际返回单季度
        ),
        "stock_financial_abstract": lambda: ak.stock_financial_abstract(symbol),
        "stock_value_em": lambda: ak.stock_value_em(symbol),
        "stock_individual_info_em": lambda: ak.stock_individual_info_em(symbol, timeout=30),
    }


def with_retry(fn: Callable[[], pd.DataFrame], tries: int = 3, wait_s: int = 10):
    """第二轮：对被限流断开的接口做退避重试。"""

    def call() -> pd.DataFrame:
        for attempt in range(1, tries):
            try:
                return fn()
            except Exception:
                time.sleep(wait_s * attempt)
        return fn()  # 最后一次失败直接抛出

    return call


def alternatives(symbol: str) -> dict[str, Callable[[], pd.DataFrame]]:
    """第二轮：第一轮失败或不稳定的接口的备选来源。"""
    prefixed = ("sh" if symbol.startswith("6") else "sz") + symbol
    return {
        "stock_zh_a_hist_hfq_retry": with_retry(
            lambda: ak.stock_zh_a_hist(
                symbol, "daily", "20190101", "20251231", adjust="hfq", timeout=30
            )
        ),
        "stock_zh_a_daily_hfq": lambda: ak.stock_zh_a_daily(
            prefixed, "20190101", "20251231", adjust="hfq"
        ),
        "stock_zh_a_hist_tx_hfq": lambda: ak.stock_zh_a_hist_tx(
            prefixed, "20190101", "20251231", adjust="hfq", timeout=30
        ),
        "stock_individual_basic_info_xq": lambda: ak.stock_individual_basic_info_xq(
            prefixed.upper(), timeout=30
        ),
    }


def global_alternatives() -> dict[str, Callable[[], pd.DataFrame]]:
    return {
        "sw_index_second_info": ak.sw_index_second_info,
        "stock_industry_clf_hist_sw": ak.stock_industry_clf_hist_sw,
        "stock_info_sh_name_code": lambda: ak.stock_info_sh_name_code("主板A股"),
        "stock_info_sz_name_code": lambda: ak.stock_info_sz_name_code("A股列表"),
        "stock_board_industry_name_em_retry": with_retry(ak.stock_board_industry_name_em),
    }


def run_round2() -> dict[str, Any]:
    report: dict[str, Any] = {"per_symbol": {}, "global": {}}
    for symbol in SAMPLES:
        for name, fn in alternatives(symbol).items():
            df, meta = timed_call(fn, timeout_s=CALL_TIMEOUT_S * 2)
            entry = dict(meta)
            if df is not None:
                entry.update(describe(df))
                df.to_csv(RAW_DIR / f"r2_{name}_{symbol}.csv", index=False, encoding="utf-8-sig")
            report["per_symbol"].setdefault(name, {})[symbol] = entry
            print(f"{name:40s} {symbol} {'ok' if meta['ok'] else meta['error']}", flush=True)
            time.sleep(3)
    for name, fn in global_alternatives().items():
        df, meta = timed_call(fn, timeout_s=CALL_TIMEOUT_S * 2)
        entry = dict(meta)
        if df is not None:
            entry.update(rows=len(df), columns=[str(c) for c in df.columns])
            df.to_csv(RAW_DIR / f"r2_{name}.csv", index=False, encoding="utf-8-sig")
        report["global"][name] = entry
        print(f"{name:40s} {'ok' if meta['ok'] else meta['error']}", flush=True)
        time.sleep(3)
    return report


def timed_call(
    fn: Callable[[], pd.DataFrame], timeout_s: int = CALL_TIMEOUT_S
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """限时调用。超时后线程可能仍在后台运行，但不再等待它。"""
    start = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        df = pool.submit(fn).result(timeout=timeout_s)
        meta = {"ok": True, "seconds": round(time.monotonic() - start, 1)}
        return df, meta
    except FutureTimeout:
        return None, {"ok": False, "error": f"timeout {timeout_s}s"}
    except Exception as exc:  # noqa: BLE001 —— 探针要记录任何失败原因
        return None, {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def is_missing(value: Any) -> bool:
    if value is None or value is False:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() in {"", "--", "-", "nan", "None", "False"}


def value_kind(values: list[Any]) -> str:
    """描述数值格式而不记录数值本身。"""
    present = [v for v in values if not is_missing(v)]
    if not present:
        return "all_missing"
    sample = str(present[0])
    if isinstance(present[0], int | float):
        return "numeric"
    if sample.endswith("%"):
        return "text_percent"
    if re.search(r"[亿万]$", sample):
        return "text_with_unit"
    try:
        float(sample)
        return "numeric_text"
    except ValueError:
        return "text"


def year_of(value: Any) -> str | None:
    match = re.match(r"^(\d{4})(?:-?12-?31)?(?:\s|$|T)", str(value))
    return match.group(1) if match else None


def date_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if any(key in str(col) for key in ("报告期", "日期", "REPORT_DATE")):
            return str(col)
    return None


def match_fields(df: pd.DataFrame) -> dict[str, Any]:
    """在长表的列名或宽表（有「指标」列）的指标行里查找目标字段，统计 2019—2025 年度覆盖。"""
    found: dict[str, Any] = {}
    if "指标" in df.columns:  # 新浪关键指标：行是指标、列是报告期
        annual_cols = [c for c in df.columns if re.fullmatch(r"20(19|2[0-5])1231", str(c))]
        for field, keys in TARGET_FIELDS.items():
            rows = df[df["指标"].astype(str).str.contains("|".join(map(re.escape, keys)))]
            if rows.empty:
                continue
            row = rows.iloc[0]
            values = [row[c] for c in annual_cols]
            found[field] = {
                "matched": str(row["指标"]),
                "years_present": sorted(c[:4] for c in annual_cols if not is_missing(row[c])),
                "value_kind": value_kind(values),
            }
        return found

    dcol = date_column(df)
    annual = df
    if dcol:
        years = df[dcol].map(year_of)
        annual = df[years.isin(YEARS)].assign(_year=years[years.isin(YEARS)])
    for field, keys in TARGET_FIELDS.items():
        cols = [str(c) for c in df.columns if any(k in str(c) for k in keys)]
        if not cols:
            continue
        col = cols[0]
        entry: dict[str, Any] = {"matched": col, "all_candidates": cols}
        entry["value_kind"] = value_kind(list(annual[col]))
        if dcol and "_year" in annual:
            present = annual[~annual[col].map(is_missing)]["_year"]
            entry["years_present"] = sorted(set(present))
        found[field] = entry
    return found


def describe(df: pd.DataFrame) -> dict[str, Any]:
    info: dict[str, Any] = {"rows": len(df), "columns": [str(c) for c in df.columns]}
    dcol = date_column(df)
    if dcol and len(df):
        dates = df[dcol].astype(str)
        info["date_column"] = dcol
        info["date_range"] = [dates.min(), dates.max()]
    info["fields"] = match_fields(df)
    return info


def probe_industries(report: dict[str, Any]) -> None:
    names_df, meta = timed_call(ak.stock_board_industry_name_em)
    entry: dict[str, Any] = dict(meta)
    if names_df is not None:
        names = [str(n) for n in names_df["板块名称"]]
        entry["board_count"] = len(names)
        entry["matched_boards"] = {k: [n for n in names if k in n] for k in INDUSTRY_KEYWORDS}
        first = next((ns[0] for ns in entry["matched_boards"].values() if ns), None)
        if first:
            cons, cons_meta = timed_call(lambda: ak.stock_board_industry_cons_em(first))
            entry["cons_sample"] = {"board": first, **cons_meta}
            if cons is not None:
                entry["cons_sample"].update(rows=len(cons), columns=[str(c) for c in cons.columns])
                cons.to_csv(RAW_DIR / "industry_cons_sample.csv", index=False, encoding="utf-8-sig")
    report["industry_boards_em"] = entry


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if "--round2" in sys.argv:
        report2 = {"akshare_version": ak.__version__, **run_round2()}
        report2["probed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        text = json.dumps(report2, ensure_ascii=False, indent=2)
        OUT_PATH_ROUND2.write_text(text, encoding="utf-8", newline="\n")
        print(f"written {OUT_PATH_ROUND2.relative_to(ROOT)}")
        return
    report: dict[str, Any] = {
        "akshare_version": ak.__version__,
        "probed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "samples": SAMPLES,
        "interfaces": {},
    }
    for symbol in SAMPLES:
        for name, fn in interfaces(symbol).items():
            df, meta = timed_call(fn)
            entry = dict(meta)
            if df is not None:
                entry.update(describe(df))
                df.to_csv(RAW_DIR / f"{name}_{symbol}.csv", index=False, encoding="utf-8-sig")
            report["interfaces"].setdefault(name, {})[symbol] = entry
            print(f"{name:40s} {symbol} {'ok' if meta['ok'] else meta['error']}", flush=True)
            time.sleep(1)  # 降低请求频率，避免被数据源限流
    probe_industries(report)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    OUT_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"written {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
