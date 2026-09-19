"""生成数据快照 data/snapshot/fin.duckdb（不入库）与 data/manifest.json（入库）。

流程（docs/architecture.md §6.1）：
1. 读 data/universe.yaml，每组先按入选顺序、再按候补顺序逐只处理，凑满 10 只为止
2. 拉年度财务（新浪）、估值（东方财富）、后复权行情（新浪）；2019—2025 不完整的剔除并记录原因
3. 营业总收入、归母净利润、基本每股收益、ROE 与东方财富逐项核对，不一致只记偏差，不记数值
4. 写入 DuckDB；每张表按主键排序导出后计算 sha256，写进 manifest

运行：uv run --group data python -m scripts.fetch_snapshot [--refresh]
原始返回缓存在 runtime/snapshot_cache/，默认复用缓存；--refresh 重新拉取。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import akshare as ak
import duckdb
import pandas as pd
import yaml

from scripts import snapshot_sources as src
from scripts.snapshot_schema import DATE_COLUMNS, DDL, PRIMARY_KEYS

ROOT = Path(__file__).resolve().parent.parent
UNIVERSE_PATH = ROOT / "data" / "universe.yaml"
DB_PATH = ROOT / "data" / "snapshot" / "fin.duckdb"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
PER_GROUP = 10
FIRST_DAY_LATEST = pd.Timestamp("2019-01-31")
LAST_DAY_EARLIEST = pd.Timestamp("2025-12-24")
REQUIRED_FINANCIALS = ["revenue", "net_profit_parent", "eps_basic"]
REL_TOLERANCE = 1e-4  # 营业总收入、归母净利润
ABS_TOLERANCE = {"eps_basic": 0.011, "roe_weighted": 0.011}  # 两个来源小数位数不同


def completeness_problems(fin: pd.DataFrame, val: pd.DataFrame, px: pd.DataFrame) -> list[str]:
    problems = []
    incomplete = fin[fin[REQUIRED_FINANCIALS].isna().any(axis=1)]
    if len(incomplete):
        years = sorted(incomplete["report_date"].dt.year)
        problems.append(f"年度财务缺失年份 {years}")
    for label, df in (("估值", val), ("后复权行情", px)):
        if df.empty:
            problems.append(f"{label}为空")
            continue
        if df["trade_date"].min() > FIRST_DAY_LATEST:
            problems.append(f"{label}始于 {df['trade_date'].min().date()}")
        if df["trade_date"].max() < LAST_DAY_EARLIEST:
            problems.append(f"{label}止于 {df['trade_date'].max().date()}")
    return problems


def cross_check(sina: pd.DataFrame, em: pd.DataFrame) -> tuple[int, list[dict[str, Any]]]:
    merged = sina.merge(em, on=["code", "report_date"], suffixes=("_sina", "_em"))
    checked, mismatches = 0, []
    for _, row in merged.iterrows():
        for field in ("revenue", "net_profit_parent", "eps_basic", "roe_weighted"):
            a, b = row[f"{field}_sina"], row[f"{field}_em"]
            if pd.isna(a) or pd.isna(b):
                continue
            checked += 1
            entry = {"code": row["code"], "year": row["report_date"].year, "field": field}
            if field in ABS_TOLERANCE:
                if abs(a - b) > ABS_TOLERANCE[field]:
                    mismatches.append({**entry, "abs_diff": round(abs(a - b), 4)})
            elif abs(a - b) / max(abs(b), 1e-9) > REL_TOLERANCE:
                mismatches.append({**entry, "rel_diff": round(abs(a - b) / max(abs(b), 1e-9), 6)})
    return checked, mismatches


def collect(universe: dict[str, Any], refresh: bool) -> tuple[dict[str, pd.DataFrame], dict]:
    frames: dict[str, list[pd.DataFrame]] = {table: [] for table in PRIMARY_KEYS}
    log: dict[str, Any] = {
        "group_counts": {},
        "substitutions": [],
        "excluded": [],
        "source_notes": [],
        "cross_check": {"checked": 0, "mismatches": []},
    }
    for group, spec in universe["groups"].items():
        chosen = 0
        selected_codes = {c["code"] for c in spec["selected"]}
        for cand in spec["selected"] + spec["alternates"]:
            if chosen >= PER_GROUP:
                break
            code, exchange = cand["code"], cand["exchange"]
            fin, notes = src.financials_sina(code, refresh)
            val = src.valuations_em(code, refresh)
            px = src.daily_prices_hfq(code, exchange, refresh)
            problems = completeness_problems(fin, val, px)
            print(f"{group} {code} {cand['name']} {'OK' if not problems else problems}", flush=True)
            if problems:
                log["excluded"].append({"group": group, "code": code, "name": cand["name"],
                                        "problems": problems})  # fmt: skip
                continue
            checked, mismatches = cross_check(fin, src.financials_em(code, exchange, refresh))
            log["cross_check"]["checked"] += checked
            log["cross_check"]["mismatches"] += mismatches
            log["source_notes"] += notes
            if code not in selected_codes:
                log["substitutions"].append({"group": group, "code": code, "name": cand["name"]})
            frames["stocks"].append(pd.DataFrame([{
                "code": code, "name": cand["name"], "exchange": exchange, "industry": group,
                "sw_l2": cand["sw_l2"], "sw_l3": cand["sw_l3"]}]))  # fmt: skip
            frames["financials"].append(fin)
            frames["daily_prices"].append(px)
            frames["valuations"].append(val)
            chosen += 1
        log["group_counts"][group] = chosen
    return {table: pd.concat(parts, ignore_index=True) for table, parts in frames.items()}, log


def write_db(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(DDL)
    info: dict[str, Any] = {}
    for table, df in tables.items():
        before = len(df)
        df = df.drop_duplicates(PRIMARY_KEYS[table], keep="first").copy()
        for column in DATE_COLUMNS & set(df.columns):
            df[column] = pd.to_datetime(df[column]).dt.date
        con.register("incoming", df)
        columns = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM incoming")
        con.unregister("incoming")
        order = ", ".join(PRIMARY_KEYS[table])
        ordered = con.execute(f"SELECT * FROM {table} ORDER BY {order}").df()
        content = ordered.to_csv(index=False, float_format="%.10g", date_format="%Y-%m-%d")
        info[table] = {
            "rows": len(ordered),
            "duplicates_dropped": before - len(df),
            "columns": [str(c) for c in ordered.columns],
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }
    con.close()
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="生成数据快照")
    parser.add_argument("--refresh", action="store_true", help="忽略缓存，重新拉取")
    args = parser.parse_args()

    universe_bytes = UNIVERSE_PATH.read_bytes()
    universe = yaml.safe_load(universe_bytes.decode("utf-8"))
    tables, log = collect(universe, args.refresh)
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "akshare_version": ak.__version__,
        "universe_sha256": hashlib.sha256(universe_bytes).hexdigest(),
        "range": {"financial_years": [2019, 2025], "daily": [src.START, src.END]},
        "sources": {
            "stocks": "data/universe.yaml（申万行业）",
            "financials": "stock_financial_abstract（新浪关键指标）",
            "financials_cross_check": "stock_financial_analysis_indicator_em（东方财富）",
            "daily_prices": "stock_zh_a_daily adjust=hfq（新浪）",
            "valuations": "stock_value_em（东方财富）",
        },
        "cache_policy": "refresh" if args.refresh else "prefer_cache",  # 缓存不存在时同样现拉
        "tables": write_db(tables),
        **log,
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2)
    MANIFEST_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"written {DB_PATH.relative_to(ROOT)} and {MANIFEST_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
