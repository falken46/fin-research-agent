"""生成股票池候选，写入 data/universe.yaml，人工确认后使用。

规则：
- 行业按申万分类分组（docs/architecture.md §6.1），成分与市值来自 sw_index_third_cons（乐咕乐股）
- 每组按当前市值降序，剔除 ST 与北交所股票
- 逐只查东方财富估值数据的起始日期，2019-01-02 之前已有数据的才可入选（保证 2019—2025 完整）
- 每组入选 10 只，另列 3 只候补；构建快照时若发现数据不完整，按候补顺序替补

只记录市值排名，不记录市值数值。按当前市值选股有幸存者偏差，只用于评测查数与计算。

运行：uv run --group data python -m scripts.build_universe
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import akshare as ak
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "universe.yaml"

# 本项目的分组 → 申万二级行业（取其下全部三级行业的成分）
GROUPS: dict[str, list[str]] = {
    "白酒": ["白酒Ⅱ"],
    "银行": ["国有大型银行Ⅱ", "股份制银行Ⅱ"],
    "电池产业链": ["电池"],  # 申万「电池」含材料与设备公司，故改名「电池产业链」
    "半导体": ["半导体"],
    "化学制药": ["化学制药"],
}
SELECT_N = 10
ALTERNATES_N = 3
COVERAGE_START = "2019-01-02"
EXCHANGES = {"SH": "上交所", "SZ": "深交所"}
GROUP_NOTES = {
    "电池产业链": "申万「电池」二级行业含锂电池、电池化学品、锂电专用设备等三级行业，"
    "入选公司以材料与设备为主",
    "半导体": "龙头多在 2019 年后上市（如中芯国际、寒武纪、海光信息），因数据不完整被排除；"
    "入选公司为市值第 5—45 名，数据完整性优先于代表性",
}


def with_retry(fn: Callable[[], Any], tries: int = 3, wait_s: int = 5) -> Any:
    for attempt in range(1, tries):
        try:
            return fn()
        except Exception:
            time.sleep(wait_s * attempt)
    return fn()


def industry_constituents(third: pd.DataFrame, sw_l2_names: list[str]) -> pd.DataFrame:
    frames = []
    for _, row in third[third["上级行业"].isin(sw_l2_names)].iterrows():
        cons = with_retry(lambda code=row["行业代码"]: ak.sw_index_third_cons(symbol=code))
        cons = cons.assign(sw_l2=row["上级行业"], sw_l3=row["行业名称"])
        frames.append(cons)
        time.sleep(2)
    merged = pd.concat(frames, ignore_index=True).drop_duplicates("股票代码")
    merged = merged[~merged["股票简称"].str.contains("ST", na=False)]
    merged = merged[merged["股票代码"].str.split(".").str[1].isin(EXCHANGES)]
    return merged.sort_values("市值", ascending=False, na_position="last")


def first_valuation_date(code: str) -> str | None:
    df = with_retry(lambda: ak.stock_value_em(symbol=code))
    if df is None or df.empty:
        return None
    return str(pd.to_datetime(df["数据日期"]).min().date())


def build_group(group: str, cons: pd.DataFrame) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    alternates: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rank, row in enumerate(cons.itertuples(index=False), start=1):
        if len(selected) >= SELECT_N and len(alternates) >= ALTERNATES_N:
            break
        code, exchange = row.股票代码.split(".")
        first = first_valuation_date(code)
        time.sleep(1.5)
        entry = {
            "code": code,
            "name": row.股票简称,
            "exchange": exchange,
            "sw_l2": row.sw_l2,
            "sw_l3": row.sw_l3,
            "market_cap_rank": rank,
            "first_valuation_date": first,
        }
        if first is None or first > COVERAGE_START:
            excluded.append({**entry, "reason": f"估值数据始于 {first}，2019 年不完整"})
        elif len(selected) < SELECT_N:
            selected.append(entry)
        else:
            alternates.append(entry)
        print(f"{group} #{rank:<3} {code} {row.股票简称} first={first}", flush=True)
    return {
        "sw_l2": GROUPS[group],
        "note": GROUP_NOTES.get(group, ""),
        "selected": selected,
        "alternates": alternates,
        "excluded_while_scanning": excluded,
    }


def main() -> None:
    third = with_retry(ak.sw_index_third_info)
    result: dict[str, Any] = {
        "status": "候选，待人工确认",
        "generated_on": date.today().isoformat(),
        "akshare_version": ak.__version__,
        "source": "申万行业：sw_index_third_info + sw_index_third_cons（乐咕乐股）；"
        "起始日期：stock_value_em",
        "rules": {
            "ranking": "申万行业成分按生成当日市值降序；剔除 ST 与北交所",
            "coverage": f"估值数据起始日不晚于 {COVERAGE_START} 才可入选",
            "select": SELECT_N,
            "alternates": ALTERNATES_N,
        },
        "caveat": "按当前市值选股存在幸存者偏差，只用于评测查数与计算是否正确，不构成任何投资结论",
        "groups": {},
    }
    for group, sw_l2_names in GROUPS.items():
        cons = industry_constituents(third, sw_l2_names)
        result["groups"][group] = build_group(group, cons)
    text = yaml.safe_dump(result, allow_unicode=True, sort_keys=False, width=100)
    OUT_PATH.write_text("# 股票池候选\n" + text, encoding="utf-8", newline="\n")
    print(f"written {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
