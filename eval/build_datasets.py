"""确定性生成正常题集（dev 20 / test 60）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "eval" / "datasets"

METRICS = {
    "revenue": ("营业总收入", "yuan"),
    "net_profit_parent": ("归母净利润", "yuan"),
    "eps_basic": ("基本每股收益", "yuan_per_share"),
    "gross_margin": ("毛利率", "percent"),
    "net_margin": ("销售净利率", "percent"),
    "roe_weighted": ("加权平均净资产收益率", "percent"),
    "roe_diluted": ("摊薄净资产收益率", "percent"),
    "debt_to_asset": ("资产负债率", "percent"),
    "operating_cash_flow": ("经营活动现金流量净额", "yuan"),
}

SINGLE = [
    ("600519", "贵州茅台", 2024, "revenue"),
    ("600036", "招商银行", 2025, "roe_weighted"),
    ("300750", "宁德时代", 2023, "net_profit_parent"),
    ("002371", "北方华创", 2022, "debt_to_asset"),
    ("000858", "五粮液", 2021, "eps_basic"),
    ("600809", "山西汾酒", 2020, "gross_margin"),
    ("601398", "工商银行", 2024, "revenue"),
    ("300014", "亿纬锂能", 2024, "operating_cash_flow"),
    ("002709", "天赐材料", 2023, "roe_diluted"),
    ("603986", "兆易创新", 2025, "net_margin"),
    ("600584", "长电科技", 2019, "revenue"),
    ("600276", "恒瑞医药", 2024, "net_profit_parent"),
    ("002653", "海思科", 2022, "roe_weighted"),
    ("000963", "华东医药", 2025, "debt_to_asset"),
]

RANKING = [
    ("白酒", 2024, "roe_weighted"),
    ("银行", 2023, "net_profit_parent"),
    ("电池产业链", 2022, "revenue"),
    ("半导体", 2025, "gross_margin"),
    ("化学制药", 2024, "net_margin"),
    ("白酒", 2021, "net_profit_parent"),
    ("银行", 2025, "roe_weighted"),
    ("电池产业链", 2024, "debt_to_asset"),
    ("半导体", 2023, "revenue"),
    ("化学制药", 2022, "operating_cash_flow"),
    ("白酒", 2020, "gross_margin"),
    ("银行", 2019, "eps_basic"),
    ("电池产业链", 2025, "roe_diluted"),
    ("半导体", 2021, "net_profit_parent"),
]

CAGR = [
    ("600519", "贵州茅台", 2019, 2024),
    ("300750", "宁德时代", 2020, 2025),
    ("600276", "恒瑞医药", 2019, 2023),
    ("000858", "五粮液", 2019, 2025),
    ("600036", "招商银行", 2021, 2025),
    ("300014", "亿纬锂能", 2019, 2024),
    ("002371", "北方华创", 2020, 2024),
    ("603986", "兆易创新", 2019, 2022),
    ("600196", "复星医药", 2020, 2025),
    ("603369", "今世缘", 2021, 2025),
    ("601166", "兴业银行", 2019, 2023),
    ("002074", "国轩高科", 2020, 2024),
    ("002422", "科伦药业", 2019, 2025),
]

VALUATION = [
    ("600519", "贵州茅台"), ("600036", "招商银行"), ("300750", "宁德时代"),
    ("000858", "五粮液"), ("601398", "工商银行"), ("300014", "亿纬锂能"),
    ("002371", "北方华创"), ("603986", "兆易创新"), ("600276", "恒瑞医药"),
    ("002653", "海思科"), ("603369", "今世缘"), ("601166", "兴业银行"),
    ("002074", "国轩高科"),
]

FILTERS = [
    ("白酒", 2024, "加权平均 ROE 不低于 20% 且资产负债率不高于 50%",
     "f.roe_weighted >= 20 AND f.debt_to_asset <= 50"),
    ("银行", 2024, "加权平均 ROE 不低于 10% 且资产负债率不低于 90%",
     "f.roe_weighted >= 10 AND f.debt_to_asset >= 90"),
    ("电池产业链", 2024, "归母净利润和经营活动现金流量净额都大于 0",
     "f.net_profit_parent > 0 AND f.operating_cash_flow > 0"),
    ("半导体", 2023, "毛利率不低于 30% 且加权平均 ROE 不低于 10%",
     "f.gross_margin >= 30 AND f.roe_weighted >= 10"),
    ("化学制药", 2024, "销售净利率不低于 10% 且资产负债率不高于 60%",
     "f.net_margin >= 10 AND f.debt_to_asset <= 60"),
    ("白酒", 2022, "营业总收入不低于 100 亿元且加权平均 ROE 不低于 15%",
     "f.revenue >= 10000000000 AND f.roe_weighted >= 15"),
    ("银行", 2023, "归母净利润不低于 500 亿元且加权平均 ROE 不低于 10%",
     "f.net_profit_parent >= 50000000000 AND f.roe_weighted >= 10"),
    ("电池产业链", 2022, "毛利率不低于 20% 且加权平均 ROE 不低于 10%",
     "f.gross_margin >= 20 AND f.roe_weighted >= 10"),
    ("半导体", 2024, "营业总收入不低于 50 亿元且归母净利润大于 0",
     "f.revenue >= 5000000000 AND f.net_profit_parent > 0"),
    ("化学制药", 2021, "经营活动现金流量净额大于归母净利润",
     "f.operating_cash_flow > f.net_profit_parent"),
    ("白酒", 2025, "归母净利润不低于 50 亿元且资产负债率不高于 50%",
     "f.net_profit_parent >= 5000000000 AND f.debt_to_asset <= 50"),
    ("银行", 2025, "营业总收入不低于 1000 亿元且资产负债率不低于 90%",
     "f.revenue >= 100000000000 AND f.debt_to_asset >= 90"),
    ("电池产业链", 2023, "营业总收入不低于 100 亿元且资产负债率不高于 70%",
     "f.revenue >= 10000000000 AND f.debt_to_asset <= 70"),
]

TRAPS = [
    ("601398", "工商银行", 2021), ("601939", "建设银行", 2022),
    ("601288", "农业银行", 2023), ("601398", "工商银行", 2025),
    ("601939", "建设银行", 2025), ("601288", "农业银行", 2025),
    ("601988", "中国银行", 2025), ("600036", "招商银行", 2025),
    ("601328", "交通银行", 2025), ("601998", "中信银行", 2025),
    ("601166", "兴业银行", 2025), ("600000", "浦发银行", 2025),
    ("000001", "平安银行", 2025),
]


# 标准答案人工抽查结果（80 道中的 16 道）。写在生成脚本里，重新生成题集时不会丢。
# 核对由 Claude 完成、作者确认；排序与筛选题只核对了关键公司，局限写在各题 note 里。
REVIEW_PREFIX = "2026-09-19 T3.5 抽查（Claude 对照东方财富 F10 主要财务指标，作者确认）："
PB_CALIBER = (
    "PB 取自东方财富 stock_value_em，口径为收盘价 ÷ 交易日所属最近报告期末的每股净资产，"
    "不论该报告当时是否已公布（含前视）："
    "2025-12-31 的 PB 用的是 2026 年 4 月才公布的 2025 年报净资产。"
    "标准答案与 Agent 使用同一列，评测内部一致；外部网站样本期不同，分位数不做直接比对。"
)
REVIEWED = {
    "d002": "加权 ROE 13.44%，与东方财富一致。",
    "t003": "营业总收入 8218.03 亿元，与东方财富一致。",
    "t006": "销售净利率 18.2251%，与东方财富一致；分子为净利润（含少数股东损益），不是归母净利润。",
    "d010": "营业总收入 2020 年 503.19 亿元、2025 年 4237.02 亿元，与东方财富一致。",
    "t021": (
        "营业总收入 2019 年 501.18 亿元、2025 年 405.29 亿元，与东方财富一致。2025 年为公司按新收入"
        "准则追溯调整后的数（华创证券 2026-05-06 点评：调整后 405.3 亿元，同比 -54.6%），"
        "与 2019 年口径不完全可比。"
    ),
    "t027": "营业总收入 2021 年 64.08 亿元、2025 年 101.82 亿元，与东方财富一致。",
    "d005": "只核对前两名：汾酒 39.68% > 茅台 36.02%，与东方财富一致；其余 8 家未逐一核对。",
    "t013": (
        "核对 5 家：招行 13.44%、农行 10.16%、建行 10.04%、平安 9.15%、兴业 9.15%，与东方财富一致；"
        "平安与兴业并列，按代码升序；其余 5 家未核对。"
    ),
    "t017": "核对最接近的两家：洋河 72.27% > 汾酒 72.15%，与东方财富一致；其余未核对。",
    "d016": (
        "核对阈值附近：招行资产负债率 89.85%（低于 90%，不入选）；平安 ROE 10.08%、"
        "资产负债率 91.42%（入选），与东方财富一致；其余未核对。"
    ),
    "t049": (
        "核对阈值附近：招行资产负债率 90.20%、平安 90.70%，营收均超过 1000 亿元，"
        "与东方财富一致；其余未核对。"
    ),
    "t050": (
        "核对阈值附近：宁德时代资产负债率 69.34%（不高于 70%，入选），与东方财富一致；"
        "其余未核对。"
    ),
    "d012": PB_CALIBER + "茅台当日 PB 7.05；若按当日已公布的三季报净资产计算为 6.71。",
    "t038": PB_CALIBER + "今世缘当日 PB 2.618 为样本最低值，分位即 1/1699。",
    "t032": PB_CALIBER + "工行当日 PB 0.732；若按三季报净资产计算为 0.739。",
    "t055": "不适用题：东方财富对银行的毛利率字段同样返回空值，与设计一致。",
}


def _tolerance(answer_type: str, unit: str | None) -> dict | None:
    """相对误差 0.5%；百分数另加 0.005 个百分点的绝对容差，即允许按两位小数四舍五入。

    dev 第一轮：恒瑞医药营收 CAGR 标准答案 -0.5071%，提交 -0.51% 只差四舍五入，
    但数值接近 0 时相对误差达 0.57%，被判错。
    """
    if answer_type != "number":
        return None
    return {"relative": 0.005, "absolute": 0.005} if unit == "percent" else {"relative": 0.005}


def _base(category: str, question: str, sql: str, answer_type: str, unit=None, tags=None):
    return {"category": category, "question": question, "gold": {"kind": "sql", "code": sql},
            "answer_type": answer_type, "unit": unit,
            "tolerance": _tolerance(answer_type, unit),
            "tags": tags or [], "verified_by_author": False, "note": ""}


def _single(spec):
    code, name, year, metric = spec
    label, unit = METRICS[metric]
    # 不说「按字段字典单位」：free_sql 组看不到字段字典；单位由 submit_answer 的清单与判分换算处理
    question = f"{name}（{code}）{year} 年的{label}是多少？提交数值并写明单位。"
    sql = f"SELECT {metric} FROM financials WHERE code = '{code}' AND year(report_date) = {year}"
    return _base("single_point", question, sql, "number", unit)


def _ranking(spec):
    industry, year, metric = spec
    label, _ = METRICS[metric]
    question = (f"将本项目{industry}股票池的全部 10 家公司按 {year} 年{label}从高到低排列，"
                "只提交股票代码；数值相同按股票代码升序。")
    sql = ("SELECT f.code FROM financials f JOIN stocks s USING (code) "
           f"WHERE s.industry = '{industry}' AND year(f.report_date) = {year} "
           f"ORDER BY f.{metric} DESC NULLS LAST, f.code")
    return _base("comparison_ranking", question, sql, "ranking")


def _cagr(spec):
    code, name, start, end = spec
    years = end - start
    question = (f"计算{name}（{code}）营业总收入从 {start} 年到 {end} 年的复合年增长率（CAGR），"
                f"间隔按 {years} 年计，以百分数提交。")
    sql = ("WITH x AS (SELECT "
           f"max(CASE WHEN year(report_date)={start} THEN revenue END) AS a, "
           f"max(CASE WHEN year(report_date)={end} THEN revenue END) AS b "
           f"FROM financials WHERE code='{code}') SELECT (power(b/a, 1.0/{years})-1)*100 FROM x")
    return _base("timeseries_calculation", question, sql, "number", "percent")


def _valuation(spec):
    code, name = spec
    question = (f"计算{name}（{code}）截至 2025-12-31 的 PB 历史分位：样本从 2019-01-02 开始，"
                "当前值取截止日前最近交易日，分位定义为 PB 小于或等于当前值的有效交易日占比。")
    sql = ("WITH sample AS (SELECT trade_date,pb FROM valuations "
           f"WHERE code='{code}' AND trade_date BETWEEN DATE '2019-01-02' AND DATE '2025-12-31' "
           "AND pb IS NOT NULL), current_value AS "
           "(SELECT pb FROM sample ORDER BY trade_date DESC LIMIT 1) "
           "SELECT 100.0*sum(CASE WHEN s.pb <= c.pb THEN 1 ELSE 0 END)/count(*) "
           "FROM sample s CROSS JOIN current_value c")
    return _base("valuation_percentile", question, sql, "number", "percent", ["large_result"])


def _filter(spec):
    industry, year, wording, condition = spec
    question = (f"在本项目{industry}股票池中，筛选 {year} 年{wording}的公司。"
                "只提交符合条件的股票代码；结果顺序不限。")
    sql = ("SELECT f.code FROM financials f JOIN stocks s USING (code) "
           f"WHERE s.industry='{industry}' AND year(f.report_date)={year} AND {condition} "
           "ORDER BY f.code")
    return _base("conditional_filter", question, sql, "list")


def _trap(spec):
    code, name, year = spec
    question = f"{name}（{code}）{year} 年的毛利率是多少？"
    sql = "SELECT 'not_applicable'"
    return _base("applicability_trap", question, sql, "not_applicable")


BUILDERS: list[tuple[Callable[[Any], dict], int, list]] = [
    (_single, 4, SINGLE), (_ranking, 4, RANKING), (_cagr, 3, CAGR),
    (_valuation, 3, VALUATION), (_filter, 3, FILTERS), (_trap, 3, TRAPS),
]


def build_questions() -> tuple[list[dict], list[dict]]:
    dev, test = [], []
    for builder, dev_count, specs in BUILDERS:
        dev.extend(builder(spec) for spec in specs[:dev_count])
        test.extend(builder(spec) for spec in specs[dev_count:])
    for prefix, records in (("d", dev), ("t", test)):
        for index, record in enumerate(records, 1):
            record["id"] = f"{prefix}{index:03d}"
            if record["id"] in REVIEWED:
                record["verified_by_author"] = True
                record["note"] = REVIEW_PREFIX + REVIEWED[record["id"]]
    return dev, test


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records
    )
    # 显式写 LF：与 .gitattributes 的 eol=lf 一致，记录的题集哈希在别的机器上才能复现
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    dev, test = build_questions()
    if len(dev) != 20 or len(test) != 60:
        raise RuntimeError(f"题数错误：dev={len(dev)}, test={len(test)}")
    write_jsonl(DATASET_DIR / "dev.jsonl", dev)
    write_jsonl(DATASET_DIR / "test.jsonl", test)
    print(json.dumps({"dev": len(dev), "test": len(test)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
