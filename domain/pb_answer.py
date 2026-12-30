"""E3 专用。只接受可确定方向、期间和原始计数的年度 PB 占比答复。"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from domain.final_answer import PBProof

DIGITS = "零一二三四五六七八九"
CN = r"[零〇一二两三四五六七八九十百千]+"
DAY = r"(?:个)?(?:有效)?(?:交易日|天|日)"
COUNT = rf"(?<![\d.负+\-])(?P<n>\d+|{CN})(?![\d.])"
FRAC = re.compile(rf"{COUNT}(?:{DAY})?[/÷]" + COUNT.replace("<n>", "<d>") + rf"(?:{DAY})?")
LABEL = re.compile(rf"分(?P<role>子|母)(?:为|是|=|:)?{COUNT}(?:{DAY})?")
DATED_COUNT = re.compile(rf"{COUNT}{DAY}")
ANNUAL = (
    r"当年|各自?的?(?:自然)?年|所[在属](?:的)?(?:自然)?年|每(?:个)?(?:自然)?年|"
    r"逐年|该年|对应(?:的)?(?:自然)?年|按自然年"
)
RELATION = re.compile(r"高于|大于|超过|低于|小于|[<>]")


def count_value(raw: str) -> int | None:
    """不拼接零散数字。汉字只接受逐位或规范递减的千百十进位。"""
    if len(raw) > 12:
        return None
    if raw.isdecimal():
        return int(raw)
    raw = raw.replace("两", "二").replace("〇", "零")
    if all(c in DIGITS for c in raw):
        return int("".join(str(DIGITS.index(c)) for c in raw))
    remaining = raw
    value = 0
    for unit, base in (("千", 1000), ("百", 100), ("十", 10)):
        if unit not in remaining:
            continue
        front, remaining = remaining.split(unit, 1)
        if front == "" and not value and unit == "十":
            front = "一"
        if len(front) != 1 or front not in DIGITS[1:]:
            return None
        value += DIGITS.index(front) * base
        if remaining.startswith("零"):
            remaining = remaining[1:]
    if remaining and (len(remaining) != 1 or remaining not in DIGITS[1:]):
        return None
    return value + (DIGITS.index(remaining) if remaining else 0)


def raw_counts(text: str, *, refined=True):
    """提取唯一一对有角色的原始计数，拒绝相同比率的缩放分数或矛盾的多组计数。"""
    if refined:
        # “交易日为 N 个”与“N 个交易日”同义。保留上下文以判定分子、分母。
        text = re.sub(
            rf"(交易日(?:总数|数)?(?:共计?|共有|为|有|是|:)?){COUNT}个(?!有效交易日|交易日)",
            r"\1\g<n>天",
            text,
        )
    fractions = list(FRAC.finditer(text))
    labels = list(LABEL.finditer(text))
    if fractions:
        if refined and len(fractions) == 1 and not labels:
            other = FRAC.sub("", text)
            if DATED_COUNT.search(other):
                m = fractions[0]
                pair = count_value(m["n"]), count_value(m["d"])
                return pair if raw_counts(other) == pair else None
        if len(fractions) != 1 or labels or DATED_COUNT.search(FRAC.sub("", text)):
            return None
        m = fractions[0]
        return count_value(m["n"]), count_value(m["d"])
    if labels:
        counts = {m["role"]: count_value(m["n"]) for m in labels}
        if len(labels) != 2 or DATED_COUNT.search(LABEL.sub("", text)):
            return None
        return counts.get("子"), counts.get("母")
    days = list(DATED_COUNT.finditer(text))
    if len(days) != 2:
        return None
    first, second = days
    left = text[: first.start()]
    between = text[first.end() : second.start()]
    a, b = count_value(first["n"]), count_value(second["n"])
    total_first = bool(
        re.search(r"(?:共计?|共有|总计|全部|总共)$", left)
        or re.match(r"(?:之?中|里|内|,?其中)", between)
    )
    total_last = bool(re.search(r"(?:占(?:全部|总共)?|共计?|总计|总共|全部|在)$", between))
    if refined:
        # “符合条件的交易日共 x 天，占全部 y 天”中的“共”只修饰命中数。
        total_last |= bool(
            re.search(r"(?:占(?:全部)?|全部)(?:有效)?交易日(?:总数)?(?:为|有|共计?)?$", between)
            or re.search(r"(?:有效)?交易日总数(?:为|是|:)?$", between)
        )
        if (
            total_last
            and re.search(r"交易日共计?$", left)
            and not re.search(r"(?:全部|所有|总)(?:有效)?交易日共计?$", left)
        ):
            total_first = False
    if total_first == total_last:
        return None
    return (b, a) if total_first else (a, b)


def relation_ok(text, metric, expected, *, refined=True):
    if refined:
        text = re.sub(r"(?:等值|相等)(?:交易)?日不计入分子", "", text)
        if re.search(rf"{metric}的?(?:变化|变动|增幅|涨幅|增长率|差值)", text):
            return False
    # 先排除否定包含等号的解释，再识别真正的不严格比较。
    text = re.sub(r"(?:不含|不包括|不计入?|排除|剔除)(?:等于|相等|等值|等号)", "", text)
    if re.search(
        r"[<>]=|[≤≥≦≧]|(?:或|含|包括|计入|包含)?(?:等于|相等|等值|等号)|"
        r"(?:未|不|并非|没有)(?:严格)?(?:[大小低高]于|超过|[<>])|[<>](?:含|[(]含)",
        text,
    ):
        return False
    signs = list(RELATION.finditer(text))
    if len(signs) != 1:
        return False
    m = signs[0]
    left, right = text[: m.start()], text[m.end() :]
    op = ">" if m[0] in {">", "大于", "高于", "超过"} else "<"
    if refined and metric not in right and re.match(r"比较", right):
        if re.search(
            rf"(?:日度|每日|当日)PB(?:按自然年)?与(?:当年|该年)PB{metric}(?:作|做)严格$", left
        ):
            return op == expected
    if metric in left and metric not in right and re.match(r"(?:当日|每日|日度|该日)?PB", right):
        return op != expected
    return op == expected and metric in right and "PB" in left


def strict_issues(answer: str, proof: PBProof, *, refined=True):
    text = re.sub(r"[\s*]", "", unicodedata.normalize("NFKC", answer))
    text = re.sub("市净率|pb", "PB", text, flags=re.I).replace("平均值", "均值")
    # 仅消除合法的三位分组。7,87 等不合法分组不可被修成 787。
    text = re.sub(r"(?<!\d)(?<!\d,)\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m[0].replace(",", ""), text)
    errors = []
    if proof.name not in text or re.findall(r"(?<!\d)\d{6}(?!\d)", text) != [proof.code]:
        errors.append("entity")
    gap = r"(?:至|到|[-~—–−]+)"
    years = rf"{proof.start}年?{gap}{proof.end}年?"
    dates = (
        rf"{proof.start}(?:[-/.]0?1[-/.]0?1|年1月1日){gap}{proof.end}(?:[-/.]12[-/.]31|年12月31日)"
    )
    period = rf"(?<!\d)(?:{dates}|{years})(?!\d|[-/.]\d|月)"
    if not re.search(period, text):
        errors.append("period")
    names = set(re.findall("均值|中位数|[上下]四分位数", text))
    if "PB" not in text or names != {proof.metric}:
        errors.append("metric")
    if "四分位" in proof.metric and re.search("非线性|最近邻|向上取整|向下取整|不插值", text):
        errors.append("metric")
    if not relation_ok(text, proof.metric, proof.op, refined=refined):
        errors.append("comparison")
    if (
        "交易日" not in text
        or (
            refined
            and re.search(
                r"不计等于.{0,10}的交易日|分母.{0,5}(?:排除|剔除|不计|不含)(?:相等|等值|等于)",
                text,
            )
        )
        or not re.search(ANNUAL, text)
        or re.search(
            r"简单平均|按?年(?:度)?等权|各年.{0,3}平均|跨年统一|全期统一|全区间|按月|按季度|按周|按自然日",
            text,
        )
    ):
        errors.append("weighting")
    stripped = re.sub(period, "", text)
    if raw_counts(stripped, refined=refined) != (proof.hits, proof.total):
        errors.append("counts")
    values = re.findall(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)%", text)
    if values != [f"{proof.value:.2f}"] or text.count("%") != 1:
        errors.append("percentage")
    if re.search(
        r"预示|买入|卖出|必涨|必跌|必然|上涨|下跌|未来股价|值得投资|说明.{0,6}[低高]估",
        text,
    ):
        errors.append("unsupported_claim")
    return errors


def normalize_candidate(answer):
    """补验后提出的离线候选，仅转换含义唯一的重复说明和后置标签。"""
    text = re.sub(r"\s", "", unicodedata.normalize("NFKC", answer))
    # 仅当正向陈述与括号中的严格方向相同，才合并重复说明。
    for operators in ("大于|高于|>", "小于|低于|<"):
        main = rf"(?:日度|当日|每日)PB(?:严格)?(?:{operators})(?:各自自然年|当年)PB(?:均值|中位数)"
        note = rf"\(严格(?:{operators}),不含等于\)"
        if re.search(main, text) and len(re.findall(r"[大小高低]于|[<>]|超过", text)) == 2:
            text = re.sub(note, "", text)
    # 保留原比较条件和数值。仅重排明确写出的两个标签，不推断数字角色。
    return re.sub(
        r"以(\d+)个((?:日度|当日|每日)PB(?:严格)?(?:大于|高于|小于|低于|[<>])"
        r"(?:各自自然年|当年)PB(?:均值|中位数)的交易日)为分子[、,](\d+)个有效交易日为分母",
        r"\2,分子为\1个交易日,分母为\3个有效交易日",
        text,
    )
