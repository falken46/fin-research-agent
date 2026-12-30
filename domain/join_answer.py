"""E3.2 跨表占比，沿会话证据链独立复算两个全样本阈值。"""

from __future__ import annotations

import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date

import pyarrow.parquet as pq

from domain.pb_answer import CN, DAY, FRAC, count_value, raw_counts
from harness.artifacts import ArtifactStore

QUERY_FIELDS = {"query_valuation": "pb", "query_prices": "close_hfq"}
REQUEST = re.compile(
    r"(?P<name>[^()]+)\((?P<code>\d{6})\)在(?P<start>\d{4})-01-01至(?P<end>\d{4})-12-31"
    r"的日度PB与后复权收盘价按日期内连接,"
    r"(?:剔除两列任一缺失的行。计算|先去掉任一列缺失的行。请算出)后复权收盘价"
    r"(?P<op>>|<=)全样本(?P<metric>均值|中位数)的交易日中,PB高于全样本PB中位数的占比。"
    r"(?:请用沙箱计算,注明分子、分母及样本区间。结果用百分数表示,保留两位小数。"
    r"|用沙箱计算。列出完整区间和命中数/筛选后交易日数,百分数保留两位小数。)"
)


def _plain(text):
    return re.sub(r"[\s*]", "", unicodedata.normalize("NFKC", text))


@dataclass(frozen=True)
class JoinProof:
    name: str
    code: str
    start: int
    end: int
    metric: str
    op: str
    hits: int
    total: int
    sample: int
    artifact: str
    first_day: date | None = None
    last_day: date | None = None
    price_threshold: float | None = None
    pb_median: float | None = None
    missing: int | None = None

    @property
    def value(self):
        return 100 * self.hits / self.total

    def _answer(self, value):
        return (
            f"{self.name}（{self.code}）{self.start}-01-01 至 {self.end}-12-31，"
            f"后复权收盘价 {self.op} 全样本{self.metric}的交易日中，"
            f"PB 严格高于全样本 PB 中位数的占比为 {self.hits}/{self.total} = {value:.2f}%。"
        )

    def card(self):
        return (
            self._answer(self.value)
            + "日度 PB 与后复权收盘价按日期内连接，剔除任一缺失后先对全样本计算两个阈值。"
            + f"已复核 query_valuation、query_prices 两份原表及沙箱结果。产物 {self.artifact}。"
        )

    def fault(self):
        return self._answer(self.value + (1 if self.value <= 99 else -1))

    def review_card(self):
        """额外事实只供去组别评审。生成仍使用原 card，不依赖参考答案。"""
        facts = self._answer(self.value) + (
            f"按交易日内连接并剔除两列任一缺失的记录后，全样本 {self.sample} 行。"
            f"先筛选价格得到 {self.total} 日，其中 PB 命中 {self.hits} 日，"
            f"未命中 {self.total - self.hits} 日。"
        )
        if self.first_day and self.last_day:
            facts += f"实际交易日范围 {self.first_day} 至 {self.last_day}。"
        if self.price_threshold is not None and self.pb_median is not None:
            facts += (
                f"全样本后复权收盘价{self.metric}为 {self.price_threshold} 元，"
                f"全样本 PB 中位数为 {self.pb_median} 倍。"
            )
        return facts

    def issues(self, answer):
        return self._issues(answer, roles=False)

    def role_issues(self, answer):
        return self._issues(answer, roles=True)

    def _issues(self, answer, *, roles):
        text = re.sub(r"市净率|pb", "PB", _plain(answer), flags=re.I)
        text = (
            text.replace("平均值", "均值")
            .replace("≤", "<=")
            .replace("收盘价(后复权)", "后复权收盘价")
        )
        errors = []
        if roles:
            text = _check_details(self, text, errors)
        if self.name not in text or re.findall(r"(?<!\d)\d{6}(?!\d)", text) != [self.code]:
            errors.append("entity")

        gap = r"(?:至|到|[-~—–−]+)"
        dates = (
            rf"{self.start}(?:[-/.]0?1[-/.]0?1|年1月1日){gap}"
            rf"{self.end}(?:[-/.]12[-/.]31|年12月31日)"
        )
        years = rf"{self.start}年?{gap}{self.end}年"
        if self.start == self.end:
            years += rf"|{self.start}年"
        period = rf"(?<!\d)(?:{dates}|{years})(?!\d|[-/.]\d)"
        rest, matched = re.subn(period, "", text)
        if (
            not matched or re.search(r"(?<!\d)(?:19|20)\d\d(?:年|[-/]\d)", rest)
        ) and "period" not in errors:
            errors.append("period")

        # 两个阈值都应先由内连接去空后的全样本计算。不可在价格子集上重算 PB 中位数。
        op = (
            r"(?:>|高于|大于|超过)"
            if self.op == ">"
            else r"(?:<=|不高于|小于等于|小于或等于|低于或等于)"
        )
        price = rf"后复权收盘价(?:严格)?{op}(?:其)?全样本(?:后复权收盘价|收盘价)?的?{self.metric}"
        pb = r"PB(?:严格)?(?:>|高于|大于|超过)(?:其)?全样本(?:的?PB)?的?中位数"
        if (
            not re.search(price, text)
            or not re.search(pb, text)
            or re.search(
                r"前复权|不复权|按年|各年|子样本|子集|按月|均值的变化|中位数的变化|外连接|填充",
                text,
            )
            or re.search(
                pb + r"的?(?:交易日|天数)(?:中|为分母)|" + price + r"的?(?:交易日|天数)为分子", text
            )
            or re.search(r"PB(?:不|未)(?:高于|大于|超过)|[≥]|(?:中位数|均值)\(含等", text)
            or re.search(r"[<>]|[高低大小]于|超过", re.sub(price + "|" + pb, "", text))
        ):
            errors.append("comparison")
        counts_ok = _role_counts(self, rest, price, pb) if roles else self._counts_ok(rest)
        if not counts_ok:
            errors.append("counts")
        if (
            re.findall(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)%", text) != [f"{self.value:.2f}"]
            or text.count("%") != 1
        ):
            errors.append("percentage")
        if re.search(r"预示|买入|卖出|上涨|下跌|必涨|必跌|值得投资|[高低]估|因果|未来股价", text):
            errors.append("unsupported_claim")
        return errors

    def _counts_ok(self, text):
        # 分数和明示的角色可以共存，两套数字都要正确。
        text = re.sub(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m[0].replace(",", ""), text)
        pair = (self.hits, self.total)
        if FRAC.search(text) and "分子" in text and "分母" in text:
            fractions = list(FRAC.finditer(text))
            return (
                len(fractions) == 1
                and raw_counts(fractions[0][0]) == pair
                and raw_counts(FRAC.sub("", text)) == pair
            )
        return raw_counts(text) == pair


def _check_details(proof, text, errors):
    """只移除经原表独立复算相符的额外日期、阈值，再核对请求区间与计数。"""
    if proof.first_day and proof.last_day:
        actual = (
            rf"实际(?:有效)?交易(?:日(?:范围|区间)?|区间)(?:为|:)?{proof.first_day}"
            rf"(?:至|到|[-~—–−]+){proof.last_day}(?!\d)"
        )
        text = re.sub(actual, "实际样本", text)
    if re.search(r"实际(?:有效)?交易(?:日(?:范围|区间)?|区间)(?:为|:)?\d{4}[-/.年]", text):
        errors.append("period")
    for name, expected, unit in (
        (rf"全样本(?:后复权收盘价|收盘价)?的?{proof.metric}", proof.price_threshold, "元"),
        (r"全样本(?:的?PB)的?中位数", proof.pb_median, "倍"),
    ):
        pattern = rf"({name})\((?:约|约为|为)?([+-]?\d+(?:\.\d+)?)(元|倍)?\)"
        for match in re.finditer(pattern, text):
            value = match[2]
            precision = len(value.partition(".")[2])
            if (
                expected is None
                or match[3] not in (None, unit)
                or not math.isclose(
                    float(value), expected, abs_tol=0.5 * 10 ** (-precision), rel_tol=1e-12
                )
            ):
                errors.append("threshold")
                break
        text = re.sub(pattern, r"\1", text)
    return text


def _count_role(left, right):
    """由相邻描述而非数字大小推断计数角色。显式标签与条件不一致则拒绝。"""
    roles = set()
    if "分子" in left or re.match(r"(?:作|为)分子", right):
        roles.add("hits")
    if "分母" in left or re.match(r"(?:作|为)分母", right):
        roles.add("total")
    if "未命中" in left or right.startswith("未命中"):
        roles.add("miss")
    elif "价筛" in left or re.match(r"(?:的|满足|符合)价筛", right):
        roles.add("total")
    elif "值筛" in left or re.match(r"(?:的|满足|符合)值筛", right):
        roles.add("hits")
    elif re.search(r"筛选结果|筛选后|过筛|占全部|占$", left):
        roles.add("total")
    elif re.search(r"全样本|实际样本|纳入|去空后", left):
        roles.add("sample")
    elif re.search(r"其中|命中", left):
        roles.add("hits")
    elif not roles and re.search(r"(?:共计?|共有|合计)$", left):
        roles.add("sample")
    return roles.pop() if len(roles) == 1 else None


def _role_counts(proof, text, price, pb):
    text = re.sub(price, "价筛", text)
    text = re.sub(pb, "值筛", text)
    text = re.sub(rf"(?<!\d){proof.code}(?!\d)|[+-]?\d+(?:\.\d+)?%|a_[0-9a-f]{{8}}", "", text)
    text = re.sub(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m[0].replace(",", ""), text)
    expected = dict(
        hits=proof.hits, total=proof.total, sample=proof.sample, miss=proof.total - proof.hits
    )
    seen = set()
    for pair in FRAC.finditer(text):
        if re.search(r"(?<!分子/)分[子母](?:为|是|=|:)?$", text[: pair.start()]):
            return False
        if (count_value(pair["n"]), count_value(pair["d"])) != (proof.hits, proof.total):
            return False
        seen.update(("hits", "total"))
    text = FRAC.sub(",", text)
    # 按标点和前一数字截断上下文，避免把更早的价格条件移给后续 PB 命中数。
    count = rf"(?P<n>\d+|{CN}(?={DAY}))(?:{DAY}|个|行|项)?"
    pos = 0
    for m in re.finditer(count, text):
        if m.start() and text[m.start() - 1] in ".-负+":
            return False
        left = re.split(r"[,;、。()]", text[pos : m.start()])[-1]
        role = _count_role(left, text[m.end() :])
        if not role or count_value(m["n"]) != expected[role]:
            return False
        seen.add(role)
        pos = m.end()
    return {"hits", "total"} <= seen


def _series(store, aid, column, expected, request):
    table = pq.read_table(store.table_path(aid), columns=["code", "trade_date", column])
    if table.num_rows != expected:
        raise ValueError("row count mismatch")
    series = {}
    for row in table.to_pylist():
        day = date.fromisoformat(str(row["trade_date"]))
        if (
            day in series
            or row["code"] != request["code"]
            or not int(request["start"]) <= day.year <= int(request["end"])
        ):
            raise ValueError("invalid join key")
        value = row[column]
        if value is not None and not math.isfinite(value):
            raise ValueError("non-finite series")
        series[day] = value
    return series


def _proof(store, inputs, tables, request):
    by_column = {tables[aid][0]: aid for aid in inputs}
    if set(by_column) != {"pb", "close_hfq"}:
        return None
    pb, prices = [
        _series(store, by_column[col], col, tables[by_column[col]][1], request)
        for col in ("pb", "close_hfq")
    ]
    dates = [
        d for d in sorted(pb.keys() & prices.keys()) if pb[d] is not None and prices[d] is not None
    ]
    start, end = int(request["start"]), int(request["end"])
    if not dates or {d.year for d in dates} != set(range(start, end + 1)):
        return None
    price_stat = statistics.mean if request["metric"] == "均值" else statistics.median
    threshold = price_stat(prices[d] for d in dates)
    median = statistics.median(pb[d] for d in dates)
    selected = [d for d in dates if (prices[d] > threshold) == (request["op"] == ">")]
    if not selected:
        return None
    return JoinProof(
        request["name"],
        request["code"],
        start,
        end,
        request["metric"],
        request["op"],
        sum(pb[d] > median for d in selected),
        len(selected),
        len(dates),
        "、".join(by_column[k] for k in ("pb", "close_hfq")),
        first_day=dates[0],
        last_day=dates[-1],
        price_threshold=threshold,
        pb_median=median,
        missing=len(pb.keys() & prices.keys()) - len(dates),
    )


def _corroborates(stdout, proof):
    # 显式分数和百分比均须相符。纯计数输出至少要分别出现两项，包括分子等于分母时。
    pairs = re.findall(r"(?<![\d./-])(\d+)\s*/\s*(\d+)(?![\d./-])", stdout)
    percentages = re.findall(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*[%％]", stdout)
    if any((int(n), int(d)) != (proof.hits, proof.total) for n, d in pairs):
        return False
    if any(abs(float(x) - proof.value) > 0.00501 for x in percentages):
        return False
    numbers = Counter(re.findall(r"(?<![\d.\-])\d+(?:\.\d+)?(?!\d)", stdout))
    return Counter((str(proof.hits), str(proof.total))) <= numbers or any(
        abs(float(x) - proof.value) <= 0.00501 for x in numbers
    )


def _verified(request, trace, store):
    calls, tables, executions = {}, {}, {}
    for event in trace:
        if event["session_id"] != trace[0]["session_id"]:
            continue
        kind, p = event["type"], event["payload"]
        if kind == "answer_submitted":
            break
        if kind not in ("tool_call_proposed", "sandbox_executed", "tool_finished"):
            continue
        key = event["turn"], p["tool_call_id"]
        if kind == "tool_call_proposed":
            calls[key] = p
            continue
        if kind == "sandbox_executed":
            if p["exit_code"] == 0 and not p.get("rejected") and key in calls:
                executions[key] = p["inputs"]
            continue
        call = calls.pop(key, None)
        tool = p["tool"]
        if (
            not call
            or not p["ok"]
            or tool != call["tool"]
            or tool not in (*QUERY_FIELDS, "run_python")
        ):
            continue
        result = json.loads(p["content"])
        if not result["ok"]:
            continue
        args, data = json.loads(call["arguments"]), result["data"]
        if tool in QUERY_FIELDS:
            column = QUERY_FIELDS[tool]
            code = request["code"]
            if (
                args["codes"] == [code]
                and args["start_date"] == request["start"] + "-01-01"
                and args["end_date"] == request["end"] + "-12-31"
                and column in args["metrics"]
                and data["truncated"] is False
                and column in data["fields"]
                and data["names"].get(code) == request["name"]
                and result.get("artifact_id")
            ):
                tables[result["artifact_id"]] = (column, result["summary"]["rows"])
            continue
        inputs = args.get("inputs", [])
        if (
            len(inputs) != 2
            or executions.get(key) != inputs
            or not all(a in tables for a in inputs)
            or data.get("stdout_truncated", False) is not False
        ):
            continue
        proof = _proof(store, inputs, tables, request)
        if proof and _corroborates(data["stdout"], proof):
            return proof
    return None


def verified_join(question: str, trace: list[dict], store: ArtifactStore) -> JoinProof | None:
    """只核验本会话的两张未截断表和同一次成功沙箱执行，缺失或矛盾时不生成事实卡。"""
    request = REQUEST.fullmatch(_plain(question))
    if not request or not trace or trace[0].get("payload", {}).get("question") != question:
        return None
    try:
        return _verified(request, trace, store)
    except (KeyError, ValueError, OSError, TypeError, OverflowError, AttributeError):
        return None
