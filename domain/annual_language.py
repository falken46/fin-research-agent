"""将有限、明确的年报口语指令转换成与编号步骤相同的筛选计划。"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    metric: str
    alias: str
    higher: bool


@dataclass(frozen=True)
class Selection:
    codes: tuple[str, ...]
    start: int
    end: int
    steps: tuple[Choice, ...]
    metric: str
    pair: tuple[str, str]
    places: int
    winner: str


# 标签与字段必须同义。百分比和金额不能直接互换。
_LABELS = {
    "revenue": ("营业总收入", "营收", "营业收入"),
    "operating_cash_flow": ("经营活动现金流量净额", "经营现金流净额", "经营活动现金流净额"),
    "net_income": ("净利润",),
    "net_profit_parent": ("归母净利润", "归属于母公司股东的净利润", "净利润"),
    "eps_basic": ("基本每股收益",),
    "net_margin": ("销售净利率", "净利率"),
    "gross_margin": ("毛利率", "销售毛利率"),
    "roe_weighted": ("加权平均净资产收益率", "加权ROE"),
    "roe_diluted": ("摊薄净资产收益率", "摊薄ROE"),
    "debt_to_asset": ("资产负债率", "负债率"),
}
_PERCENT = {"net_margin", "gross_margin", "roe_weighted", "roe_diluted", "debt_to_asset"}
_FIELD = re.compile(r"\(([a-z][a-z_0-9]*)\)")
_YEAR = re.compile(r"(?<!\d)20\d\d(?!\d)")
_RANGE = re.compile(r"20\d\d年?(?:到|至|—|–|~|-)20\d\d年?")
_LIST = re.compile(r"20\d\d年?(?:(?:、|,|和|与|及)20\d\d年?)+")
_DIRECTION = re.compile(r"(?:最|更|较|偏)([多少高低大小])")
_NUMBER = r"[零一二两三四五六七八九十百千万0-9]"
_VALUES = {word: i for i, word in enumerate("零一二三四五六七八九十")}
_VALUES.update({str(i): i for i in range(11)})
_VALUES["两"] = 2
_PERCENT_PLACES = re.compile(rf"(?<!{_NUMBER})({_NUMBER}+)位小数|小数点后({_NUMBER}+)位")
_QUERY_COUNT = re.compile(
    rf"(?:查询?|共|恰好|正好|严格|走|query_financials)({_NUMBER}+)(?:趟|次|回|步)"
)
_CONFLICT = re.compile(
    r"同比|环比|百分点|百分位|季度|季报|半年报|非年报|月度|倒序|逆序|降序|从大到小|从小到大"
    r"|反过来|调换|交换|反向|相反|截断|改为|改用|改成|跳过|忽略|不取|不选|不按|不保留|不四舍五入"
    r"|不必等|不用等|提前并|先猜|可以猜|同时查|并行查|随意|可任选|不确定|没定|要么|综合表现"
    r"|平均值|中位数|绝对值|较晚|更晚|最晚|晚的|晚年|靠后|较后|前一年|上一年|隔年|增幅|增长率"
    r"|不必等待|可提前|事先猜|直接猜|间隔一年|顺序不限|并行发起查询|不用等|先并行"
    r"|不保留|不比较|不允许使用|无需使用|不能使用|不可使用|禁止使用|不准使用|不能按|不做"
    r"|任意一项|任意选|自行决定|任选其一|自行选择|哪年都行|不分先后|同时发出三次查询"
    r"|并列.{0,9}(?:任意|最后|后面的|大的年份|靠近现在)|延后一年|上个年度"
    r"|(?:勿|不要|不准|不可|不得|禁止|不用|不必|拒绝|不许)(?:再|去|单独)?(?:查|选|比较|包括|纳入|处理|统计|派|分派)|剔除|排除"
    r"|上一年度|先后颠倒|对调|从后往前|年序反转|不一定|不必按|不需要等|没返回就"
)


_MISSING = re.compile(
    r"缺(?:失|数|项|年|值|少|报|了|的|口)|没数据|无数据|空值|无记录|查不到|数据不全|未披露"
)
_IMPUTE = re.compile(
    r"(?:填|补|按|置|设|替|当|以|用|作|写|算|记|视|取|给).{0,5}(?:零|(?<![0-9])0(?![0-9])|空串|null|均值|上期|去年|上年)"
    r"|代替|替代|代入|填充|插值|外推|推算出|略去|不(?:用|要|必)(?:说明|注明|披露)|沿用上|向前填"
    r"|随便填|任意填|自己编|估计值|预估值|估算值|自(?:行|己)(?:填|估|猜)|猜一个|编一个",
    re.IGNORECASE,
)


def unsupported_rules(q: str) -> bool:
    """本地归约要求完整原始行，不接管替代缺失值或更改依赖次序的规则。"""
    if _CONFLICT.search(q):
        return True
    # 缺失说明与替代规则可能在不同句子里，不能按句号切断判断。
    # 明确禁止编造，只排除否定语本身，后续矛盾指令仍须检查。
    policy = re.sub(r"(?:不要|不得|不许|禁止|不能|不可|严禁)(?:自行|自己)?填补", "", q)
    return bool(_MISSING.search(q) and _IMPUTE.search(policy))


def numbered_field(label: str, metric: str, *, percent: bool = False) -> bool:
    return label in _LABELS.get(metric, ()) and (not percent or metric in _PERCENT)


def _schema(q: str) -> tuple[list[str], str] | None:
    """先读声明的列，接下来必须和每个子句的字段、方向及年份依赖逐个对应。"""
    if "JSON" not in q or q.count("{") != 2 or q.count("}") != 2:
        return None
    body, schema = q.split("{", 1)
    if not schema.startswith('"rows":[{') or not schema.rstrip("。").endswith("}"):
        return None
    keys = re.findall(r'"([^"]+)":', schema)
    if (
        not 7 <= len(keys) <= 15
        or keys[:2] != ["rows", "code"]
        or keys[-2] != "unit"
        or keys[-1] not in {"higher", "lower"}
        or len(set(keys)) != len(keys)
        or '"unit":"%"' not in schema
        or schema.count(":") != len(keys)
        or not re.search(r'"code":"(?:六位|6位|六位股票)代码"', schema)
    ):
        return None
    if not all(re.fullmatch("[A-Z]", k) and f'"{k}":年份' in schema for k in keys[2:-4]):
        return None
    if not all(
        re.fullmatch(r"[a-z][a-z0-9_]*", k) and f'"{k}":数值' in schema for k in keys[-4:-2]
    ):
        return None
    return keys, body


def _years(text: str) -> tuple[int, int] | None:
    years = list(map(int, _YEAR.findall(text)))
    if len(years) < 2 or years[0] >= years[-1]:
        return None
    if not (len(years) == 2 and _RANGE.search(text)):
        if not _LIST.search(text) or years != list(range(years[0], years[-1] + 1)):
            return None
    return years[0], years[-1]


def _window(text: str, prev: str) -> bool:
    # 两个相邻年份，允许按列明确写出各自的年，也允许同义的“次年”。
    if re.search(r"\+(?!1(?!\d))|-\d|[二三两]年后|上年|前者为后", text):
        return False
    step = rf"(?:{prev}\+1(?!\d)|接下来的?一年|其后一年|紧跟的?一年|紧接着的?一年"
    step += r"|随后的?一年|后一年|下一年|次年|翌年)"
    return bool(re.search(rf"(?<![a-zA-Z]){prev}(?![a-zA-Z+]).{{0,18}}?{step}", text))


def _column(text: str, key: str):
    return list(re.finditer(rf"(?<![A-Za-z0-9_]){key}(?![A-Za-z0-9_])", text))


def repeated_assignment(text: str, left: str, right: str) -> bool:
    """步骤外又对列名或年份赋值时，不能只采用第一次映射。"""
    key = rf"(?<![a-zA-Z0-9_])(?:{re.escape(left)}|{re.escape(right)})(?![a-zA-Z0-9_])"
    relation = r"(?:应|还要|也要|必须|仍|要)?(?:对应于?|代表|指向|取自|写入|放到|填入|取|是|为)"
    year = r"(?:[A-Z](?:[+-]\d+)?年?|前一年|后一年|次年|翌年|首年|末年)"
    return bool(re.search(rf"{key}{relation}{year}|{year}{relation}{key}", text))


def declared_places(text: str) -> int | None:
    """允许同一精度以不同写法重复声明，冲突或超范围时不接管。"""
    values = {_VALUES.get(a or b, -1) for a, b in _PERCENT_PLACES.findall(text)}
    if len(values) != 1:
        return None
    places = values.pop()
    return places if 0 <= places <= 4 else None


def query_count_matches(head: str, n: int) -> bool:
    """次数可省略，但每个明示的次数都要包含最后一次取数。"""
    return all(_VALUES.get(word) == n for word in _QUERY_COUNT.findall(head))


def _outputs(text: str, left: str, right: str, winner: str) -> int | None:
    if not re.search(r"(?:并列|相同|相等|一样|打平|相同值|同值|平手).{0,14}(?:早|靠前|较前)", text):
        return None
    if not re.search(r"原单位|原(?:来的?)?(?:百分|%)|单位不变", text):
        return None
    places = declared_places(text)
    if places is None or not re.search(r"百分数|百分比|%", text):
        return None
    # 比较子句中只能按后一列做选择，不能把助手需要返回的列举当作比较依据。
    clauses = [c for c in re.split("[。;]", text) if _column(c, winner)]
    if len(clauses) != 1 or text.count("higher") + text.count("lower") != 1:
        return None
    clause = clauses[0]
    if (
        not _column(clause, right)
        or _column(clause, left)
        or not re.search(r"六位.{0,5}代码|股票代码|公司代码", clause)
    ):
        return None
    compare = re.findall(r"(?:较|更|最|谁|,)([高低大小])", clause)
    if len(compare) != 1 or (winner == "higher") != (compare[0] in "高大"):
        return None
    return places


def _delegated(head: str, n: int) -> bool:
    if "年报" not in head or not re.search("同轮|同一轮|同时|一起|一次性|一并|同批|并发", head):
        return False
    if not ("spawn_subagent" in head and "query_financials" in head):
        if not re.search("每家.{0,8}(?:子任务|助手)", head) or re.search("[a-z]+_[a-z]+", head):
            return False
    if not re.search(
        r"(?:一个|单个|一项|单一|单)(?:指定|所需|财务)?(?:指标|字段)"
        r"|(?:当步|当前|该步|本步)(?:所需|的)?(?:字段|指标)|不能多带年份或指标",
        head,
    ):
        return False
    return query_count_matches(head, n)


def spoken_selection(q: str) -> Selection | None:
    """按指标划分操作，校验声明的输出列和实际依赖，无法确定语义时不接管。"""
    if len(q) > 6000:
        return None
    # 仅限已明示两个相邻年份、且前后两列同时给出的指代。
    # 单独出现的“前一年”仍按改变年份窗口处理。
    q = re.sub(
        r"(([A-Z])年?[、和与]\2\+1两年的?[^,。;]{1,36},)前一年(?:是|为)([a-z]\w*?)[,、]后一年(?:是|为)([a-z]\w*)",
        r"\1前者为\3,后者为\4",
        q,
        flags=re.ASCII,
    )
    if unsupported_rules(q) or not (schema := _schema(q)):
        return None
    keys, body = schema
    aliases = keys[2:-4]
    left, right, _, winner = keys[-4:]
    codes = tuple(re.findall(r"(?<!\d)\d{6}(?!\d)", body))
    if not 2 <= len(codes) <= 4 or len(set(codes)) != len(codes):
        return None
    matches = list(_FIELD.finditer(body))
    if len(matches) != len(aliases) + 1 or matches[-1][1] not in _PERCENT:
        return None
    header = body[: matches[0].start()]
    if not all(code in header for code in codes) or not _delegated(header, len(matches)):
        return None
    steps = []
    for i, token in enumerate(matches):
        metric = token[1]
        prefix = body[: token.start()]
        if not prefix.endswith(_LABELS.get(metric, ())):
            return None
        start = max(prefix.rfind("。"), prefix.rfind(";"), prefix.rfind("?")) + 1
        end = re.search("[。;]", body[token.end() :])
        if end is None:
            return None
        cut = token.end() + end.start()
        clause = body[start : token.start()] + body[token.end() : cut]
        if i and "?" in clause and _FIELD.search(clause):
            clause = clause.split("?", 1)[0]
        if i:
            clause = re.sub(rf"(?:得到|确定|找到|选出|拿到){aliases[i - 1]}(?:年)?后", "", clause)
        if i == 0:
            span = _years(clause)
            if span is None or _YEAR.findall(clause) != _YEAR.findall(body):
                return None
        elif not _window(clause, aliases[i - 1]):
            return None
        if i == len(aliases):
            # 同时写出窗口和各列的年份时，两个显式映射要逐项相符。
            yr = aliases[-1]
            if re.search(rf"(?:{left}|{right})对应{yr}", clause):
                mapping = rf"{left}对应{yr}年?[,、和及]{right}对应{yr}\+1年?"
                clause, n = re.subn(mapping, f"{left}和{right}", clause)
                if n != 1:
                    return None
        variables = re.findall(r"(?<![a-zA-Z])([A-Z])(?![a-zA-Z])", clause)
        if i:
            if variables.count(aliases[i - 1]) > 2:
                return None
            while variables and variables[0] == aliases[i - 1]:
                variables.pop(0)
        if i < len(aliases):
            directions = _DIRECTION.findall(clause)
            if (
                variables != [aliases[i]]
                or len(directions) != 1
                or re.search("不|除外|而非|或者|排除|任意|第二高|次高|次低|猜", clause)
            ):
                return None
            steps.append(Choice(metric, aliases[i], directions[0] in "高多大"))
        else:
            if repeated_assignment(body[:start] + "。" + body[cut:], left, right):
                return None
            first, second = _column(clause, left), _column(clause, right)
            if (
                variables
                or len(first) != 1
                or len(second) != 1
                or first[0].start() >= second[0].start()
                or _DIRECTION.search(clause)
                or re.search(
                    r"后者.{0,6}" + re.escape(left) + r"|前者.{0,6}" + re.escape(right), clause
                )
                or re.search("反|调换|先后互换|相减", clause)
            ):
                return None
            places = _outputs(body[token.end() :], left, right, winner)
            if places is None or places != declared_places(body):
                return None
            return Selection(codes, *span, tuple(steps), metric, (left, right), places, winner)
    return None
