"""按明确的年报逐步筛选规则收尾。只读同一父任务的原始回执，不从摘要猜数。"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import TYPE_CHECKING

from domain.annual_language import (
    Choice,
    Selection,
    declared_places,
    numbered_field,
    query_count_matches,
    repeated_assignment,
    spoken_selection,
    unsupported_rules,
)
from harness.contracts import ToolCall
from harness.request_view import InvalidStep, StepRequest

if TYPE_CHECKING:
    from harness.session import Session, SessionStore


def parse_selection(question: str) -> Selection | None:
    """仅识别明示年报、时间区间、逐步极值、并列策略和 JSON 键名的子集。"""
    if not isinstance(question, str) or len(question) > 12000:
        return None
    q = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    indexes = re.findall(r"(?<=。)(\d+)\.", q)
    if not indexes:
        return spoken_selection(q)
    if indexes != [str(k + 1) for k in range(len(indexes))] or unsupported_rules(q):
        return None
    return _numbered(q) or spoken_selection(re.sub(r"(?<=。)\d+\.", "", q))


def _numbered(q: str) -> Selection | None:
    if "query_financials" not in q or "spawn_subagent" not in q:
        return None
    head, *steps = re.split(r"(?<=。)\d+\.", q)
    codes = tuple(re.findall(r"\((\d{6})\)", head))
    if (
        not 2 <= len(codes) <= 4
        or tuple(re.findall(r"\d{6,}", q)) != codes
        or len(set(codes)) != len(codes)
        or not 2 <= len(steps) <= 10
        or not query_count_matches(head, len(steps))
        or "年报" not in head
        or "并列取较早" not in q
        or "JSON" not in q
        or re.search(
            "取较晚|并列取晚|同比|环比|截断|不四舍五入|改为|改用|分别计算|倒序|降序|升序", q
        )
    ):
        return None
    first = re.match(r"查(?:询)?(20\d\d)[—–~-](20\d\d)年", steps[0])
    if not first or int(first[1]) >= int(first[2]):
        return None
    choices = []
    period = first[0]
    for line in steps[:-1]:
        choice = re.fullmatch(
            re.escape(period)
            + r"([^()。]+?)\(([a-z][a-z_0-9]*)\),取?([最较][高低])的?年份(?:记为)?([A-Z])。",
            line,
        )
        if not choice:
            return None
        label, metric, direction, alias = choice.groups()
        if not numbered_field(label, metric):
            return None
        choices.append(Choice(metric, alias, direction.endswith("高")))
        period = f"查{alias}和{alias}+1年"
    last = re.fullmatch(
        re.escape(period) + r"([^()。]+?)\(([a-z][a-z_0-9]*)\),分别为([a-z]\w*?)、([a-z]\w*?),"
        r"原单位%,保留[0-4一二两三四零]位小数。(.*)",
        steps[-1],
        flags=re.ASCII,
    )
    if not last:
        return None
    label, metric, left, right, tail = last.groups()
    if not numbered_field(label, metric, percent=True) or repeated_assignment(
        head + "。" + tail, left, right
    ):
        return None
    keys = ["code", *(step.alias for step in choices), left, right]
    choose = re.search(
        r"(lower|higher)为[^,。]*?各自" + re.escape(right) + r"中较([低高])者的六位代码", tail
    )
    if not choose or (choose[1] == "higher") != (choose[2] == "高") or len(set(keys)) != len(keys):
        return None
    schema = re.search(r"\{.*\}", tail)
    if not schema or re.findall(r'"([^"]+)":', schema[0]) != ["rows", *keys, "unit", choose[1]]:
        return None
    if '"unit":"%"' not in schema[0] or not schema[0].startswith('{"rows":[{'):
        return None
    places = declared_places(q)
    if places is None:
        return None
    return Selection(
        codes,
        int(first[1]),
        int(first[2]),
        tuple(choices),
        metric,
        (left, right),
        places,
        choose[1],
    )


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("重复键")
    return dict(items)


def _read(value):
    return json.loads(value, parse_float=Decimal, object_pairs_hook=_unique)


def _receipt(call, reply, name):
    if (
        reply["role"] != "tool"
        or call["id"] != reply["tool_call_id"]
        or call["function"]["name"] != name
    ):
        raise ValueError("工具回执不匹配")
    payload = _read(reply["content"])
    if payload["ok"] is not True:
        raise ValueError("工具未成功")
    return _read(call["function"]["arguments"]), payload["data"]


def _values(args, data, code, metric, start, end):
    if args != {"codes": [code], "metrics": [metric], "start_year": start, "end_year": end}:
        raise ValueError("请求、字段或年份依赖不一致")
    if data.get("not_applicable") or data.get("truncated"):
        raise ValueError("缺少可比数据")
    values = {}
    for row in data["rows"]:
        date = row["report_date"]
        value = row[metric]
        if (
            not re.fullmatch(r"20\d\d-12-31", date)
            or row["code"] != code
            or type(value) not in (int, Decimal)
            or not Decimal(value).is_finite()
        ):
            raise ValueError("不是确定的年报数值")
        year = int(date[:4])
        if year in values:
            raise ValueError("同年有多条记录")
        values[year] = Decimal(value)
    if values.keys() != set(range(start, end + 1)):
        raise ValueError("年份不齐")
    return values


def _prefix(spec: Selection, messages: list[dict]) -> tuple[dict, int, int]:
    """只从已经落库的完整请求对计算后续区间。"""
    if not messages or messages[0]["role"] != "user" or len(messages) % 2 != 1:
        raise ValueError("查询历史不完整")
    codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", messages[0]["content"]))
    if len(codes) != 1 or not codes.issubset(spec.codes):
        raise ValueError("子任务公司不唯一")
    code = codes.pop()
    start, end = spec.start, spec.end
    out = {"code": code}
    count = len(messages) // 2
    if count > len(spec.steps):
        raise ValueError("步骤超过约定数量")
    for i, step in enumerate(spec.steps[:count]):
        request, reply = messages[1 + 2 * i : 3 + 2 * i]
        args, data = _query_result(request, reply)
        vals = _values(args, data, code, step.metric, start, end)
        best = (max if step.higher else min)(vals.values())
        start = min(year for year, v in vals.items() if v == best)
        out[step.alias] = start
        end = start + 1
    return out, start, end


def _query_result(request, reply):
    if request["role"] != "assistant" or len(request["tool_calls"]) != 1:
        raise ValueError("需要逐步取数")
    return _receipt(request["tool_calls"][0], reply, "query_financials")


def _bindings(root: Session, spec: Selection) -> tuple[str, ...]:
    calls = root.messages[1]["tool_calls"]
    if root.messages[1]["role"] != "assistant" or len(calls) != len(spec.codes):
        raise InvalidStep("派生数量不符")
    tasks = []
    codes = set()
    for call in calls:
        if call["function"]["name"] != "spawn_subagent":
            raise InvalidStep("未按请求派生")
        args = _read(call["function"]["arguments"])
        if not isinstance(args, dict):
            raise InvalidStep("派生参数格式错误")
        tools = args.get("tools")
        if tools is not None and (not isinstance(tools, list) or "query_financials" not in tools):
            raise InvalidStep("缺少年报查询权限")
        task = args["task"]
        found = set(re.findall(r"(?<!\d)\d{6}(?!\d)", task))
        if len(found) != 1:
            raise InvalidStep("子任务绑定不唯一")
        codes.update(found)
        tasks.append(task)
    if codes != set(spec.codes):
        raise InvalidStep("派生公司不匹配")
    return tuple(tasks)


def planned_dispatch(root: Session) -> tuple[ToolCall, ...]:
    """仅编排显式要求首轮按公司同时派发、逐次查询的编号年报任务。"""
    if (
        root.parent_id
        or len(root.messages) != 1
        or root.messages[0].get("role") != "user"
        or not {"spawn_subagent", "query_financials"}.issubset(root.enabled_tools)
    ):
        return ()
    question = root.messages[0].get("content")
    spec = parse_selection(question)
    if spec is None or len(spec.codes) != 2:
        return ()
    q = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    head = q.partition("。1.")[0]
    if (
        head == q
        or _numbered(q) != spec
        or not re.search(
            r"(?:首轮|第一轮|第一条回复).{0,14}同时.{0,16}两个.{0,8}spawn_subagent", head
        )
        or not re.search(r"每家(?:公司)?一个", head)
        or not re.search(r"每次只查(?:当步的?)?一个(?:字段|指标)", head)
        or re.search(
            r"不同时|不要同时|禁止|不得同时|串行|轮流|不要派|先后派|无需派|不允许|不可同时|不能同时",
            head,
        )
    ):
        return ()
    n = len(spec.steps) + 1
    counts = re.findall(r"(?:查询|取数)(10|[一二两三四五六七八九十1-9])次", head)
    if not counts or any(
        c not in [str(n), "零一二三四五六七八九十"[n], "两" if n == 2 else ""] for c in counts
    ):
        return ()
    # 用同一个计划描述两个独立工作单。每个助手仍需生成真实查询并逐步核验。
    steps = []
    period = f"{spec.start}—{spec.end}"
    for choice in spec.steps:
        rule = "最高" if choice.higher else "最低"
        steps.append(f"{period}年{choice.metric}取{rule}年份{choice.alias}")
        period = f"{choice.alias}和{choice.alias}+1"
    steps.append(
        f"{period}年{spec.metric}按原百分数依次写入{'、'.join(spec.pair)}，保留{spec.places}位小数"
    )
    columns = "、".join(["code", *(x.alias for x in spec.steps), *spec.pair])
    calls = []
    for index, code in enumerate(spec.codes, 1):
        task = (
            f"仅查公司{code}的年报，按顺序查询{n}次，每次只查本步指标与区间，并列取早。"
            + "。".join(steps)
            + f"。只按{columns}交付一行 JSON，缺数不猜。"
        )
        args = json.dumps(dict(task=task, tools=["query_financials"]), ensure_ascii=False)
        calls.append(ToolCall(f"plan_{index}", "spawn_subagent", args))
    candidate = replace(
        root,
        messages=[
            *root.messages,
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in calls
                ],
            },
        ],
    )
    return tuple(calls) if local_close_plan(candidate) else ()


def local_close_plan(root: Session) -> bool:
    """父任务必须能由一次分派的独立年报回执直接归约。"""
    if (
        root.parent_id
        or len(root.messages) < 2
        or root.messages[0]["role"] != "user"
        or not {"query_financials", "spawn_subagent"}.issubset(root.enabled_tools)
    ):
        return False
    try:
        spec = parse_selection(root.messages[0]["content"])
        if spec is None:
            return False
        _bindings(root, spec)
        return True
    except (InvalidStep, KeyError, TypeError, IndexError, ValueError, RecursionError):
        return False


def selection_step(s: Session, parent: Session) -> StepRequest | None:
    """明确开启后只切片年报子任务。父任务提供规则，不得使用同批其他公司的结果。"""
    if not parent.messages or parent.messages[0]["role"] != "user":
        return None
    spec = parse_selection(parent.messages[0]["content"])
    if not spec:
        return None
    try:
        if (
            s.parent_id != parent.id
            or s.snapshot_sha != parent.snapshot_sha
            or s.profile != parent.profile
            or "query_financials" not in s.enabled_tools
            or "query_financials" not in parent.enabled_tools
        ):
            raise InvalidStep("权限或归属不符")
        if s.messages[0]["content"] not in _bindings(parent, spec):
            raise InvalidStep("派生任务与子会话不一致")
        row, start, end = _prefix(spec, s.messages)
        n = len(s.messages) // 2
        metric = spec.steps[n].metric if n < len(spec.steps) else spec.metric
        code = row["code"]
        args = {"codes": [code], "start_year": start, "end_year": end, "metrics": [metric]}
        instruction = (
            f"按已授权的逐步年报计划，当前第{n + 1}步，共{len(spec.steps) + 1}步。"
            f"本轮只调用一次 query_financials，查询公司 {code} 的 {start} 至 {end} 年"
            f"（含两端）的唯一字段 {metric}。即使起止相同也要给出两个年份参数。"
            "前序区间已经过工具回执核对。请直接发起调用，不补查其他年份，不作总结。"
        )
        return StepRequest(instruction, "query_financials", args)
    except (KeyError, IndexError, TypeError, ValueError, InvalidOperation, RecursionError) as exc:
        raise InvalidStep("不能验证年度步骤") from exc


def _row(spec: Selection, messages: list[dict]) -> tuple[str, str, Decimal]:
    """每一步仅接纳一次成功查询。按原值比较，最终显示才用十进制四舍五入。"""
    if len(messages) != 1 + 2 * (len(spec.steps) + 1):
        raise ValueError("步骤不齐")
    out, start, end = _prefix(spec, messages[:-2])
    code = out["code"]
    args, data = _query_result(*messages[-2:])
    if data["fields"][spec.metric]["unit"] != "percent":
        raise ValueError("单位不符")
    raw = _values(args, data, code, spec.metric, start, end)
    quantum = Decimal(1).scaleb(-spec.places)
    row = json.dumps(out, separators=(",", ":"))[:-1]
    # 回执的物理行顺序不确定，按依赖步骤求出的年份绑定每一个展示键。
    for k, y in zip(spec.pair, (start, end), strict=True):
        value = raw[y].quantize(quantum, rounding=ROUND_HALF_UP)
        row += f',"{k}":{value:f}'
    return code, row + "}", raw[end]


def _same_child_row(text: str, canonical: str, spec: Selection) -> bool:
    """只比较子答的值。原始消息、检查点和交接摘要之间仍需完全一致。"""
    if not isinstance(text, str) or len(text) > 4096:
        return False
    try:
        row = _read(text)
        expected = _read(canonical)
        if type(row) is not dict or row.keys() != expected.keys():
            return False
        code = row["code"]
        # 只有本身是六位的 JSON 整数可以无损转为股票代码，不能推测前导零。
        if type(code) is int and 100000 <= code <= 999999:
            code = str(code)
        if type(code) is not str or code != expected["code"]:
            return False
        for step in spec.steps:
            year = row[step.alias]
            if type(year) is not int or year != expected[step.alias]:
                return False
        for key in spec.pair:
            value = row[key]
            if type(value) not in (int, Decimal) or value != expected[key]:
                return False
        return True
    except (ValueError, TypeError, KeyError, InvalidOperation, RecursionError):
        return False


def _merge(spec: Selection, s: Session, store: SessionStore) -> str | None:
    if len(s.messages) != 2 + len(spec.codes) or s.subagents_spawned != len(spec.codes):
        return None
    calls = s.messages[1]["tool_calls"]
    rows = {}
    for i, (call, reply) in enumerate(zip(calls, s.messages[2:], strict=True), 1):
        args, data = _receipt(call, reply, "spawn_subagent")
        if data["session_id"] != f"{s.id}-sub{i}":
            return None
        child = store.load(data["session_id"])
        if (
            child.parent_id != s.id
            or child.snapshot_sha != s.snapshot_sha
            or child.profile != s.profile
            or child.stop_reason != "completed"
            or child.execution.unresolved
            or child.messages[0]["content"] != args["task"]
        ):
            return None
        code, row, raw = _row(spec, child.messages[:-1])
        original = child.execution.final_answer
        if (
            code in rows
            or not _same_child_row(original, row, spec)
            or data["summary"] != original
            or child.messages[-1].get("role") != "assistant"
            or child.messages[-1].get("content") != original
            or child.messages[-1].get("tool_calls")
        ):
            return None
        rows[code] = (row, raw)
    best = (min if spec.winner == "lower" else max)(v[1] for v in rows.values())
    winners = [c for c in rows if rows[c][1] == best]
    if len(winners) != 1 or rows.keys() != set(spec.codes):
        return None
    body = ",".join(rows[c][0] for c in spec.codes)
    return '{"rows":[' + body + '],"unit":"%","' + spec.winner + '":"' + winners[0] + '"}'


def close_selection(s: Session, parent: Session | None, store: SessionStore) -> str | None:
    """匹配失败时交回主循环。不得读题库、重查、补数据或绕过上层输出检查。"""
    root = parent if parent is not None else s
    if not root.subagents_spawned or not root.messages or root.messages[0]["role"] != "user":
        return None
    try:
        spec = parse_selection(root.messages[0]["content"])
        if not spec:
            return None
        if parent is not None and (
            s.parent_id != parent.id or s.snapshot_sha != parent.snapshot_sha
        ):
            return None
        if parent is not None:
            return _row(spec, s.messages)[1]
        return _merge(spec, s, store)
    except (TypeError, ValueError, IndexError, KeyError, InvalidOperation, RecursionError):
        return None


def verify_selection(answer: str, s: Session, store: SessionStore) -> bool:
    """结构化任务在模型补答、钩子替换后也要逐笔核对。缺失凭据不得宣称交付。"""
    if s.compactions:
        # 摘要不再包含可核对的完整工具链。旧检查点无法还原原题时也不能放行。
        return s.compacted_question is not None and parse_selection(s.compacted_question) is None
    if not s.messages or not parse_selection(s.messages[0].get("content") or ""):
        return True
    # 要求使用完整证据生成的规范输出，数值的小数位也属于交付契约。
    source = replace(s, messages=s.messages[:-1])
    expected = close_selection(source, None, store)
    return expected is not None and answer == expected
