"""E3 匿名复读。对外只交付乱序材料，任务映射和评分单独保管。"""

from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

from eval.e3_meter import digest, require

FIELDS = {"id", "status", "unsupported", "fabrication", "note"}
LABELS = {"supported", "incorrect", "ambiguous", "no_output"}


def write_new(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(file):
    return json.loads(file.read_text("utf-8"))


def redact(value):
    text = re.sub(r"\b(?:a_[0-9a-f]{8,}|call_[\w-]+|\d{8}-\d{6}-[\w-]+)\b", "[引用]", value)
    return re.sub(r"<budget>.*?</budget>", "", text, flags=re.DOTALL)


def evidence(trace):
    # 只取业务层记录。不复制推理、系统消息、执行指令、本机目录与策略事件。
    result = []
    for event in trace:
        item = event["payload"]
        if event["type"] == "sql_executed":
            sql = item["sql"]
            table = re.search(r"\bFROM\s+([a-z_]+)", sql, flags=re.I)
            if table and table[1] in ("daily_prices", "valuations", "financials"):
                result.append(dict(table=table[1], params=item["params"], rows=item["rows"]))
        if event["type"] == "tool_finished" and item["ok"]:
            if item["tool"] not in ("query_financials", "run_python", "spawn_subagent"):
                continue
            content = json.loads(item["content"])
            data = content.get("data") or {}
            text = data.get("stdout") or data.get("summary")
            if item["tool"] == "query_financials":
                text = json.dumps(
                    data.get("rows") or content.get("summary", {}).get("preview"),
                    ensure_ascii=False,
                )
            if isinstance(text, str) and text.strip() and text != "null":
                cleaned = redact(text)
                if re.search(
                    r"(?i)([A-Z]:[\\/]|<budget>|api[_-]?key|bearer |/Users/|/home/)", cleaned
                ):
                    cleaned = "[原始记录仅供保管人核对]"
                result.append(dict(tool=item["tool"], excerpt=cleaned[:2200]))
    return result


def create_pack(folder: Path, cases):
    # cases 由运行器在一组任务全部结束后创建。预先校验任务与轮次的完整性。
    require(not folder.exists(), "pack already exists")
    packets, index = [], {}
    for key, question, final, reference, facts, binding in cases:
        require(key not in index and bool(question) and isinstance(final, str), "duplicate case")
        code = secrets.token_hex(16)
        packet = dict(
            code=code,
            question=question,
            answer=redact(final),
            verification=reference,
            evidence=facts,
        )
        ident = digest(packet)
        index[key] = dict(id=ident, binding=binding)
        packets.append(dict(id=ident, **packet))
    require(bool(packets), "empty pack")
    secrets.SystemRandom().shuffle(packets)
    write_new(folder / "private" / "mapping.json", index)
    write_new(folder / "review" / "packets.json", packets)
    write_new(
        folder / "review" / "blank.json",
        [
            dict(id=p["id"], status=None, unsupported=None, fabrication=None, note="")
            for p in packets
        ],
    )
    return index


def align(folder, bindings, ratings):
    packets = read(folder / "review" / "packets.json")
    index = read(folder / "private" / "mapping.json")
    require(
        index.keys() == bindings.keys() and len(packets) == len(bindings) == len(ratings),
        "incomplete review",
    )
    keyed = {}
    for item in packets:
        ident = item["id"]
        require(
            ident not in keyed and digest({k: v for k, v in item.items() if k != "id"}) == ident,
            "packet drift",
        )
        keyed[ident] = item
    grades = {}
    for row in ratings:
        require(
            row.keys() == FIELDS
            and row["status"] in LABELS
            and type(row["unsupported"]) is bool
            and type(row["fabrication"]) is bool
            and isinstance(row["note"], str)
            and row["note"].strip(),
            "unscored",
        )
        ident = row["id"]
        require(ident in keyed and ident not in grades, "unknown or duplicate")
        require(
            (row["status"] == "no_output") == (not keyed[ident]["answer"].strip()), "answer status"
        )
        require(
            row["status"] != "supported" or not (row["unsupported"] or row["fabrication"]),
            "conflicting assessment",
        )
        grades[ident] = row
    require({v["id"] for v in index.values()} == set(grades), "unaligned")
    result = {}
    for key, row in index.items():
        require(row["binding"] == bindings[key], "source changed")
        result[key] = grades[row["id"]]
    return result
