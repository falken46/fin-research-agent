"""用合成财报事件演示白名单导出。无需模型、数据库或历史轨迹。"""

import argparse
import json
from pathlib import Path

from eval.fin_bundle import export_fin_bundle

DEFAULT_OUTPUT = Path("runtime/demo/fin-bundle")


def synthetic_events():
    # 这两个年份在正式查询工具的范围之外。只模拟输入，不改动生产校验。
    code = "990099"
    rows = [
        {"code": code, "report_date": "2017-12-31", "revenue": 800000},
        {"code": code, "report_date": "2018-12-31", "revenue": 1000000},
    ]
    data = {"rows": rows, "names": {code: "样本甲"}, "fields": {"revenue": {"unit": "yuan"}}}
    call = {"tool": "query_financials", "tool_call_id": "demo-query"}
    args = dict(codes=[code], start_year=2017, end_year=2018, metrics=["revenue"])
    events = [
        ("session_start", {"question": "合成样本甲的两年营收是多少？"}),
        ("tool_call_proposed", dict(call, arguments=json.dumps(args))),
        ("policy_decision", dict(call, decision="allow")),
        ("tool_started", call),
        ("tool_finished", dict(call, ok=True, content=json.dumps({"ok": True, "data": data}))),
        ("final_answer", {"text": "样本甲的合成营收从 80 万元升至 100 万元。"}),
        ("session_end", {"stop_reason": "completed"}),
    ]
    for seq, (kind, payload) in enumerate(events, 1):
        yield dict(
            session_id="demo-session",
            parent_session_id=None,
            seq=seq,
            turn=0 if seq == 1 else 1,
            type=kind,
            payload=payload,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="新目录，不能已存在")
    args = parser.parse_args()
    try:
        manifest = export_fin_bundle(synthetic_events(), args.output)
    except FileExistsError:
        parser.error("目标已存在，请用 --output 指定新目录。")
    print("合成财报示例", args.output)
    print(json.dumps({"counts": manifest["counts"], "missing": manifest["missing"]}))


if __name__ == "__main__":
    main()
