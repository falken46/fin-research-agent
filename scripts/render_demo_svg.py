"""将本地轨迹渲染成逐行出现的 SVG。

先运行 python -m scripts.synthetic_demo，再运行
python -m scripts.render_demo_svg runtime/demo/synthetic.trace.jsonl。
分享前请自行检查问题、参数、工具结果和回答中的敏感信息。
"""

from __future__ import annotations

import argparse
import unicodedata
from html import escape
from pathlib import Path

from harness.trace_view import load_events, render

MAX_COLUMNS = 84  # 按显示宽度截断，中文算 2 列
MAX_CODE_LINES = 6
MAX_ANSWER_LINES = 8
LINE_HEIGHT = 20
STEP_SECONDS = 0.28
COLORS = {
    "══": "#58a6ff", "[第": "#58a6ff", "问题": "#f0f6fc", "  ▶": "#d2a8ff",
    "    SQL": "#7ee787", "    参数": "#7ee787", "    外置": "#ffa657", "    沙箱": "#ffa657",
    "回答": "#f0f6fc",
}  # fmt: skip
FONTS = '"Cascadia Mono", Consolas, "Microsoft YaHei Mono", "Noto Sans Mono CJK SC", monospace'


def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def clip(text: str) -> str:
    out, used = "", 0
    for char in text:
        used += width(char)
        if used > MAX_COLUMNS - 1:
            return out + "…"
        out += char
    return out


def select(lines: list[str]) -> list[str]:
    """挑出讲清一次运行所需的行。"""
    kept: list[str] = []
    code_left = answer_left = 0
    skip_block = False
    for line in lines:
        if line.startswith("  ▶ "):
            skip_block = line.startswith("  ▶ todo_update")
            code_left = MAX_CODE_LINES if "run_python" in line else 0
            if not skip_block:
                kept.append(line)
            continue
        if line.startswith("[第") or line.startswith("══") or line.startswith("问题"):
            skip_block = False
            kept.append(line)
            continue
        if line.startswith("回答"):
            answer_left = MAX_ANSWER_LINES
            kept.append(line)
            continue
        if answer_left:
            if line.strip():
                kept.append(line)
                answer_left -= 1
            continue
        if skip_block:
            continue
        if code_left and line.startswith("      ") and line.strip():
            kept.append(line)
            code_left -= 1
        elif line.lstrip().startswith(("SQL", "参数", "外置", "沙箱")):
            kept.append(line)
    return kept


def color_of(line: str) -> str:
    return next((c for prefix, c in COLORS.items() if line.startswith(prefix)), "#c9d1d9")


def to_svg(lines: list[str], source: str) -> str:
    height = (len(lines) + 3) * LINE_HEIGHT
    rows = []
    for i, line in enumerate(lines):
        delay = i * STEP_SECONDS
        rows.append(
            f'<text x="16" y="{(i + 2) * LINE_HEIGHT}" fill="{color_of(line)}" '
            f'style="animation-delay:{delay:.2f}s" xml:space="preserve">'
            f"{escape(clip(line))}</text>"
        )
    footer = f"轨迹回放节选 · {Path(source).name}"
    size = f'width="740" height="{height}" viewBox="0 0 740 {height}"'
    footer_y = height - LINE_HEIGHT // 2
    last = f'<text x="16" y="{footer_y}" fill="#8b949e" style="animation-delay:0s">'
    return f"""<svg xmlns="http://www.w3.org/2000/svg" {size}>
<style>
text {{ font-family: {FONTS};
       font-size: 13px; opacity: 0; animation: show 0.2s ease-out forwards; }}
@keyframes show {{ to {{ opacity: 1; }} }}
</style>
<rect width="100%" height="100%" rx="8" fill="#0d1117"/>
{chr(10).join(rows)}
{last}{escape(footer)}</text>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="把 trace 回放渲染成动画 SVG")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lines = select(render(load_events(args.trace)).splitlines())
    default = args.trace.with_name(args.trace.name.removesuffix(".trace.jsonl") + ".replay.svg")
    output = args.output or default
    if output.resolve() == args.trace.resolve():
        parser.error("输出文件不能覆盖输入轨迹")
    output.write_text(to_svg(lines, args.trace.name), encoding="utf-8", newline="\n")
    print(f"{output}：{len(lines)} 行")


if __name__ == "__main__":
    main()
