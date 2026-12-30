"""在最终输出边界识别未执行的调用。此处永远不从文本中派发工具。"""

from __future__ import annotations

import json
import re
import unicodedata

_MARKUP = re.compile(
    r"(?im)^\s*(?:\x60{3}(?:xml|json)?\s*)?<\s*/?\s*"
    r"(?:(?:\|\s*){1,2}DSML(?:\s*\|){1,2}\s*(?:calls?|invoke|parameter)"
    r"|(?:tool_calls?|function_calls?|invoke))(?=[\s>/]|$)"
)


def delivery_error(text: str | None) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return "empty"
    plain = unicodedata.normalize("NFKC", text).strip()
    # 只作为说明出现的引用或完整代码示例不属于调用。仅用围栏包住的指令仍拦截。
    visible = re.sub(r"(?ms)^`{3}[^\n]*\n.*?^`{3}[ \t]*$", "", plain)
    visible = re.sub(r"(?is)<blockquote\b[^>]*>.*?</blockquote>", "", visible)
    if _MARKUP.search(visible if visible.strip() else plain):
        return "unexecuted_call"
    if plain.startswith("{"):
        try:
            body = json.loads(plain)
        except (ValueError, RecursionError):
            return None
        if (
            isinstance(body, dict)
            and "rows" not in body
            and (
                isinstance(body.get("tool_calls"), list)
                and body["tool_calls"]
                or isinstance(body.get("function_call"), dict)
            )
        ):
            return "unexecuted_call"
    return None
