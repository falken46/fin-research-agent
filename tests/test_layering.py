"""分层铁律：harness/ 不得 import domain/、eval/（docs/architecture.md §1）。

静态解析 import 语句，不靠约定。
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_FOR_HARNESS = {"domain", "eval"}


def imported_top_level_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_harness_does_not_import_domain_or_eval():
    violations = {}
    for path in sorted((ROOT / "harness").rglob("*.py")):
        bad = imported_top_level_modules(path) & FORBIDDEN_FOR_HARNESS
        if bad:
            violations[path.relative_to(ROOT).as_posix()] = sorted(bad)

    assert violations == {}
