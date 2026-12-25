"""实验运行产物与可分发报告分开存放。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def private_output(path: Path) -> Path:
    """显式输出可以在仓库外，仓库内只允许使用忽略的 runtime。"""
    path = path.resolve()
    if path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / "runtime"):
        raise ValueError("请将实验原始记录写入 runtime/ 或仓库外的目录")
    return path


def runs_root(experiment: str = "e3") -> Path:
    if experiment not in ("e1", "e2", "e3"):
        raise ValueError("unknown experiment")
    location = os.environ.get("FIN_EVAL_RUNS_DIR")
    if location:
        return private_output(Path(location).expanduser() / experiment.upper())
    return private_output(ROOT / "runtime" / experiment)
