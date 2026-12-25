"""冻结 prompt 版本。test 集只能在冻结的版本上运行。

指纹覆盖模型实际看到的全部固定内容：
- prompt 源文件：主 Agent 与子 Agent 的系统提示、口径手册、评测指令
- 工具定义：三个 profile 各自发给模型的工具 schema（含 submit_answer），工具说明改一个字也会变
- 模型名与思考配置
代码里其他与模型无关的改动（如报告格式）不影响指纹，冻结后仍可修。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from domain.assembly import PROMPT_PATH, SKILLS_DIR, SUBAGENT_PROMPT_PATH, build
from eval.runner_case import EVAL_INSTRUCTION
from eval.tools_eval import register_eval_tools

ROOT = Path(__file__).resolve().parent.parent
# dev 调优与全部正式实验固定使用思考模式 high
FROZEN_THINKING = {"thinking": "enabled", "reasoning_effort": "high"}
FROZEN_PATH = ROOT / "eval" / "frozen.json"
PROFILES = ("constrained", "free_sql", "no_offload")


class _NoModel:
    """计算指纹只需要组装出工具定义，不调用模型。"""

    def complete(self, **_: Any) -> Any:
        raise RuntimeError("计算指纹时不应调用模型")


def prompt_source_sha() -> str:
    digest = hashlib.sha256()
    for path in [PROMPT_PATH, SUBAGENT_PROMPT_PATH, *sorted(SKILLS_DIR.glob("*.md"))]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(EVAL_INSTRUCTION.encode("utf-8"))
    return digest.hexdigest()


def tool_schema_sha() -> str:
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        for profile in PROFILES:
            bundle = build(profile, model=_NoModel(), runtime_dir=Path(tmp) / profile)
            register_eval_tools(bundle.agent.registry)
            enabled = frozenset((*bundle.profile.tools, "submit_answer"))
            schemas = bundle.agent.registry.schemas(enabled)
            digest.update(profile.encode())
            digest.update(json.dumps(schemas, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def fingerprint(model: dict[str, str]) -> dict[str, Any]:
    return {
        "prompt_source_sha": prompt_source_sha(),
        "tool_schema_sha": tool_schema_sha(),
        "model": model["requested"],
        "thinking": model["thinking"],
        "reasoning_effort": model["reasoning_effort"],
    }


def freeze(dev_reports: list[Path], path: Path = FROZEN_PATH) -> dict[str, Any]:
    """写冻结记录。依据的 dev 报告必须由当前 prompt 与工具定义生成。"""
    if path.exists():
        raise ValueError(f"已经冻结过（{path}）；如需重新冻结，先删除该文件并在报告中说明原因")
    contents = [(r / "config.json").read_bytes() for r in dev_reports]
    configs = [json.loads(data) for data in contents]
    models = {json.dumps(config["model"], sort_keys=True) for config in configs}
    if len(models) != 1:
        raise ValueError("依据的 dev 报告用的模型或思考配置不一致")
    model = configs[0]["model"]
    if {key: model[key] for key in FROZEN_THINKING} != FROZEN_THINKING:
        raise ValueError("依据的 dev 报告不是用固定的思考配置跑的")
    current = fingerprint(model)
    for report, config in zip(dev_reports, configs, strict=True):
        if config["dataset"] != "dev":
            raise ValueError(f"{report} 不是 dev 报告，冻结只能依据 dev 结果")
        if config.get("prompt_source_sha") != current["prompt_source_sha"]:
            raise ValueError(f"{report} 不是用当前 prompt 跑的")
        if config.get("tool_schema_sha") != current["tool_schema_sha"]:
            raise ValueError(f"{report} 不是用当前工具定义跑的")
    record = {
        **current,
        "frozen_at": datetime.now().astimezone().isoformat(),
        # 公开报告保留相对链接。私有运行目录只记录配置摘要，避免暴露本机路径。
        "dev_reports": [
            report.resolve().relative_to(ROOT).as_posix()
            if report.resolve().is_relative_to(ROOT / "eval" / "reports")
            else "sha256:" + hashlib.sha256(data).hexdigest()
            for report, data in zip(dev_reports, contents, strict=True)
        ],
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")  # fmt: skip
    return record


def check_frozen(current: dict[str, Any], path: Path = FROZEN_PATH) -> dict[str, Any]:
    """test 集运行前调用：没有冻结记录或任何一项不一致都拒绝运行。"""
    if not path.exists():
        raise ValueError("prompt 尚未冻结（缺少 eval/frozen.json），不能运行 test 集")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    changed = [key for key in current if frozen.get(key) != current[key]]
    if changed:
        raise ValueError(f"与冻结版本不一致：{changed}；冻结后不得修改 prompt 再跑 test")
    return frozen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="依据 dev 报告冻结 prompt 版本")
    parser.add_argument("dev_reports", nargs="+", type=Path)
    record = freeze(parser.parse_args(argv).dev_reports)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
