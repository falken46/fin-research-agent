"""项目配置加载。

把 .env（缺省值取自 .env.example）与 config/profiles/*.yaml 转换成运行参数。
配置层只提供参数，不参与 Agent 决策。

迁移状态：mini-claude-code 在导入时把 .env 载入进程环境并创建 Anthropic 客户端；
本模块只读取本项目用到的键，不改动进程环境。
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from harness.model import ModelSettings, Pricing

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = PROJECT_ROOT / "config" / "profiles"
ENV_KEYS = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "MODEL_NAME",
    "THINKING",
    "REASONING_EFFORT",
    "LLM_TIMEOUT",
    "LLM_MAX_RETRY",
    "MODEL_PRICING",
    "MODEL_PRICING_CURRENCY",
    "MODEL_PRICING_VERSION",
)


def env_values(root: Path = PROJECT_ROOT) -> dict[str, str]:
    """优先级：进程环境变量 > .env > .env.example。只读取本项目用到的键。"""
    values: dict[str, Any] = {
        **dotenv_values(root / ".env.example"),
        **dotenv_values(root / ".env"),
    }
    values.update({key: os.environ[key] for key in ENV_KEYS if key in os.environ})
    return {key: str(value) for key, value in values.items() if value not in (None, "")}


def load_model_settings(values: dict[str, str] | None = None) -> ModelSettings:
    values = env_values() if values is None else values
    api_key = values.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置。")
    return ModelSettings(
        api_key=api_key,
        base_url=values.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=values.get("MODEL_NAME", "deepseek-flash"),
        thinking=values.get("THINKING", "enabled"),  # type: ignore[arg-type]
        reasoning_effort=values.get("REASONING_EFFORT", "high"),  # type: ignore[arg-type]
        timeout_s=float(values.get("LLM_TIMEOUT", "60")),
        max_transport_retries=int(values.get("LLM_MAX_RETRY", "3")),
    )


def load_pricing(model: str, values: dict[str, str] | None = None) -> Pricing | None:
    """按模型名取价格表；用响应里的实际模型名查（旧名会被服务方转到新模型）。"""
    values = env_values() if values is None else values
    table = json.loads(values.get("MODEL_PRICING", "{}")).get(model)
    if not table:
        return None
    return Pricing.from_table(
        table, values.get("MODEL_PRICING_VERSION", ""), values.get("MODEL_PRICING_CURRENCY", "")
    )


@dataclass(frozen=True)
class Profile:
    """一组运行配置：工具集、权限文件、数据库、外置开关与预算（docs/architecture.md §7）。"""

    name: str
    policy: Path
    database: Path
    offload: bool
    tools: tuple[str, ...]
    budget: dict[str, int]


def load_profile(name: str, root: Path = PROJECT_ROOT) -> Profile:
    raw = yaml.safe_load((root / "config" / "profiles" / f"{name}.yaml").read_text("utf-8"))
    return Profile(
        name=raw["name"],
        policy=root / raw["policy"],
        database=root / raw["database"],
        offload=bool(raw["offload"]),
        tools=tuple(raw["tools"]["data"]) + tuple(raw["tools"]["common"]),
        budget=dict(raw["budget"]),
    )

