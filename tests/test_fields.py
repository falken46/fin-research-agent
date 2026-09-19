"""字段字典（data/fields.yaml）的一致性：它是查询白名单的唯一来源，必须与快照表结构对得上。"""

import re
from pathlib import Path

import yaml

from scripts.snapshot_schema import DDL

ROOT = Path(__file__).resolve().parent.parent
FIELDS = yaml.safe_load((ROOT / "data" / "fields.yaml").read_text(encoding="utf-8"))
REQUIRED_METRIC_KEYS = {"label", "table", "column", "unit", "period", "source", "verification"}
VERIFICATION_VALUES = {"verified", "cross_checked", "unverified"}


def ddl_columns() -> dict[str, set[str]]:
    tables = {}
    for name, body in re.findall(r"CREATE TABLE (\w+) \((.*?)\n\);", DDL, flags=re.S):
        tables[name] = set(re.findall(r"(\w+) (?:VARCHAR|DATE|DOUBLE)", body))
    return tables


def test_every_whitelisted_column_exists_in_snapshot_schema():
    schema = ddl_columns()
    entries = {**FIELDS["dimensions"], **FIELDS["metrics"]}

    missing = {
        key: f"{spec['table']}.{spec['column']}"
        for key, spec in entries.items()
        if spec["column"] not in schema.get(spec["table"], set())
    }

    assert missing == {}


def test_metrics_declare_unit_source_and_verification():
    for key, spec in FIELDS["metrics"].items():
        assert REQUIRED_METRIC_KEYS <= spec.keys(), key
        assert spec["verification"] in VERIFICATION_VALUES, key


def test_bank_gross_margin_is_not_applicable():
    assert "银行" in FIELDS["metrics"]["gross_margin"]["not_applicable_industries"]


def test_only_verified_metrics_claim_weighted_caliber():
    # 「加权」是具体口径，只有对照年报核验过的指标才能这样称呼
    for key, spec in FIELDS["metrics"].items():
        if "加权" in spec["label"]:
            assert spec["verification"] == "verified", key
