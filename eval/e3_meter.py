"""E3 独立比较的逐请求限费与持久回执。账本各金额单位均为十亿分之一元。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from harness.model import OpenAICompatibleModel, is_peak, normalize

UNIT = 1_000_000_000
INPUT_BOUND = 1_100_000
OUTPUT_BOUND = 8192
# 对应 1M 上下文模型。价格、模型、允许的输出上限变化时必须建立新版本。
PEAK = dict(input_cache_hit=0.04, input_cache_miss=2.0, output=8.0)
OFF_PEAK = {k: v / 2 for k, v in PEAK.items()}
RESERVE = 2000 * INPUT_BOUND + 8000 * OUTPUT_BOUND
MODEL = "deepseek-flash"


class Suspended(RuntimeError):
    """暂停整批。禁止把未知扣费当作未发送。"""


def require(ok, reason):
    if not ok:
        raise Suspended(reason)


def digest(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(body).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


class Account:
    """每次仅允许一个未结算请求。执行前先提交占用，异常退出后保留占用。"""

    def __init__(self, path: Path, limit: int, campaign: str, *, create=False):
        self.path = path.resolve()
        require(type(limit) is int and limit > 0 and bool(campaign), "invalid campaign")
        if create:
            with path.open("xb"):
                pass
            with closing(self.connect()) as db, db:
                db.executescript("""
                  CREATE TABLE account(campaign TEXT PRIMARY KEY, cap INTEGER,
                                       fingerprint TEXT, halted TEXT);
                  CREATE TABLE calls(id INTEGER PRIMARY KEY, task TEXT, started TEXT,
                    request_sha TEXT, state TEXT, reserved INTEGER, ended TEXT, provider_id TEXT,
                    fingerprint TEXT, prompt INTEGER, completion INTEGER, cached INTEGER,
                    charged INTEGER, estimated INTEGER, finish TEXT);
                """)
                db.execute("INSERT INTO account VALUES(?,?,NULL,NULL)", (campaign, limit))
        with closing(self.connect()) as db:
            require(
                db.execute("SELECT campaign, cap FROM account").fetchall() == [(campaign, limit)],
                "campaign or limit changed",
            )
        self.limit = limit
        self.campaign = campaign

    def connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=10)

    @staticmethod
    def check_fingerprints(db):
        # Older ledgers could lose a halt when an in-flight response settled last.
        mismatch = db.execute(
            """SELECT 1 FROM calls AS c CROSS JOIN account AS a
               WHERE c.charged IS NOT NULL
                 AND (c.fingerprint IS NULL OR c.fingerprint IS NOT a.fingerprint)
               LIMIT 1"""
        ).fetchone()
        require(not mismatch, "fingerprint history drift")

    def reserve(self, task, request_sha):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cap, halted, campaign = db.execute("SELECT cap,halted,campaign FROM account").fetchone()
            require((cap, campaign) == (self.limit, self.campaign), "account drift")
            require(not halted, "settlement halted")
            self.check_fingerprints(db)
            uncertain, spent = db.execute(
                "SELECT count(*)-count(charged), coalesce(sum(charged),0) FROM calls"
            ).fetchone()
            require(not uncertain, "unsettled request")
            require(spent + RESERVE <= cap, "fee limit")
            return db.execute(
                "INSERT INTO calls(task,started,request_sha,state,reserved) VALUES(?,?,?,?,?)",
                (task, now(), request_sha, "pending", RESERVE),
            ).lastrowid

    def settle(self, num, data):
        usage = data.get("usage") or {}
        p, c, hit, total = (
            usage.get(k)
            for k in (
                "prompt_tokens",
                "completion_tokens",
                "prompt_cache_hit_tokens",
                "total_tokens",
            )
        )
        require(
            all(type(v) is int for v in (p, c, hit, total))
            and 0 < p <= INPUT_BOUND
            and 0 <= c <= OUTPUT_BOUND
            and 0 <= hit <= p
            and total == p + c,
            "invalid or missing usage",
        )
        require(usage.get("prompt_cache_miss_tokens", p - hit) == p - hit, "cache mismatch")
        fp, rid = data.get("system_fingerprint"), data.get("id")
        require(
            data.get("model") == MODEL
            and isinstance(fp, str)
            and fp
            and isinstance(rid, str)
            and rid,
            "unknown response",
        )
        fee = (p - hit) * 2000 + hit * 40 + c * 8000
        ts = datetime.now(UTC)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prev = db.execute("SELECT fingerprint FROM account").fetchone()[0]
            require(
                not db.execute("SELECT 1 FROM calls WHERE provider_id=?", (rid,)).fetchone(),
                "duplicate receipt",
            )
            drift = bool(prev and fp != prev)
            effect = db.execute(
                """UPDATE calls SET state='settled',ended=?,provider_id=?,fingerprint=?,
                   prompt=?,completion=?,cached=?,charged=?,estimated=?,finish=?
                   WHERE id=? AND state='pending'""",
                (
                    ts.isoformat(),
                    rid,
                    fp,
                    p,
                    c,
                    hit,
                    fee,
                    fee if is_peak(ts) else fee // 2,
                    data["choices"][0].get("finish_reason"),
                    num,
                ),
            )
            require(effect.rowcount == 1 and fee <= RESERVE, "reservation mismatch")
            db.execute(
                # Settle outstanding usage without lifting a previously recorded halt.
                "UPDATE account SET fingerprint=?, halted=COALESCE(halted, ?)",
                (prev or fp, "fingerprint" if drift else None),
            )
        require(not drift, "fingerprint drift")

    def rows(self, task=None):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            sql, args = (" WHERE task=?", (task,)) if task is not None else ("", ())
            return [dict(r) for r in db.execute("SELECT * FROM calls" + sql + " ORDER BY id", args)]

    def totals(self):
        with closing(self.connect()) as db:
            settled, charged, estimated, held = db.execute("""
               SELECT count(charged),coalesce(sum(charged),0),coalesce(sum(estimated),0),
                      coalesce(sum(CASE WHEN charged IS NULL THEN reserved END),0) FROM calls
            """).fetchone()
            fp, halted = db.execute("SELECT fingerprint,halted FROM account").fetchone()
        return dict(
            requests=settled,
            charged=charged,
            estimated=estimated,
            held=held,
            limit=self.limit,
            fingerprint=fp,
            halted=halted,
        )

    def ready(self):
        totals = self.totals()
        require(not totals["held"] and not totals["halted"], "unsettled or halted")
        with closing(self.connect()) as db:
            self.check_fingerprints(db)
        require(totals["charged"] + RESERVE <= self.limit, "fee limit")


class MeteredModel:
    """共享的 agent、摘要、子任务都走此接口。SDK 重试与重定向必须关闭。"""

    def __init__(self, inner: OpenAICompatibleModel, account: Account, task: str):
        require(
            inner.settings.model == MODEL and inner.settings.base_url == "https://api.deepseek.com",
            "unpriced endpoint",
        )
        require(inner._client.max_retries == 0, "automatic retries enabled")
        self.inner, self.account, self.task = inner, account, task

    def complete(self, *, system, messages, tools):
        request = self.inner.build_request(system=system, messages=messages, tools=tools)
        request["max_tokens"] = OUTPUT_BOUND
        number = self.account.reserve(self.task, digest(request))
        try:
            result = self.inner._client.chat.completions.create(**request)
            data = result.model_dump() if hasattr(result, "model_dump") else result
            reply = normalize(data)
            self.account.settle(number, data)
        except Suspended:
            raise
        except Exception as exc:
            # 不把服务端原始异常、凭据或问题拷贝到控制台。
            status = getattr(exc, "status_code", None)
            raise Suspended(f"unconfirmed response {type(exc).__name__} {status}") from None
        return reply
