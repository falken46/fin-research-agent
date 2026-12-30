"""本机报告回执。审批由调度器负责，文件系统只接受已授权的新操作与核对。

同一目录内的进程用 SQLite 写锁串行核对。意图和完成标记独立写入，进程
退出后仍可读取。发布依赖同卷硬链接，不能支持时停止，不回退到覆盖写入。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _directory(path: Path) -> None:
    if path.is_symlink() or path.is_junction() or (os.path.lexists(path) and not path.is_dir()):
        raise ValueError("导出目录或回执目录需要核对")


def _exists(file: Path) -> bool:
    """悬空链接、管道和外部硬链接都不能当成可接受的本地文件。"""
    try:
        info = file.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("不是独立的普通文件")
    return True


def _matches(file: Path, data: bytes) -> bool:
    return _exists(file) and file.stat().st_size == len(data) and file.read_bytes() == data


def _put_once(folder: Path, path: Path, data: bytes) -> None:
    # 只把完整的文件链接到正式名称，即使已有文件内容相同也不替换。
    fd, name = tempfile.mkstemp(dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _receipts(outbox: Path) -> Path:
    return outbox.with_name(f".{outbox.name}.receipts")


def _publish_report(path: Path, data: bytes) -> None:
    _put_once(_receipts(path.parents[1]), path, data)


def _complete_receipt(path: Path, data: bytes) -> None:
    _put_once(path.parent, path, data)


@dataclass(frozen=True)
class Delivery:
    path: Path
    data: bytes
    slot: str
    operation_id: str
    request_sha: str

    def verify_or_publish(self, *, reconcile: bool) -> bool:
        """返回是否新发布。没有可信意图或落盘内容不一致时抛出异常。"""
        outbox = self.path.parents[1]
        receipts = _receipts(outbox)
        lock = receipts / "operations.lock"
        for folder in (outbox, self.path.parent, receipts):
            _directory(folder)
        if not reconcile:
            receipts.mkdir(parents=True, exist_ok=True)
        if not _exists(lock) and reconcile:
            raise ValueError("未发现已登记的导出")
        with closing(sqlite3.connect(lock, timeout=5)) as guard:
            guard.execute("BEGIN IMMEDIATE")
            return self._locked(receipts, reconcile)

    def _locked(self, receipts: Path, reconcile: bool) -> bool:
        # 位置唯一，操作号也唯一。换参数不能通过另取操作号绕开同轮同调用。
        claim = receipts / f"{self.slot}.slot.json"
        intent = receipts / f"{self.operation_id}.intent.json"
        done = receipts / f"{self.operation_id}.done.json"
        manifest = canonical(
            dict(
                version=1,
                slot=self.slot,
                operation_id=self.operation_id,
                request_sha=self.request_sha,
                report_sha=digest(self.data),
                target_sha=digest(str(self.path.resolve()).encode()),
            )
        )
        receipt = canonical(dict(version=1, intent_sha=digest(manifest), completed=True))
        fresh = not any(_exists(path) for path in (claim, intent, done, self.path))
        if fresh:
            if reconcile or any(self.path.parent.glob(self.slot[:32] + "_*.md")):
                raise ValueError("导出缺少原操作记录")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _directory(self.path.parent)
            _put_once(receipts, claim, manifest)
            _put_once(receipts, intent, manifest)
            _publish_report(self.path, self.data)
        if not (
            _matches(claim, manifest)
            and _matches(intent, manifest)
            and _matches(self.path, self.data)
        ):
            raise ValueError("导出意图、执行位置或正文不一致")
        if _exists(done):
            if not _matches(done, receipt):
                raise ValueError("完成回执不一致")
        else:
            _complete_receipt(done, receipt)
        return fresh
