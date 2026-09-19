"""SQLite 连接的统一打开方式：会话库与审计表共用。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """提交或回滚后一定关闭连接。

    sqlite3 连接自带的 with 只管事务、不关闭连接，在 Windows 上会一直锁住数据库文件。
    """
    con = sqlite3.connect(path)
    try:
        with con:
            yield con
    finally:
        con.close()
