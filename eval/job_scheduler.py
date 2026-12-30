"""Local dependency scheduler for trusted commands. See JOB_SCHEDULER.md."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from graphlib import TopologicalSorter
from pathlib import Path
from threading import Event
from typing import Any

type PathArg = str | os.PathLike[str]
type Record = dict[str, Any]
type Process = subprocess.Popen[bytes]

_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_COLUMNS = ("id", "state", "started_at", "finished_at", "elapsed_s", "exit_code")
_FILES = {"state.json", "ledger.csv", "progress.md"}
_FINAL = {"succeeded", "failed", "blocked", "timed_out", "cancelled", "unresolved"}
_SAFE_ENV = {
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATH",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "USERNAME",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "LANG",
    "LC_ALL",
    "TZ",
    "PYTHONUTF8",
    "PYTHONDONTWRITEBYTECODE",
    "PYTEST_DEBUG_TEMPROOT",
    "RUFF_CACHE_DIR",
    "MYPY_CACHE_DIR",
    "UV_CACHE_DIR",
}


@dataclass(frozen=True)
class Job:
    """A local process. Pass opaque public IDs and explicit executable paths."""

    id: str
    command: Sequence[PathArg]
    cwd: PathArg | None = None
    depends_on: Sequence[str] = ()
    exclusive: bool = False
    mutex: str | None = None
    timeout_s: float = 1800
    inputs: Sequence[PathArg] = ()


def _json(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_hash(path: Path) -> str:
    if not path.is_file():
        raise ValueError("input must be a regular file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _inputs(job: Job) -> tuple[str, ...]:
    return tuple(_file_hash(Path(p)) for p in job.inputs)


def _prepare(
    jobs: Iterable[Job], workers: int
) -> tuple[dict[str, Job], str, dict[str, tuple[str, ...]]]:
    if type(workers) is not int or workers < 1:
        raise ValueError("max_workers must be a positive integer")
    queue = {}
    signatures = []
    checksums = {}
    for item in jobs:
        if (
            not isinstance(item.id, str)
            or not _ID.fullmatch(item.id)
            or item.id in queue
            or type(item.exclusive) is not bool
            or (item.mutex is not None and not _ID.fullmatch(item.mutex))
        ):
            raise ValueError("invalid or repeated job ID or resource")
        if (
            any(isinstance(s, (str, bytes)) for s in (item.command, item.depends_on, item.inputs))
            or type(item.timeout_s) not in (int, float)
            or not math.isfinite(item.timeout_s)
            or item.timeout_s <= 0
        ):
            raise ValueError("invalid arguments or timeout")
        cmd = tuple(os.fsdecode(x) for x in item.command)
        deps = tuple(item.depends_on)
        if not cmd or not cmd[0] or any("\0" in s for s in cmd) or len(set(deps)) != len(deps):
            raise ValueError("invalid command or dependencies")
        directory = Path(item.cwd if item.cwd is not None else Path.cwd()).resolve()
        if not directory.is_dir():
            raise ValueError("invalid working directory")
        files = tuple(directory / p for p in item.inputs)
        queue[item.id] = Job(
            item.id, cmd, directory, deps, item.exclusive, item.mutex, item.timeout_s, files
        )
        checksums[item.id] = _inputs(queue[item.id])
        signatures.append(
            [
                item.id,
                cmd,
                str(directory),
                deps,
                item.exclusive,
                item.mutex,
                item.timeout_s,
                [str(p) for p in files],
                checksums[item.id],
            ]
        )
    if not queue or any(dep not in queue for job in queue.values() for dep in job.depends_on):
        raise ValueError("empty plan or unknown dependency")
    TopologicalSorter({k: j.depends_on for k, j in queue.items()}).prepare()
    return queue, _sha(_json([1, workers, signatures])), checksums


def _guard(folder: Path) -> None:
    if ".." in folder.parts or any(
        p.is_symlink() or p.is_junction() for p in (folder, *folder.parents)
    ):
        raise ValueError("unsafe archive directory")
    if folder.exists():
        allowed = _FILES | {"manifest.json", ".lock", "STOP"}
        for p in folder.iterdir():
            if (
                p.name not in allowed
                or p.is_symlink()
                or p.is_junction()
                or not p.is_file()
                or p.stat().st_nlink != 1
            ):
                raise ValueError("unexpected or unsafe archive entry")


@contextmanager
def _lock(folder: Path) -> Iterator[None]:
    _guard(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("archive is in use") from None
        yield


def _replace(path: Path, raw: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(temp, path)
        finally:
            tmp.close()
            temp.unlink(missing_ok=True)


def _render(state: Record) -> dict[str, bytes]:
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(_COLUMNS)
    lines = [
        "# 本地任务进度",
        "",
        "| 任务 | 状态 | 耗时（秒） | 退出码 |",
        "| --- | --- | --- | --- |",
    ]
    for row in state["jobs"]:
        writer.writerow(row[c] for c in _COLUMNS)
        parts = [row[k] for k in ("id", "state", "elapsed_s", "exit_code")]
        lines.append("| " + " | ".join(str(x) if x is not None else "—" for x in parts) + " |")
    lines.extend(["", "## 事件记录（UTC）", ""])
    for event in state["events"]:
        lines.append(f"- {event['at']}　{event['id']}　{event['state']}")
    return {
        "state.json": _json(state),
        "ledger.csv": text.getvalue().encode(),
        "progress.md": ("\n".join(lines) + "\n").encode(),
    }


def _save(folder: Path, state: Record) -> None:
    _guard(folder)
    docs = _render(state)
    for name, raw in docs.items():
        _replace(folder / name, raw)
    _replace(folder / "manifest.json", _json({k: _sha(v) for k, v in docs.items()}))


def _read(folder: Path) -> Record:
    _guard(folder)
    try:
        state = json.loads((folder / "state.json").read_bytes())
        docs = _render(state)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (
            state["schema"] != 1
            or set(manifest) != _FILES
            or any(
                _sha(v) != manifest[k] or v != (folder / k).read_bytes() for k, v in docs.items()
            )
            or any(
                r["state"] not in _FINAL | {"pending", "running"} or not _ID.fullmatch(r["id"])
                for r in state["jobs"]
            )
        ):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        raise ValueError("incomplete or inconsistent job archive") from None
    return state


def verify_archive(archive_dir: PathArg) -> dict[str, str]:
    """Verify saved bytes after a run. Store a separate manifest digest for provenance."""
    data = _read(Path(archive_dir).absolute())
    return {r["id"]: r["state"] for r in data["jobs"]}


def _spawn(job: Job) -> Process:
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    env = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV}
    return subprocess.Popen(
        job.command,
        cwd=job.cwd,
        env=env,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        start_new_session=os.name != "nt",
    )


def _stop(proc: Process) -> bool:
    try:
        if proc.poll() is not None:
            return True
        if os.name == "nt":
            killer = Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"
            done = subprocess.run(
                [killer, "/PID", str(proc.pid), "/T", "/F"],
                timeout=8,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
            )
            if done.returncode != 0:
                raise OSError
        else:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        return True
    except (OSError, KeyError, subprocess.TimeoutExpired):
        # Failure to kill the process tree leaves its descendants uncertain.
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        return False


def run_jobs(
    jobs: Iterable[Job], archive_dir: PathArg, *, max_workers: int = 2, cancel: Event | None = None
) -> dict[str, str]:
    """Run ready tasks concurrently, returning the latest state of every task."""
    plan, signature, checksums = _prepare(jobs, max_workers)
    folder = Path(archive_dir).absolute()
    known = (folder / ".lock").exists()
    with _lock(folder):
        if known or any((folder / name).exists() for name in _FILES | {"manifest.json"}):
            state = _read(folder)
            if (
                state["plan_sha256"] != signature
                or state["max_workers"] != max_workers
                or [r["id"] for r in state["jobs"]] != list(plan)
            ):
                raise ValueError("changed plan or inputs require a new archive")
        else:
            state = {
                "schema": 1,
                "plan_sha256": signature,
                "max_workers": max_workers,
                "jobs": [dict.fromkeys(_COLUMNS) | {"id": k, "state": "pending"} for k in plan],
                "events": [],
            }
            _save(folder, state)
        rows = {x["id"]: x for x in state["jobs"]}
        active: dict[str, tuple[Process, float]] = {}

        def change(k: str, status: str, **values: Any) -> None:
            stamp = datetime.now(UTC).isoformat(timespec="milliseconds")
            rows[k].update(state=status, **values)
            rows[k]["started_at" if status == "running" else "finished_at"] = stamp
            state["events"].append(dict(at=stamp, id=k, state=status))
            _save(folder, state)

        def cancelled() -> bool:
            return (cancel is not None and cancel.is_set()) or (folder / "STOP").exists()

        for k, r in rows.items():
            if r["state"] == "running":
                change(k, "unresolved")
        try:
            while active or any(r["state"] == "pending" for r in rows.values()):
                for k, (proc, start) in list(active.items()):
                    code = proc.poll()
                    elapsed = time.monotonic() - start
                    if code is not None:
                        status = "succeeded" if code == 0 else "failed"
                    elif cancelled() or elapsed >= plan[k].timeout_s:
                        status = "cancelled" if cancelled() else "timed_out"
                        if not _stop(proc):
                            status = "unresolved"
                        code = proc.returncode
                    else:
                        continue
                    active.pop(k)
                    change(k, status, elapsed_s=round(time.monotonic() - start, 6), exit_code=code)
                for k, job in plan.items():
                    if rows[k]["state"] != "pending":
                        continue
                    dependencies = [rows[d]["state"] for d in job.depends_on]
                    if any(x in _FINAL - {"succeeded"} for x in dependencies) or any(
                        x["state"] == "unresolved" for x in rows.values()
                    ):
                        change(k, "blocked")
                    elif cancelled():
                        change(k, "cancelled")
                    elif all(x == "succeeded" for x in dependencies):
                        if len(active) >= max_workers or any(plan[i].exclusive for i in active):
                            break
                        if job.exclusive and active:
                            break
                        if job.mutex and any(plan[i].mutex == job.mutex for i in active):
                            continue
                        try:
                            valid = _inputs(job) == checksums[k]
                        except (ValueError, OSError):
                            valid = False
                        if not valid:
                            change(k, "blocked", reason="input_changed")
                            continue
                        change(k, "running")
                        if cancelled():
                            change(k, "cancelled")
                            continue
                        start = time.monotonic()
                        try:
                            active[k] = (_spawn(job), start)
                        except (ValueError, OSError):
                            change(k, "failed", elapsed_s=round(time.monotonic() - start, 6))
                if active:
                    time.sleep(0.03)
        finally:
            for k, (proc, _) in active.items():
                _stop(proc)
                # An interrupted dispatch cannot establish a successful result.
                with suppress(OSError, ValueError):
                    change(k, "unresolved")
        return {k: v["state"] for k, v in rows.items()}
