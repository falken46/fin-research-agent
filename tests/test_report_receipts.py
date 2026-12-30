"""本地导出只发布已批准的新操作。补回执不能变成再次导出。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from domain import report, report_receipts
from harness.contracts import ToolCall, ToolContext
from harness.session import Session
from harness.tools import Registry
from tests.fakes import ListSink


def context(root, *, call="call_0", turn=1, op="a" * 64, session_id="s1", **kwargs):
    s = Session(id=session_id, profile="test", turn=turn, snapshot_sha="s1-hash")
    params = {"title": "同名", "content_markdown": "待发正文", "artifact_ids": ["ref"]}
    params.update(kwargs)
    args = report.ExportReportArgs(**params)
    ctx = ToolContext(
        session=s,
        config={"outbox": root / "outbox"},
        events=ListSink(),
        call=ToolCall(call, "export_report", args.model_dump_json()),
        operation_id=op,
    )
    return args, ctx


def reports(folder: Path):
    return sorted((folder / "outbox").rglob("*.md"))


def test_registration_recheck_and_duplicate(tmp_path):
    registry = Registry()
    report.register_report_tools(registry)
    tool = registry.get("export_report")
    assert tool.reconcile is report.reconcile_report
    args, ctx = context(tmp_path)
    assert tool.reconcile(args, ctx) is None
    assert list(tmp_path.iterdir()) == []
    first = tool.handler(args, ctx)
    assert first.ok
    (path,) = reports(tmp_path)
    before = path.stat().st_mtime_ns
    assert tool.handler(args, ctx) == tool.reconcile(args, ctx) == first
    assert path.name == first.data["exported"]
    assert reports(tmp_path) == [path] and path.stat().st_mtime_ns == before
    assert ctx.events.types() == ["report_exported"]
    assert ctx.events.events[0].payload["operation_id"] == ctx.operation_id
    for file in (tmp_path / ".outbox.receipts").glob("*.json"):
        assert "待发正文" not in file.read_text("utf8")


@pytest.mark.parametrize("op", ["a" * 64, None])
def test_new_turn_same_call_and_same_title_is_new_work(tmp_path, op):
    first = report.export_report(*context(tmp_path, op=op))
    assert first.ok
    second = report.export_report(
        *context(tmp_path, turn=2, op="b" * 64 if op else None, content_markdown="次轮")
    )
    assert second.ok and len(reports(tmp_path)) == 2
    assert first.data["exported"] != second.data["exported"]
    assert sorted(x.read_text("utf8").splitlines()[-1] for x in reports(tmp_path)) == [
        "待发正文",
        "次轮",
    ]


@pytest.mark.parametrize(
    "changed",
    [
        {"content_markdown": "变更"},
        {"title": "变更"},
        {"artifact_ids": ["another"]},
        {"op": "b" * 64, "content_markdown": "变更"},
        {"call": "call_1"},
        {"turn": 2},
        {"session_id": "another"},
    ],
)
def test_operation_and_position_cannot_be_rebound(tmp_path, changed):
    assert report.export_report(*context(tmp_path)).ok
    (path,) = reports(tmp_path)
    before = path.read_bytes()
    other = context(tmp_path, **changed)
    assert report.reconcile_report(*other) is None
    assert not report.export_report(*other).ok
    assert reports(tmp_path) == [path] and path.read_bytes() == before


@pytest.mark.parametrize(
    "action",
    [
        "report_missing",
        "report_changed",
        "intent_missing",
        "slot_changed",
        "done_changed",
        "done_missing",
    ],
)
def test_reconcile_only_repairs_missing_receipt(tmp_path, action):
    args, ctx = context(tmp_path)
    result = report.export_report(args, ctx)
    (path,) = reports(tmp_path)
    before = path.stat().st_mtime_ns
    kind, what = action.split("_")
    file = (
        path if kind == "report" else next((tmp_path / ".outbox.receipts").glob(f"*.{kind}.json"))
    )
    if what == "missing":
        file.unlink()
    else:
        file.write_text("unexpected", encoding="utf-8")
    if action == "done_missing":
        assert report.reconcile_report(args, ctx) == result
        assert file.is_file() and path.stat().st_mtime_ns == before
    else:
        assert report.reconcile_report(args, ctx) is None
        assert not report.export_report(args, ctx).ok
        if what == "missing":
            assert not file.exists()
        else:
            assert file.read_text("utf8") == "unexpected"


@pytest.mark.parametrize(("step", "written"), [("before", False), ("after", True), ("done", True)])
def test_crash_around_write_and_receipt(tmp_path, monkeypatch, step, written):
    class Crash(BaseException):
        pass

    fn = "_complete_receipt" if step == "done" else "_publish_report"
    original = getattr(report_receipts, fn)

    def interrupt(path, data):
        if step != "before":
            original(path, data)
        raise Crash

    args, ctx = context(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(report_receipts, fn, interrupt)
        with pytest.raises(Crash):
            report.export_report(args, ctx)
    assert len(reports(tmp_path)) == int(written)
    fresh = context(tmp_path)
    if written:
        result = report.reconcile_report(*fresh)
        assert result.ok and result == report.export_report(*fresh)
    else:
        assert report.reconcile_report(*fresh) is None
        assert not report.export_report(*fresh).ok
    assert len(reports(tmp_path)) == int(written)


def test_concurrent_duplicate_returns_one_result(tmp_path):
    args, ctx = context(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rs = list(pool.map(lambda _: report.export_report(args, ctx), range(8)))
    assert rs[0].ok and all(x == rs[0] for x in rs)
    assert len(reports(tmp_path)) == 1 and ctx.events.types() == ["report_exported"]


@pytest.mark.parametrize(
    "kwargs",
    [{"session_id": "../x"}, {"session_id": ".."}, {"session_id": "C:\\target"}, {"op": "../x"}],
)
def test_untrusted_directory_and_operation_are_rejected(tmp_path, kwargs):
    request = context(tmp_path, **kwargs)
    assert report.reconcile_report(*request) is None
    assert not report.export_report(*request).ok
    assert not list(tmp_path.iterdir())


def test_existing_file_without_receipt_is_not_adopted(tmp_path):
    args, ctx = context(tmp_path)
    assert report.export_report(args, ctx).ok
    (path,) = reports(tmp_path)
    (tmp_path / ".outbox.receipts").rename(tmp_path / "history")
    assert report.reconcile_report(args, ctx) is None
    assert not report.export_report(args, ctx).ok
    assert reports(tmp_path) == [path]


def test_conflicting_context_does_not_publish(tmp_path):
    _, ctx = context(tmp_path)
    args, _ = context(tmp_path, content_markdown="修改后的文本")
    assert not report.export_report(args, ctx).ok
    assert not report.export_report(args, replace(ctx, call=None)).ok
    assert not list(tmp_path.iterdir())


def test_denial_never_creates_metadata(tmp_path):
    from harness.approval import AutoDeny
    from harness.dispatcher import Dispatcher
    from harness.policy import Policy, Rule

    _, ctx = context(tmp_path)
    ctx.session.enabled_tools = frozenset({"export_report"})
    registry = Registry()
    report.register_report_tools(registry)
    dispatch = Dispatcher(
        registry=registry,
        approval=AutoDeny(),
        config=ctx.config,
        policy=Policy([Rule("ask", risk="export")]),
    )
    result = dispatch.execute(ctx.call, ctx.session)
    assert result.error.code == "approval_rejected"
    assert list(tmp_path.iterdir()) == []


def test_changed_snapshot_is_not_interchangeable(tmp_path):
    req = context(tmp_path)
    assert report.export_report(*req).ok
    req[1].session.snapshot_sha = "a-new-snapshot"
    assert report.reconcile_report(*req) is None
    assert not report.export_report(*req).ok
    assert len(reports(tmp_path)) == 1


def test_linked_report_requires_review(tmp_path):
    import os

    req = context(tmp_path)
    assert report.export_report(*req).ok
    (path,) = reports(tmp_path)
    os.link(path, tmp_path / "separate-copy")
    assert report.reconcile_report(*req) is None
    assert not report.export_report(*req).ok


def test_legacy_report_is_preserved(tmp_path):
    session = tmp_path / "outbox" / "s1"
    session.mkdir(parents=True)
    old = session / "20261228-000001_同名.md"
    old.write_text("旧报告", encoding="utf8")
    req = context(tmp_path)
    assert report.reconcile_report(*req) is None
    assert report.export_report(*req).ok
    assert old.read_text("utf8") == "旧报告"
    assert len(reports(tmp_path)) == 2


def test_simultaneous_distinct_processes_publish_only_once(tmp_path):
    import subprocess
    import sys
    import time

    # 两个解释器各自初始化工具和会话，用文件做一次同步，排除只有线程锁生效的情况。
    script = """
from pathlib import Path
import sys,time
from tests.test_report_receipts import context
from domain.report import export_report
root=Path(sys.argv[1])
req=context(root)
(root/sys.argv[2]).touch()
until=time.monotonic()+30
while not (root/'start').is_file():
    if time.monotonic()>until:raise RuntimeError("start timeout")
    time.sleep(.02)
result=export_report(*req)
assert result.ok,result
print(len(req[1].events.events))
"""
    with ThreadPoolExecutor(max_workers=2) as pool:

        def run(worker):
            return subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-c", script, str(tmp_path), worker],
                cwd=Path(__file__).resolve().parents[1],
                timeout=60,
                capture_output=True,
                encoding="utf8",
                check=True,
            )

        workers = ["one", "two"]
        jobs = [pool.submit(run, name) for name in workers]
        try:
            until = time.monotonic() + 30
            while not all((tmp_path / name).is_file() for name in workers):
                for job in jobs:
                    if job.done():
                        job.result()
                assert time.monotonic() < until
                time.sleep(0.02)
        finally:
            (tmp_path / "start").touch()
        assert sorted(job.result().stdout.strip() for job in jobs) == ["0", "1"]
    assert len(reports(tmp_path)) == 1
    assert report.reconcile_report(*context(tmp_path)).ok


@pytest.mark.parametrize("rel", ["outbox", "outbox/s1", ".outbox.receipts"])
def test_directory_links_are_not_accepted(tmp_path, rel):
    import os

    other = tmp_path / "sibling"
    other.mkdir()
    link = tmp_path / rel
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # Windows 普通用户可创建目录联接，但不一定拥有创建符号链接的权限。
        import _winapi

        _winapi.CreateJunction(str(other), str(link))
    else:
        link.symlink_to(other, target_is_directory=True)
    req = context(tmp_path)
    assert report.reconcile_report(*req) is None
    assert not report.export_report(*req).ok
    assert list(other.iterdir()) == []


def test_no_overwrite_fallback_if_link_unsupported(tmp_path, monkeypatch):
    def unsupported(src, dst):
        if str(dst).endswith(".md"):
            raise OSError("hard link unavailable")
        return link(src, dst)

    link = report_receipts.os.link
    req = context(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(report_receipts.os, "link", unsupported)
        assert not report.export_report(*req).ok
    assert report.reconcile_report(*req) is None
    assert not report.export_report(*req).ok
    assert not reports(tmp_path)


def test_long_multibyte_title_retains_report_body(tmp_path):
    title = "💡" * 60
    result = report.export_report(*context(tmp_path, title=title))
    assert result.ok
    (path,) = reports(tmp_path)
    assert len(path.name.encode()) <= 255
    assert title in path.read_text("utf8")
