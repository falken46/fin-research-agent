"""Local scheduler contract tests. All subprocesses are small, offline Python scripts."""

import csv
import json
import sys
from threading import Event

import pytest

from eval import job_scheduler as scheduler
from eval.job_scheduler import Job, run_jobs, verify_archive


def command(script="pass", *args):
    return (sys.executable, "-I", "-B", "-X", "utf8", "-c", script, *args)


def events(folder):
    return [
        (r["id"], r["state"]) for r in json.loads((folder / "state.json").read_bytes())["events"]
    ]


def test_dependency_order_failure_and_resume(tmp_path):
    out = tmp_path / "state"
    witness = tmp_path / "runs"
    jobs = [
        Job("child", command(), depends_on=("bad",)),
        Job("next", command(), depends_on=("child",)),
        Job("bad", command("raise SystemExit(7)")),
        Job(
            "other",
            command("from pathlib import Path;Path('runs').touch(exist_ok=False)"),
            cwd=tmp_path,
        ),
        Job("final", command(), depends_on=("other",)),
    ]
    want = dict(bad="failed", child="blocked", next="blocked", other="succeeded", final="succeeded")
    assert run_jobs(jobs, out) == want == verify_archive(out)
    assert witness.exists()
    stamp = (out / "state.json").stat().st_mtime_ns
    assert run_jobs(jobs, out) == want
    assert stamp == (out / "state.json").stat().st_mtime_ns
    history = events(out)
    assert history.index(("other", "succeeded")) < history.index(("final", "running"))
    assert ("next", "running") not in history
    rows = {r["id"]: r for r in csv.DictReader((out / "ledger.csv").read_text().splitlines())}
    assert rows["bad"]["exit_code"] == "7"
    assert rows["next"]["started_at"] == ""
    assert "other" in (out / "progress.md").read_text("utf8")


def test_parallel_resource_and_exclusive(tmp_path):
    script = """
from pathlib import Path
import sys, time
Path(sys.argv[1]).touch()
deadline=time.monotonic()+5
while not Path(sys.argv[2]).exists():
    if time.monotonic()>deadline: raise SystemExit(2)
    time.sleep(.01)
"""
    out = tmp_path / "log"
    jobs = [
        Job("a", command(script, "a", "b"), cwd=tmp_path, mutex="ram"),
        Job("locked", command(), mutex="ram"),
        Job("b", command(script, "b", "a"), cwd=tmp_path),
        Job("benchmark", command(), exclusive=True),
        Job("after", command()),
    ]
    assert set(run_jobs(jobs, out).values()) == {"succeeded"}
    running = set()
    peak = 0
    for key, status in events(out):
        if status == "running":
            running.add(key)
        else:
            running.remove(key)
        peak = max(peak, len(running))
        assert not {"a", "locked"} <= running
        assert "benchmark" not in running or len(running) == 1
    assert peak == 2 and not running


def test_serial_and_missing_executable(tmp_path):
    jobs = [Job("a", command()), Job("b", command()), Job("c", (tmp_path / "not-present",))]
    assert run_jobs(jobs, tmp_path, max_workers=1) == dict(a="succeeded", b="succeeded", c="failed")
    assert events(tmp_path)[:3] == [("a", "running"), ("a", "succeeded"), ("b", "running")]


@pytest.mark.parametrize(
    "id_", ["", "../escape", r"..\pass", "a/b", "a:b", "=FORMULA", "a\nb", "A" * 65]
)
def test_public_ids_are_safe(tmp_path, id_):
    with pytest.raises(ValueError):
        run_jobs([Job(id_, command())], tmp_path)


@pytest.mark.parametrize(
    "jobs",
    [
        [],
        [Job("a", "invalid")],
        [Job("a", ())],
        [Job("a", command(), timeout_s=float("nan"))],
        [Job("a", command(), timeout_s=0)],
        [Job("a", command(), depends_on=("missing",))],
        [Job("a", command()), Job("a", command())],
        [Job("a", command(), depends_on=("b",)), Job("b", command(), depends_on=("a",))],
    ],
)
def test_bad_plan_does_not_launch(tmp_path, jobs):
    with pytest.raises(ValueError):
        run_jobs(jobs, tmp_path)
    assert not list(tmp_path.iterdir())


def test_plan_signature_and_checksum(tmp_path):
    marker = tmp_path / "input.txt"
    marker.write_text("1")
    out = tmp_path / "result"
    job = Job("a", command(), cwd=tmp_path, inputs=("input.txt",))
    run_jobs([job], out)
    with pytest.raises(ValueError):
        run_jobs([job], out, max_workers=0)
    with pytest.raises(ValueError):
        run_jobs([job], out, max_workers=3)
    with pytest.raises(ValueError):
        run_jobs([Job("a", command("raise SystemExit(2)"))], out)
    marker.write_text("2")
    with pytest.raises(ValueError):
        run_jobs([job], out)
    marker.write_text("1")
    (out / "progress.md").write_text("tamper")
    with pytest.raises(ValueError):
        verify_archive(out)
    with pytest.raises(ValueError):
        run_jobs([job], out)


def test_cancel_before_and_while_running(tmp_path):
    event = Event()
    event.set()
    assert run_jobs([Job("first", command())], tmp_path / "early", cancel=event) == {
        "first": "cancelled"
    }
    out = tmp_path / "signalled"
    out.mkdir()
    task = command("from pathlib import Path;import time;Path('STOP').touch();time.sleep(20)")
    jobs = [Job("a", task, cwd=out, timeout_s=6), Job("b", command(), depends_on=("a",))]
    assert run_jobs(jobs, out) == {"a": "cancelled", "b": "blocked"}
    assert run_jobs(jobs, out) == verify_archive(out)


def test_timeout_is_terminal(tmp_path):
    tasks = [Job("slow", command("import time;time.sleep(12)"), timeout_s=0.15)]
    assert run_jobs(tasks, tmp_path) == {"slow": "timed_out"}
    assert run_jobs(tasks, tmp_path) == {"slow": "timed_out"}
    assert events(tmp_path) == [("slow", "running"), ("slow", "timed_out")]


def test_ambiguous_dispatch_is_never_retried(tmp_path, monkeypatch):
    def interrupted(job):
        raise KeyboardInterrupt

    jobs = [Job("first", command()), Job("child", command(), depends_on=("first",))]
    monkeypatch.setattr(scheduler, "_spawn", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_jobs(jobs, tmp_path)
    assert verify_archive(tmp_path) == dict(first="running", child="pending")
    assert run_jobs(jobs, tmp_path) == dict(first="unresolved", child="blocked")
    assert events(tmp_path).count(("first", "running")) == 1


def test_exclusive_writer_and_path_guard(tmp_path):
    job = Job("reader", command())
    out = tmp_path / "archive"
    with scheduler._lock(out), pytest.raises(ValueError):
        run_jobs([job], out)
    with pytest.raises(ValueError):
        run_jobs([job], out / ".." / "outside")
    leaf = tmp_path / "sibling"
    leaf.write_text("untouched")
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    (unsafe / "progress.md").hardlink_to(leaf)
    with pytest.raises(ValueError):
        run_jobs([job], unsafe)
    assert leaf.read_text() == "untouched"
    with pytest.raises(ValueError):
        run_jobs([job], tmp_path)


def test_no_command_stream_or_secret_environment_in_archive(tmp_path, monkeypatch):
    secret = "mock-key-payload"
    monkeypatch.setenv("SECRET_FOR_SCHEDULER", secret)
    script = """
import os,sys
assert "SECRET_FOR_SCHEDULER" not in os.environ
print(sys.argv[1])
print(sys.argv[1], file=sys.stderr)
"""
    out = tmp_path / "public"
    assert run_jobs([Job("opaque", command(script, secret))], out) == dict(opaque="succeeded")
    for p in out.iterdir():
        text = p.read_text("utf8")
        assert secret not in text and str(tmp_path) not in text and "sys.argv" not in text


@pytest.mark.parametrize("action", ["write_text('new')", "unlink()"])
def test_waiting_input_must_remain_frozen(tmp_path, action):
    original = tmp_path / "input"
    original.write_text("old")
    marker = tmp_path / "not-started"
    change = command(f"from pathlib import Path;Path('input').{action}")
    consume = command("from pathlib import Path;Path('not-started').touch()")
    jobs = [
        Job("produce", change, cwd=tmp_path),
        Job("consume", consume, cwd=tmp_path, depends_on=("produce",), inputs=("input",)),
        Job("after", command(), depends_on=("consume",)),
        Job("other", command()),
    ]
    state = run_jobs(jobs, tmp_path / "results")
    assert state == {
        "produce": "succeeded",
        "consume": "blocked",
        "after": "blocked",
        "other": "succeeded",
    }
    assert not marker.exists()
    rows = json.loads((tmp_path / "results/state.json").read_bytes())["jobs"]
    assert rows[1]["reason"] == "input_changed" and rows[1]["started_at"] is None


def test_interruption_reaps_all_children_even_when_kill_fails(tmp_path, monkeypatch):
    waited = []
    killed = []

    class FakeProcess:
        def __init__(self, key):
            self.key = key
            self.pid = 123456789

        def poll(self):
            return None

        def kill(self):
            killed.append(self.key)
            if self.key == "a":
                raise PermissionError

        def wait(self, *, timeout):
            assert 0 < timeout <= 5
            waited.append(self.key)
            if self.key == "a":
                raise scheduler.subprocess.TimeoutExpired("mock", timeout)

    def fail_tree(*args, **kwargs):
        raise PermissionError

    def run(job):
        if job.id == "c":
            raise KeyboardInterrupt
        return FakeProcess(job.id)

    monkeypatch.setattr(scheduler, "_spawn", run)
    monkeypatch.setattr(scheduler.subprocess, "run", fail_tree)
    monkeypatch.setattr(scheduler.os, "killpg", fail_tree, raising=False)
    jobs = [Job(key, command()) for key in ("a", "b", "c")]
    with pytest.raises(KeyboardInterrupt):
        run_jobs(jobs, tmp_path, max_workers=3)
    assert killed == waited == ["a", "b"]
    assert run_jobs(jobs, tmp_path, max_workers=3) == dict.fromkeys("abc", "unresolved")


def test_windows_approval_identity_available_but_never_archived(tmp_path, monkeypatch):
    marker = "example-scheduler-local-user"
    monkeypatch.setenv("USERNAME", marker)
    out = tmp_path / "identity"
    script = "import os, getpass; assert os.environ['USERNAME'] == getpass.getuser() == " + repr(
        marker
    )
    assert run_jobs([Job("identity", command(script))], out) == {"identity": "succeeded"}
    assert verify_archive(out) == {"identity": "succeeded"}
    assert not any(marker.encode() in f.read_bytes() for f in out.rglob("*") if f.is_file())
