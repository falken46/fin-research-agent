"""沙箱计算。docs/architecture.md §6.3。

容器断网、只读根文件系统、非 root、限内存 / CPU / 进程数、30 秒超时。
容器里没有数据库：只能处理经过受约束查询、已写入审计的产物，绕不开查询层。
Docker 不可用时拒绝执行，不退回本机执行；镜像不存在时不自动拉取（--pull never）。

取代 mini-claude-code 的 bash 工具（已在提交 3ff4a37 移除）。
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field

from harness.artifacts import ARTIFACT_ID
from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec

SANDBOX_IMAGE = "fin-sandbox:py312"
TIMEOUT_S = 30
STARTUP_MARGIN_S = 30  # 容器启动与清理的余量；代码本身的 30 秒由容器内的 timeout 控制
MAX_CODE_CHARS = 8000
MAX_INPUTS = 5
MAX_STDOUT_CHARS = 4000
MAX_STDERR_CHARS = 2000
MAX_OUTPUT_FILES = 10
MAX_OUTPUT_BYTES = 10 * 1024 * 1024


class RunPythonArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=MAX_CODE_CHARS, description="要执行的 Python 代码")
    inputs: list[Annotated[str, Field(pattern=ARTIFACT_ID.pattern)]] = Field(
        default_factory=list,
        max_length=MAX_INPUTS,
        description="要传入的 artifact_id；容器内路径为 /input/<artifact_id>.parquet",
    )


def docker_command(run_dir: Path, container_name: str, image: str = SANDBOX_IMAGE) -> list[str]:
    """构造 docker run 参数。用命令行而不是 SDK：参数一目了然，能原样写进审计。

    只挂载本次运行的 input（只读）与 output 两个目录，不挂数据库、不挂项目目录。
    容器名用于超时后强制删除。
    """
    return [
        "docker", "run", "--rm",
        "--name", container_name,
        "--pull", "never",
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:size=64m",
        "--memory", "512m",
        "--cpus", "1",
        "--pids-limit", "128",
        "--user", "65534:65534",
        "-v", f"{run_dir / 'input'}:/input:ro",
        "-v", f"{run_dir / 'output'}:/output",
        image,
        "timeout", "-s", "KILL", str(TIMEOUT_S), "python", "/input/main.py",
    ]  # fmt: skip


class Runner(Protocol):
    def available(self) -> bool: ...
    def run(self, cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]: ...
    def remove(self, container_name: str) -> None: ...


class DockerRunner:
    def available(self) -> bool:
        try:
            probe = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                                   capture_output=True, timeout=15)  # fmt: skip
        except (OSError, subprocess.TimeoutExpired):
            return False
        return probe.returncode == 0

    def run(self, cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)  # fmt: skip

    def remove(self, container_name: str) -> None:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=30)


def collect_outputs(output_dir: Path) -> list[Path]:
    """只收普通文件；符号链接一律拒绝（容器可以建指向宿主机路径的链接）。超限时抛 ValueError。"""
    files = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"输出中有符号链接，拒绝登记：{path.name}")
        if path.is_file():
            files.append(path)
    if len(files) > MAX_OUTPUT_FILES:
        raise ValueError(f"输出文件 {len(files)} 个，超过上限 {MAX_OUTPUT_FILES} 个")
    if sum(path.stat().st_size for path in files) > MAX_OUTPUT_BYTES:
        raise ValueError("输出文件合计超过 10MB")
    return files


def _stage(run_dir: Path, args: RunPythonArgs, ctx: ToolContext) -> None:
    (run_dir / "output").mkdir(parents=True)
    (run_dir / "input" / "main.py").write_text(args.code, encoding="utf-8")
    for artifact_id in args.inputs:
        source = ctx.artifacts.path_of(artifact_id)
        shutil.copyfile(source, run_dir / "input" / f"{artifact_id}{source.suffix}")


def execute(args: RunPythonArgs, ctx: ToolContext, runner: Runner, root: Path) -> ToolResult:
    if ctx.artifacts is None:
        return ToolResult.failure("tool_error", "当前环境没有配置产物存储", retryable=False)
    if not runner.available():
        return ToolResult.failure(
            "tool_error", "沙箱不可用（Docker 未运行），拒绝执行；不会在本机直接运行代码",
            retryable=False,
        )  # fmt: skip
    run_id = uuid.uuid4().hex[:8]
    run_dir, container = root / run_id, f"fin-sbx-{run_id}"
    (run_dir / "input").mkdir(parents=True)
    outputs: list[Path] = []
    ids: list[str] = []
    rejected = ""
    try:
        try:
            _stage(run_dir, args, ctx)
        except FileNotFoundError as exc:
            return ToolResult.failure("invalid_arguments", str(exc), retryable=False)
        cmd = docker_command(run_dir, container)
        started = time.monotonic()
        try:
            proc = runner.run(cmd, timeout=TIMEOUT_S + STARTUP_MARGIN_S)
        except subprocess.TimeoutExpired:
            runner.remove(container)
            proc = subprocess.CompletedProcess(cmd, 137, "", "容器超时，已强制删除")
        duration_ms = int((time.monotonic() - started) * 1000)
        if proc.returncode == 0:
            try:
                outputs = collect_outputs(run_dir / "output")
            except ValueError as exc:
                rejected = str(exc)
            ids = [ctx.artifacts.save_file(ctx.session.id, "run_python", p) for p in outputs]
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)

    # 代码只要执行过就留记录，不论成败；命令原样写入，审计能看到隔离参数
    ctx.emit("sandbox_executed", command=cmd, exit_code=proc.returncode, duration_ms=duration_ms,
             inputs=args.inputs, artifact_ids=ids, rejected=rejected)  # fmt: skip
    if proc.returncode == 137:
        message = f"代码运行超过 {TIMEOUT_S} 秒或超出内存上限，已终止"
        return ToolResult.failure("timeout", message, retryable=False)
    if proc.returncode == 125:  # docker 自身出错，容器没有启动（如镜像未构建）
        message = f"沙箱容器没有启动：{proc.stderr[-MAX_STDERR_CHARS:]}"
        return ToolResult.failure("tool_error", message, retryable=False)
    if proc.returncode:
        stderr = proc.stderr[-MAX_STDERR_CHARS:]
        return ToolResult.failure("tool_error", f"退出码 {proc.returncode}：{stderr}")
    if rejected:
        return ToolResult.failure("tool_error", f"{rejected}；未登记任何输出")
    return ToolResult.success({
        "stdout": proc.stdout[:MAX_STDOUT_CHARS],
        "stdout_truncated": len(proc.stdout) > MAX_STDOUT_CHARS,
        "duration_ms": duration_ms,
        "outputs": [{"artifact_id": i, "name": p.name} for i, p in zip(ids, outputs, strict=True)],
    })  # fmt: skip


def register_sandbox_tools(registry: Registry, root: Path, runner: Runner | None = None) -> None:
    """root 是每次运行的临时目录所在处；运行结束即删除，输出已登记为产物。"""
    chosen = runner or DockerRunner()

    def run_python(args: RunPythonArgs, ctx: ToolContext) -> ToolResult:
        return execute(args, ctx, chosen, root)

    registry.register(
        ToolSpec(
            "run_python",
            "在断网、无数据库的沙箱里运行 Python（pandas / numpy / pyarrow / matplotlib），"
            f"限时 {TIMEOUT_S} 秒。inputs 传入的产物在 /input/<artifact_id>.parquet；"
            "写到 /output 的文件会登记为新产物（图表存 PNG）。用 print 输出结论。",
            RunPythonArgs,
            run_python,
            "compute",
            TIMEOUT_S + STARTUP_MARGIN_S + 30,
        )
    )
