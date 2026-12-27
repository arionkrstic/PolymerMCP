"""Offline native Windows installation probes. See docs/windows.md."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil

from . import updater
from .domain import Problem


def _environment(work: Path) -> dict[str, str]:
    system = os.environ["SYSTEMROOT"]
    env = {
        "SYSTEMROOT": system,
        "WINDIR": system,
        "PATH": str(Path(system) / "System32"),
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        "POLYMERMCP_OFFLINE": "1",
    }
    for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR"):
        env[key] = str(work)
    for library in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        env[f"{library}_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    return env


def _object(data: bytes, verb: str) -> dict:
    try:
        value = json.loads(data)
    except ValueError:
        value = None
    if not isinstance(value, dict) or "error" in value:
        raise Problem("bad_output", f"Expected a JSON object without errors from {verb}")
    return value


def _exchange(child: subprocess.Popen, serve: bool) -> bytes:
    if serve:
        # Wait for each reply *before* EOF; a server may cancel in-flight work on disconnect.
        def send(method, params, request_id=None):
            message = {"jsonrpc": "2.0", "method": method, "params": params}
            if request_id is not None:
                message["id"] = request_id
            assert child.stdin is not None
            child.stdin.write(json.dumps(message).encode() + b"\r\n")
            child.stdin.flush()

        def receive(request_id):
            assert child.stdout is not None
            reply = _object(child.stdout.readline(), "serve")
            if (
                reply.get("jsonrpc") != "2.0"
                or reply.get("id") != request_id
                or not isinstance(reply.get("result"), dict)
            ):
                raise Problem("bad_output", "Unexpected serve response")
            return reply["result"]

        send(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "windows-probe", "version": "1"},
            },
            1,
        )
        if "capabilities" not in receive(1):
            raise Problem("bad_output", "Missing serve capabilities")
        send("notifications/initialized", {})
        send("tools/list", {}, 2)
        tools = receive(2).get("tools")
        if not isinstance(tools, list) or not any(
            isinstance(tool, dict) and tool.get("name") == "poly_capabilities" for tool in tools
        ):
            raise Problem("bad_output", "Missing serve tool registry")
    stdout, _ = child.communicate()
    if child.returncode:
        raise Problem("command_failed", f"Child exited with code {child.returncode}")
    if serve and stdout.strip():
        raise Problem("bad_output", "Unexpected serve output after tools/list")
    return stdout


class _Accounting(ctypes.Structure):
    # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION (QueryInformationJobObject class 1).
    _fields_ = [
        ("times", ctypes.c_int64 * 4),
        ("faults", wintypes.DWORD),
        ("total", wintypes.DWORD),
        ("active", wintypes.DWORD),
        ("exited", wintypes.DWORD),
    ]


def _wait_empty(kernel, job, timeout: float) -> bool:
    info = _Accounting()
    deadline = time.monotonic() + timeout
    while kernel.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
        if not info.active:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    raise OSError("Could not query the Windows job")


def _run(command: list[str], work: Path, *, serve=False, timeout=120) -> bytes:
    """Contain launcher, Python and descendants before any of them can spawn workers."""
    if sys.platform != "win32":
        raise Problem("unsupported", "Windows jobs require native Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = wintypes.HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ctypes.WinError()
    try:
        try:
            child = subprocess.Popen(
                command,
                cwd=work,
                env=_environment(work),
                creationflags=0x00000004,  # CREATE_SUSPENDED
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError as exc:
            raise Problem("missing_executable", "Executable not found") from exc
        with child, ThreadPoolExecutor(max_workers=1) as pool:
            # CPython's Windows Popen retains the native process handle until reaped.
            process = wintypes.HANDLE(int(getattr(child, "_handle", 0)))
            if not kernel.AssignProcessToJobObject(job, process):
                error = ctypes.WinError()
                child.kill()
                raise error
            try:
                psutil.Process(child.pid).resume()
                output = pool.submit(_exchange, child, serve).result(timeout=timeout)
                if not _wait_empty(kernel, job, 0.5):
                    raise Problem("leaked_process", "Worker still running after command exit")
                return output
            except BrokenPipeError as exc:
                raise Problem("command_failed", "Child disconnected unexpectedly") from exc
            except TimeoutError as exc:
                raise Problem("timeout", "Windows command timed out") from exc
            finally:
                # Kill before closing pipes or joining the reader, even on protocol errors.
                if not kernel.TerminateJobObject(job, 1):
                    raise ctypes.WinError()
                if not _wait_empty(kernel, job, 5):
                    raise Problem("cleanup_failed", "Processes still active in the Windows job")
    finally:
        kernel.CloseHandle(job)


def _workflow(exe: Path, work: Path) -> None:
    cli = [str(exe)]
    module = [sys.executable, "-m", "polymermcp"]
    project = str(work / "project Δ")
    backup = str(work / "backup Δ")
    restored = str(work / "restored Δ")

    def invoke(prefix, verb, *args):
        try:
            return _run([*prefix, verb, *args], work, serve=verb == "serve")
        except Problem as exc:
            launcher = "module" if prefix == module else "entrypoint"
            raise Problem(str(exc.detail["code"]), f"{launcher} {verb}: {exc}") from exc

    def report(prefix, verb, *args):
        return _object(invoke(prefix, verb, *args, "--json"), verb)

    for prefix in (cli, module):
        if report(prefix, "doctor").get("ok") is not True:
            raise Problem("bad_output", "doctor did not report ok=true")
    invoke(cli, "init", "--project", project)
    demo = report(cli, "demo", "--offline", "--project", project)
    if (
        demo.get("matched") is not True
        or demo.get("evidence") != "synthetic"
        or not all(
            isinstance(demo.get(k), str) and demo[k].strip() for k in ("original_job", "refit_job")
        )
        or not all(
            type(demo.get(k)) in (int, float) and abs(demo[k]) <= sys.float_info.max
            for k in ("r1", "r2")
        )
    ):
        raise Problem("bad_output", "Invalid synthetic demo result")

    def replay(prefix, path):
        result = report(prefix, "replay", demo["original_job"], "--project", path).get("result")
        if not isinstance(result, dict) or result.get("matched") is not True:
            raise Problem("bad_output", "replay did not match")

    replay(cli, project)
    invoke(cli, "serve", "--project", project)
    invoke(cli, "backup", backup, "--project", project)
    invoke(cli, "restore", backup, "--project", restored)
    replay(module, restored)


def _pointer_check(work: Path) -> None:
    """Exercise the real publication primitive, not a release download or installation."""
    root = work / "synthetic install"
    root.mkdir()
    pointer = root / "state.json"
    updater._commit(root, {"current": "before"})
    before = pointer.read_bytes()
    candidate = {"current": "after"}
    with pointer.open("rb"):
        try:
            updater._commit(root, candidate)
        except PermissionError as exc:
            if not exc.filename2 or Path(exc.filename2) != pointer:
                raise
        else:
            raise Problem("unsafe_switch", "Replaced an open Windows pointer")
    if pointer.read_bytes() != before or list(root.glob("*.tmp")):
        raise Problem("unsafe_switch", "Failed switch damaged the pointer or left temporary files")
    updater._commit(root, candidate)
    if json.loads(pointer.read_bytes()) != candidate:
        raise Problem("unsafe_switch", "Could not publish after releasing the pointer")


def run(*, workdir: Path, entrypoint: Path) -> dict:
    """Probe an installed CLI in a fresh, automatically removed directory."""
    if sys.platform != "win32":
        raise Problem("unsupported", "Run this probe on native Windows")
    if not workdir.is_absolute() or not workdir.is_dir():
        raise Problem("invalid_path", "Expected an existing absolute work directory")
    if not entrypoint.is_absolute() or entrypoint.suffix.lower() != ".exe":
        raise Problem("invalid_path", "Expected an absolute .exe path")
    with TemporaryDirectory(dir=workdir, prefix="Polymer μ ") as tmp:
        work = Path(tmp)
        try:
            _run([str(work / "missing.exe")], work)
        except Problem as exc:
            if exc.detail["code"] != "missing_executable":
                raise
        else:
            raise Problem("unexpected_executable", "Missing executable unexpectedly ran")
        _pointer_check(work)
        _workflow(entrypoint, work)
    return {
        "ok": True,
        "unicode_spaced_entrypoint": not str(entrypoint).isascii() and " " in str(entrypoint),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument(
        "--entrypoint", type=Path, default=Path(sys.executable).with_name("polymermcp.exe")
    )
    args = parser.parse_args(argv)
    try:
        report = run(workdir=args.workdir, entrypoint=args.entrypoint)
    except Problem as exc:
        report = {"ok": False, "error": exc.detail}
    except (OSError, psutil.Error):
        report = {"ok": False, "error": Problem("windows_error", "Windows operation failed").detail}
    print(json.dumps(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
