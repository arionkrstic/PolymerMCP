"""Synthetic probes only; the installed CLI is exercised separately by the harness."""

import json
import os
import sys
import time
from pathlib import Path

import psutil
import pytest

from polymermcp import updater, windows
from polymermcp.domain import Problem

NATIVE = pytest.mark.skipif(sys.platform != "win32", reason="requires native Windows")
SRC = Path(__file__).resolve().parents[1] / "src"
DEMO = {
    "matched": True,
    "evidence": "synthetic",
    "original_job": "job_first",
    "refit_job": "job_second",
    "r1": 0.75,
    "r2": 1.25,
}


@pytest.fixture
def work(tmp_path):
    path = tmp_path / "μ synthetic lab"
    path.mkdir()
    return path


def test_workflow_contract_and_crlf(work, monkeypatch):
    exe = work / "polymermcp.exe"
    calls = []

    def invoke(command, cwd, **kwargs):
        assert cwd == work
        calls.append(command)
        if "serve" in command:
            assert kwargs["serve"]
            return b""
        reply: dict = {"ok": True}
        if "demo" in command:
            reply = DEMO
        if "replay" in command:
            reply = {"result": {"matched": True}}
        return (json.dumps(reply) + "\r\n").encode() if "--json" in command else b"not JSON"

    monkeypatch.setattr(windows, "_run", invoke)
    windows._workflow(exe, work)
    cli = [str(exe)]
    module = [sys.executable, "-m", "polymermcp"]
    project, backup, restored = (
        str(work / name) for name in ("project Δ", "backup Δ", "restored Δ")
    )
    assert calls == [
        [*cli, "doctor", "--json"],
        [*module, "doctor", "--json"],
        [*cli, "init", "--project", project],
        [*cli, "demo", "--offline", "--project", project, "--json"],
        [*cli, "replay", "job_first", "--project", project, "--json"],
        [*cli, "serve", "--project", project],
        [*cli, "backup", backup, "--project", project],
        [*cli, "restore", backup, "--project", restored],
        [*module, "replay", "job_first", "--project", restored, "--json"],
    ]


@pytest.mark.parametrize(
    "verb,reply",
    [
        ("doctor", b"not JSON"),
        ("doctor", b"[]"),
        ("doctor", b'{"ok":1}'),
        ("doctor", b'{"ok":false}'),
        ("demo", json.dumps(DEMO | {"evidence": "measured"}).encode()),
        ("demo", json.dumps(DEMO | {"matched": 1}).encode()),
        ("demo", json.dumps(DEMO | {"refit_job": ""}).encode()),
        ("demo", json.dumps(DEMO | {"r1": float("nan")}).encode()),
        ("demo", json.dumps(DEMO | {"r2": 10**400}).encode()),
        ("replay", b'{"matched":true}'),
        ("replay", b'{"result":{"matched":false}}'),
    ],
)
def test_bad_output_fails_closed(work, monkeypatch, verb, reply):
    def invoke(command, cwd, **kwargs):
        if verb in command:
            return reply
        return json.dumps(DEMO if "demo" in command else {"ok": True}).encode()

    monkeypatch.setattr(windows, "_run", invoke)
    with pytest.raises(Problem, match=verb):
        windows._workflow(work / "polymermcp.exe", work)


def test_crlf_csv_with_utf8_bom(work):
    from polymermcp.ingestion import parse_csv

    csv = work / "synthetic Δ.csv"
    text = "run_id,group,m1_id,m2_id,conditions,f0,X,F,dF\nrun1,g,A,B,20 °C,0.5,0.1,0.4,\n"
    csv.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
    assert parse_csv(csv.read_bytes(), "iupac_v1") == parse_csv(text.encode(), "iupac_v1")


@NATIVE
def test_isolated_workdir_removed_without_touching_siblings(work, monkeypatch):
    sentinel = work / "keep"
    sentinel.touch()
    exe = work / "polymermcp.exe"

    def probe(entrypoint, scratch):
        assert entrypoint == exe and scratch.parent == work
        assert " " in scratch.name and not scratch.name.isascii()
        (scratch / "generated").touch()

    monkeypatch.setattr(windows, "_workflow", probe)
    assert windows.run(workdir=work, entrypoint=exe) == {
        "ok": True,
        "unicode_spaced_entrypoint": True,
    }
    assert list(work.iterdir()) == [sentinel]
    with pytest.raises(Problem, match="absolute"):
        windows.run(workdir=work, entrypoint=Path("polymermcp.exe"))


@NATIVE
def test_child_environment_and_native_arguments(work, monkeypatch):
    monkeypatch.setenv("UNRELATED_SETTING", "not inherited")
    script = """import json, os, sys
print(json.dumps([os.getcwd(), sys.argv[1], os.environ['PATH'], os.environ['USERPROFILE'],
    os.environ['TMP'], os.environ['OPENBLAS_NUM_THREADS'], os.environ['POLYMERMCP_OFFLINE'],
    'UNRELATED_SETTING' in os.environ, 'PYTHONPATH' in os.environ], ensure_ascii=False))"""
    output = windows._run([sys.executable, "-c", script, "試験 & μ"], work)
    assert json.loads(output) == [
        str(work),
        "試験 & μ",
        str(Path(os.environ["SYSTEMROOT"]) / "System32"),
        str(work),
        str(work),
        "1",
        "1",
        False,
        False,
    ]


@NATIVE
def test_missing_and_failed_executables(work, capsys):
    absent = work / "polymermcp.exe"
    assert windows.main(["--entrypoint", str(absent), "--workdir", str(work)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["error"]["code"] == "missing_executable"
    assert not list(work.iterdir())
    with pytest.raises(Problem) as failed:
        windows._run([sys.executable, "-c", "raise SystemExit(9)"], work)
    assert failed.value.detail["code"] == "command_failed"


@NATIVE
def test_real_stdio_server_with_crlf_and_eof(work):
    # Only discovery; no CLI, service or job is needed for this SDK exchange.
    script = (
        f"import sys; sys.path.insert(0, {str(SRC)!r}); "
        "from pathlib import Path; from polymermcp.server import serve; serve(Path.cwd())"
    )
    windows._run([sys.executable, "-c", script], work, serve=True)
    with pytest.raises(Problem):
        windows._run([sys.executable, "-c", "print('{}')"], work, serve=True)


def assert_worker_gone(pid_file):
    # Windows can still expose a terminated PID briefly after job accounting reaches zero.
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 2
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not psutil.pid_exists(pid)


@NATIVE
def test_timeout_reaps_grandchild_even_with_inherited_pipes(work):
    script = """import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
Path('child.pid').write_text(str(child.pid))
time.sleep(30)
"""
    with pytest.raises(Problem) as caught:
        windows._run([sys.executable, "-c", script], work, timeout=2)
    assert caught.value.detail["code"] == "timeout"
    assert_worker_gone(work / "child.pid")


@NATIVE
def test_zero_exit_with_detached_worker_is_not_success(work):
    script = """import subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
Path('worker.pid').write_text(str(child.pid))
"""
    with pytest.raises(Problem) as caught:
        windows._run([sys.executable, "-c", script], work, timeout=5)
    assert caught.value.detail["code"] == "leaked_process"
    assert_worker_gone(work / "worker.pid")


@NATIVE
def test_native_pointer_lock_and_retry(work):
    windows._pointer_check(work)


@pytest.mark.parametrize("fault", ["missing_gh", "smoke", pytest.param("locked", marks=NATIVE)])
def test_upgrade_failure_keeps_current_and_previous(work, monkeypatch, fault):
    root = work / "managed install"
    monkeypatch.setenv(updater.ROOT_VAR, str(root))
    monkeypatch.delenv("POLYMERMCP_OFFLINE", raising=False)
    monkeypatch.setattr(updater, "_download", lambda *a: pytest.fail("network"))
    monkeypatch.setattr(updater, "_discover", lambda work, version, channel: version)
    monkeypatch.setattr(updater, "_fetch", lambda *a: [])
    monkeypatch.setattr(updater, "_install", lambda env, *_: (env / "synthetic").write_bytes(b"ok"))
    monkeypatch.setattr(updater, "_smoke", lambda *a: None)
    updater.bootstrap(root=root, version="1.0.0")
    updater.update(version="2.0.0")
    pointer = root / "state.json"
    before = pointer.read_bytes()
    versions = set((root / "versions").iterdir())
    assert len(versions) == 2
    if fault == "missing_gh":
        monkeypatch.setattr(updater.shutil, "which", lambda name: None)
        monkeypatch.setattr(updater, "_fetch", lambda path, tag: updater._verify(path, tag))
        with pytest.raises(Problem) as caught:
            updater.update(version="3.0.0")
        assert caught.value.detail["code"] == "provenance"
    elif fault == "smoke":

        def reject(*args):
            raise Problem("smoke_failed", "Synthetic candidate failed")

        monkeypatch.setattr(updater, "_smoke", reject)
        with pytest.raises(Problem, match="Synthetic candidate"):
            updater.update(version="3.0.0")
    else:
        with pointer.open("rb"), pytest.raises(Problem) as caught:
            updater.update(version="3.0.0")
        assert caught.value.detail["code"] == "update_failed"
        assert isinstance(caught.value.__cause__, PermissionError)
        assert Path(caught.value.__cause__.filename2) == pointer
    assert pointer.read_bytes() == before
    assert not list(root.glob("*.tmp"))
    assert set((root / "versions").iterdir()) == versions
    for ref in ("current", "previous"):
        updater._validated(root, json.loads(before)[ref])
    assert not list((root / "busy").iterdir())
