"""Run the stable launcher against two synthetic, pip-free Python environments."""

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest
from filelock import FileLock, Timeout

from polymermcp import updater as u

# Record every import outside the fingerprinted trees, including any corrupt launch.
CLI = """
import json, os, sys
from pathlib import Path

env = Path(sys.prefix)
root = env.parents[1]
args = sys.argv[1:]
with (root / "calls").open("a") as log:
    print(env.name, *args, file=log)

def main():
    if args == ["--version"]:
        print("PolymerMCP", (env / "version").read_text())
    elif args == ["doctor", "--mcp", "--json"]:
        print(json.dumps({"ok": True, "mcp_initialized": not (root / "sick").exists()}))
    elif args == ["demo", "--offline", "--json"]:
        if (root / "mutate").exists():
            (env / "modified").touch()
        print(json.dumps({"ok": True, "matched": True}))
    else:
        marker = os.environ["POLYMERMCP_SWITCH_OWNER"]
        assert (root / "busy" / marker).is_file()
        assert "POLYMERMCP_HANDOFF" not in os.environ
        print(json.dumps([os.environ["POLYMERMCP_INSTALL_ROOT"], args]))
        return 17
"""


@pytest.fixture
def managed(tmp_path):
    root = tmp_path / "managed install"
    (root / "busy").mkdir(parents=True)
    (root / "launcher.py").write_bytes(u.LAUNCHER)

    def release(version):
        ref = {"id": version[0] * 32, "version": version}
        env = u._environment(root, ref)
        venv.EnvBuilder(symlinks=False).create(env)
        lib = "Lib" if os.name == "nt" else "lib/python3.12"
        package = env / lib / "site-packages" / "polymermcp"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "cli.py").write_text(CLI, encoding="utf-8")
        (env / "version").write_text(version)
        return {**ref, "digest": u._tree(env)}

    state = {"schema": 1, "repo": u.REPO, "current": release("2.0.0"), "previous": release("1.0.0")}
    u._commit(root, state)
    return root


def launch(root, *args):
    # As in test_updater, load the checkout controller without installing it.
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(Path(u.__file__).resolve().parents[1]),
        POLYMERMCP_INSTALL_ROOT=str(root.parent / "not the launch root"),
        POLYMERMCP_SWITCH_OWNER="process-other",
        POLYMERMCP_HANDOFF="job-other",
        POLYMERMCP_OFFLINE="1",
    )
    return subprocess.run(
        [sys.executable, "-P", "-s", "-B", root / "launcher.py", *args],
        cwd=root.parent,
        check=False,
        env=env,
        capture_output=True,
        timeout=60,
    )


def assert_error(result, code):
    assert result.returncode == 2 and not result.stdout
    assert b"Traceback" not in result.stderr
    detail = json.loads(result.stderr)
    assert set(detail) == {"code", "message", "fields", "retryable"}
    assert detail["code"] == code
    return detail


def test_healthy_rollback_still_forwards_to_current(managed):
    args = ["--project", "study space", "--json", "rollback"]
    result = launch(managed, *args)
    assert result.returncode == 17, result.stderr
    assert json.loads(result.stdout) == [str(managed), args]
    assert not list((managed / "busy").iterdir())
    assert u._state(managed)["current"]["version"] == "2.0.0"


def test_launcher_lock_error_is_cli_json(managed):
    with FileLock(managed / "update.lock"):
        detail = assert_error(launch(managed, "update", "--check", "--json"), "busy")
    assert detail["retryable"] is True
    assert not (managed / "calls").exists()


@pytest.fixture
def damaged(managed):
    (u._environment(managed, u._state(managed)["current"]) / "version").unlink()
    return managed


def test_controller_recovers_without_running_current(damaged):
    before = u._state(damaged)
    result = launch(damaged, "--json", "--project=study space", "rollback")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["status"] == "rolled_back" and data["current"] == "1.0.0"
    assert data["launcher"] == str(damaged / "launcher.py")
    assert u._state(damaged) == {
        **before,
        "current": before["previous"],
        "previous": before["current"],
    }
    assert (damaged / "calls").read_text().splitlines() == [
        before["previous"]["id"] + " " + args
        for args in ("--version", "doctor --mcp --json", "demo --offline --json")
    ]
    assert not list((damaged / "busy").iterdir())


def test_recovery_holds_lock_through_smoke_and_commit(damaged, monkeypatch):
    smoke, commit = u._smoke, u._commit

    def locked(fn):
        def checked(*args):
            with pytest.raises(Timeout), FileLock(damaged / "update.lock", timeout=0):
                pytest.fail("recovery released the lock")
            return fn(*args)

        return checked

    monkeypatch.setattr(u, "_smoke", locked(smoke))
    monkeypatch.setattr(u, "_commit", locked(commit))
    assert u._launch(damaged, ["rollback", "--json"]) == 0
    assert u._state(damaged)["current"]["version"] == "1.0.0"


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("process-other", "busy"),
        ("job-other", "busy"),
        ("absent", "no_rollback"),
        ("changed", "integrity"),
        ("sick", "smoke_failed"),
        ("mutate", "integrity"),
        ("wrong_repo", "invalid_release"),
        ("launcher", "invalid_release"),
    ],
)
def test_recovery_refuses_unsafe_switch(damaged, fault, code):
    state = u._state(damaged)
    if fault.endswith("-other"):
        (damaged / "busy" / fault).touch()
    elif fault == "absent":
        u._commit(damaged, {**state, "previous": None})
    elif fault == "changed":
        (u._environment(damaged, state["previous"]) / "version").unlink()
    elif fault == "wrong_repo":
        u._commit(damaged, {**state, "repo": "other/repo"})
    elif fault == "launcher":
        (damaged / "launcher.py").write_bytes(u.LAUNCHER + b"# changed\n")
    else:
        (damaged / fault).touch()
    before = (damaged / "state.json").read_bytes()
    assert_error(launch(damaged, "rollback", "--json"), code)
    assert (damaged / "state.json").read_bytes() == before
    if fault not in ("sick", "mutate"):
        assert not (damaged / "calls").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["rollback", "--check"],
        ["rollback", "extra"],
        ["--human", "rollback"],
        ["--project", "rollback", "serve"],
        ["update", "--check"],
    ],
)
def test_corruption_never_bypasses_arguments(damaged, args):
    before = (damaged / "state.json").read_bytes()
    result = launch(damaged, *args, "--json")
    assert result.returncode == 2 and not result.stdout
    assert json.loads(result.stderr)["code"] in {"integrity", "invalid_input"}
    assert (damaged / "state.json").read_bytes() == before
    assert not (damaged / "calls").exists()
