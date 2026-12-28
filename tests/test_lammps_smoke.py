"""Exercise the optional engine through the CLI and synthetic API responses."""

import json
import math
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "lammps_smoke.py"


def cli(*args):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )


def test_installed_engine_or_explicit_unavailable():
    probe = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import importlib.util; print(importlib.util.find_spec('lammps') is not None)",
        ]
    )
    result = cli()
    assert result.stdout, result.stderr
    report = json.loads(result.stdout)
    if probe.strip() == b"False":
        assert result.returncode != 0
        assert report["status"] == "unavailable"
        assert "total_energy" not in report
    else:
        assert result.returncode == 0, report
        assert report["status"] == "ok"
        assert report["steps"] == 10 and report["atoms"] == 256
        assert report["density"] == pytest.approx(0.8, rel=1e-12)
        assert math.isfinite(report["total_energy"])


@pytest.mark.parametrize("args", [("-in", "input.lmp"), ("--worker",), ("run 1000000",)])
def test_no_caller_inputs(args):
    result = cli(*args)
    assert result.returncode != 0
    assert "usage:" in result.stderr
    assert not result.stdout


def test_unloadable_native_library(monkeypatch, capsys):
    api = Mock()
    api.lammps.side_effect = OSError("synthetic loader error")
    monkeypatch.setitem(sys.modules, "lammps", api)
    run_path(str(SCRIPT))["_worker"]()
    assert json.loads(capsys.readouterr().out) == {"status": "unavailable"}


def test_fixed_serial_lj_commands_and_cleanup(monkeypatch, capsys):
    api = Mock()
    monkeypatch.setitem(sys.modules, "lammps", api)
    engine = api.lammps.return_value
    thermo = {"step": 10.0, "atoms": 256.0, "density": 0.8, "etotal": -42.5}
    engine.get_thermo.side_effect = thermo.__getitem__
    worker = run_path(str(SCRIPT))["_worker"]
    worker()
    assert json.loads(capsys.readouterr().out)["total_energy"] == -42.5
    api.lammps.assert_called_once_with(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    commands = [call.args[0] for call in engine.command.call_args_list]
    assert commands.index("processors 1 1 1") < commands.index("create_box 1 cell")
    assert "units lj" in commands and "pair_style lj/cut 2.5" in commands
    assert [cmd for cmd in commands if cmd.startswith("run ")] == ["run 10"]
    engine.file.assert_not_called()
    engine.close.assert_called_once_with()

    engine.command.side_effect = RuntimeError("synthetic failure")
    with pytest.raises(RuntimeError):
        worker()
    assert engine.close.call_count == 2


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"steps": 9.9},
        {"atoms": 0},
        {"density": float("nan")},
        {"density": 0.0},
        {"total_energy": float("inf")},
        {"total_energy": True},
    ],
)
def test_child_boundary(monkeypatch, capsys, change):
    data = {"steps": 10.0, "atoms": 256.0, "density": 0.8, "total_energy": -42.5} | change
    child = Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(data).encode()))
    monkeypatch.setenv("LAMMPS_PLUGIN_PATH", "ignored")
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    monkeypatch.setattr(subprocess, "run", child)
    code = run_path(str(SCRIPT))["main"]()
    options = child.call_args.kwargs
    assert "-I" in child.call_args.args[0]
    assert 0 < options["timeout"] <= 30
    assert options["check"] is True
    assert options["stdin"] == subprocess.DEVNULL
    assert options["env"]["OMP_NUM_THREADS"] == "1"
    assert "LAMMPS_PLUGIN_PATH" not in options["env"]
    assert "PYTHONPATH" not in options["env"]
    assert not Path(options["cwd"]).exists()
    report = json.loads(capsys.readouterr().out)
    if change:
        assert code != 0 and report["status"] == "failed"
        assert "total_energy" not in report
    else:
        assert code == 0 and report["status"] == "ok"
        assert report["total_energy"] == -42.5


@pytest.mark.parametrize(
    "outcome",
    [
        subprocess.TimeoutExpired([], 30),
        subprocess.CalledProcessError(-1, []),
        subprocess.CompletedProcess([], 0, b"{}"),
        subprocess.CompletedProcess([], 0, b"not JSON"),
    ],
)
def test_child_failure(monkeypatch, capsys, outcome):
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=[outcome]))
    assert run_path(str(SCRIPT))["main"]() != 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "failed"
    if isinstance(outcome, subprocess.TimeoutExpired):
        assert "timeout" in report["reason"]
    elif isinstance(outcome, subprocess.CalledProcessError):
        assert report["engine_exit"] == -1
    elif outcome.stdout == b"{}":
        assert report["reason"] == "Unexpected LJ thermodynamics"
    else:
        assert report["reason"] == "Invalid engine response"
    assert "not JSON" not in str(report)


def test_linux_uses_only_environment_mpi(tmp_path, monkeypatch):
    env = run_path(str(SCRIPT))["_environment"]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setenv("LD_LIBRARY_PATH", "unrelated")
    assert "LD_LIBRARY_PATH" not in env(str(tmp_path))
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libmpi.so.12").touch()
    assert env(str(tmp_path))["LD_LIBRARY_PATH"] == str(lib)
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    assert "LD_LIBRARY_PATH" not in env(str(tmp_path))
