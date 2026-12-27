"""Release boundaries tested through the same CLI entrypoints as users."""

import json
import subprocess
import sys

import pytest

from polymermcp import cli, service, updater
from polymermcp.domain import Problem


def test_prerelease_alias(monkeypatch):
    monkeypatch.setattr(updater, "update", lambda **kw: kw)
    args = vars(
        cli.parser().parse_args(["update", "--channel", "prerelease", "--version", "0.2.0-rc.1"])
    )
    op = args.pop("command")
    resolved = cli.dispatch(None, op, args)
    updater._request(resolved["version"], resolved["channel"])


def test_replay_when_only_packaging_changed():
    method = service.pin()
    assert len(method["implementation"]) == 64
    service.check_pin({"method": {**method, "version": "0.0.1"}})
    for name in ("implementation", "solver", "estimator", "dependencies"):
        with pytest.raises(Problem, match="Restore"):
            service.check_pin({"method": {**method, name: None}})


def test_no_space(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(updater.shutil, "disk_usage", lambda location: SimpleNamespace(free=1))
    monkeypatch.setattr(updater, "_discover", lambda *args: "1.0.1")
    monkeypatch.setattr(updater, "_fetch", lambda *args: pytest.fail("download started"))
    with pytest.raises(Problem, match="disk"):
        updater._upgrade(tmp_path, None, False, False, None, "stable")


def test_doctor_checks_protocol(tmp_path):
    data = subprocess.check_output(
        [sys.executable, "-I", "-B", "-m", "polymermcp", "doctor", "--mcp", "--json"],
        cwd=tmp_path,
        timeout=60,
    )
    assert json.loads(data)["mcp_initialized"] is True
