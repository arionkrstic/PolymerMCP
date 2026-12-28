"""Exercise the acceptance checks without a network or launcher."""

import pytest

from benchmarks.public_upgrade import environment, exercise


def test_anonymous(tmp_path, monkeypatch):
    for var in ("GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH", "GH_CONFIG_DIR"):
        monkeypatch.setenv(var, "not-for-child")
    env = environment(tmp_path)
    assert env["GH_CONFIG_DIR"] == str(tmp_path / "gh")
    assert not {"GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH"} & env.keys()


@pytest.mark.parametrize("fault", ["replay", "switch", "launcher", "discovery", None])
def test_checks(tmp_path, fault):
    launcher = tmp_path / "launcher.py"
    launcher.write_bytes(b"fixed")
    version = "0.1.0rc1"
    replays = []

    def cli(*args):
        nonlocal version
        if args[0] == "doctor":
            assert "--mcp" in args
            return {"version": version}
        if args[0] == "demo":
            return {"matched": True, "original_job": "a", "refit_job": "b"}
        if args[0] == "replay":
            replays.append((version, args[1]))
            return {
                "result": {
                    "matched": not (fault == "replay" and args[1] == "b" and version == "0.1.0")
                }
            }
        if args[0] == "update":
            if "--check" in args or "--dry-run" in args:
                return {
                    "status": "available" if "--check" in args else "verified",
                    "target": "0.2.0" if fault == "discovery" else "0.1.0",
                }
            if fault != "switch":
                version = "0.1.0"
            return {"current": "0.1.0"}
        assert args[0] == "rollback"
        version = "0.1.0rc1"
        if fault == "launcher":
            launcher.write_bytes(b"changed")
        return {"current": "0.1.0-rc.1"}

    if fault:
        with pytest.raises(RuntimeError):
            exercise(cli, launcher)
    else:
        exercise(cli, launcher)
        assert replays == [(v, j) for v in ("0.1.0rc1", "0.1.0", "0.1.0rc1") for j in ("a", "b")]
