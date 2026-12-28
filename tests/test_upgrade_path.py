"""Offline rehearsal with synthetic wheel metadata, no installs or real publisher."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from benchmarks import upgrade
from polymermcp import updater as u
from polymermcp.domain import Problem


def wheel(directory, name, version):
    path = directory / f"{name}-{version}-py3-none-any.whl"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            f"{name}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )
    return path


@pytest.fixture
def fixture_build(tmp_path, monkeypatch):
    source = tmp_path / "source"
    package = source / "src/polymermcp"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "0.0.0"')
    (source / "pyproject.toml").write_text('[project]\nversion = "0.0.0"')
    for name in ("README.md", "LICENSE"):
        (source / name).touch()
    deps = tmp_path / "deps"
    deps.mkdir()
    dep = wheel(deps, "example", "1.0.0")
    url = "https://files.pythonhosted.org/packages/aa/bb/" + "c" * 60 + "/" + dep.name
    digest = "sha256:" + u._digest(dep)
    size = dep.stat().st_size
    (source / "uv.lock").write_text(
        f'[[package]]\n[[package.wheels]]\nurl = "{url}"\nhash = "{digest}"\nsize = {size}\n'
    )

    def hatch(command, *, cwd, check):
        assert "hatchling" in command and check
        (cwd / "dist").mkdir()
        wheel(cwd / "dist", "polymermcp", cwd.name[1:])

    monkeypatch.setattr(upgrade, "SOURCE", source)
    monkeypatch.setattr(upgrade.subprocess, "run", hatch)
    return dep, {"url": url, "hash": digest, "size": size}


def test_fixture_uses_release_bundle(tmp_path, fixture_build):
    dep, record = fixture_build
    manifest, bundle = upgrade.build(tmp_path, dep.parent, "0.0.1")
    assert json.loads(manifest.read_bytes())["sha256"] == u._digest(bundle)
    with ZipFile(bundle) as archive:
        assert set(archive.namelist()) == {"polymermcp-0.0.1-py3-none-any.whl", "dependencies.json"}
        assert json.loads(archive.read("dependencies.json")) == [record]


def test_fixture_rejects_unlocked_wheel(tmp_path, fixture_build):
    dep, _ = fixture_build
    dep.write_bytes(b"x" * dep.stat().st_size)
    with pytest.raises(ValueError, match="uv.lock"):
        upgrade.build(tmp_path, dep.parent, "0.0.1")


def test_offline_switch_and_rollback(tmp_path, fixture_build, monkeypatch, capsys):
    dep, record = fixture_build
    root = tmp_path / "managed"
    installed, failures, replays = [], [], []
    update = u.update

    def observe_update(**kwargs):
        before = (root / "state.json").read_bytes()
        try:
            return update(**kwargs)
        except Problem as exc:
            failures.append(exc.detail["code"])
            assert (root / "state.json").read_bytes() == before
            assert u._state(root)["current"]["version"] == "0.0.1"
            raise

    def install(env, wheels, work):
        app, downloaded = wheels
        assert downloaded == work / dep.name and downloaded.read_bytes() == dep.read_bytes()
        installed.append(app.name)

    def cli(command, **kwargs):
        launcher, action, *args = command[3:]
        assert launcher == str(root / "launcher.py") and args[-1] == "--json"
        version = u._state(root)["current"]["version"]
        if action == "rollback":
            return json.dumps(u.rollback()).encode()
        if action == "replay":
            replays.append((version, args[0]))
        return json.dumps(
            {
                "version": version,
                "matched": True,
                "original_job": "old",
                "refit_job": "refit",
                "result": {"matched": True, "table_id": "table", "job_id": "new"},
            }
        ).encode()

    monkeypatch.delenv("POLYMERMCP_OFFLINE", raising=False)
    monkeypatch.setattr(u.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    monkeypatch.setattr(u, "_download", lambda *args: pytest.fail("unexpected network"))
    monkeypatch.setattr(u, "_verify", lambda *args: pytest.fail("unexpected gh"))
    monkeypatch.setattr(u, "update", observe_update)
    monkeypatch.setattr(u, "_install", install)
    monkeypatch.setattr(u, "_smoke", lambda *args: None)
    monkeypatch.setattr(upgrade.subprocess, "check_output", cli)
    upgrade.exercise(tmp_path, dep.parent)

    assert failures == ["provenance", "provenance", "integrity", "integrity"]
    assert installed == [f"polymermcp-{v}-py3-none-any.whl" for v in ("0.0.1", "0.0.2")]
    assert "sha256:" + u._digest(dep) == record["hash"]
    assert replays == [("0.0.2", "old"), ("0.0.1", "refit"), ("0.0.1", "new")]
    report = json.loads(capsys.readouterr().out)
    assert report["fixture_only"] is True and report["verification"] == "simulated"
    assert report["versions"] == ["0.0.1", "0.0.2", "0.0.1"]
    assert report["same_launcher"] is True and report["replays"] == 3
