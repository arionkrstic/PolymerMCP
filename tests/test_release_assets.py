"""Check release packaging and consumption without contacting any publisher."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from polymermcp import updater as u
from polymermcp.domain import Problem


def wheel(root, name):
    path = root / (name + "-1.0.0-py3-none-any.whl")
    with ZipFile(path, "w") as z:
        z.writestr(
            f"{name}-1.0.0.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0.0\n",
        )
    return path


@pytest.fixture
def assets(tmp_path, monkeypatch):
    from polymermcp.release import build_assets

    root = tmp_path / "build"
    root.mkdir()
    deps = root / "deps"
    deps.mkdir()
    dep = wheel(deps, "example")
    application = wheel(root, "polymermcp")
    release = root / "out"
    release.mkdir()
    url = "https://files.pythonhosted.org/packages/aa/bb/" + "c" * 60 + "/" + dep.name
    record = {
        "url": url,
        "hash": "sha256:" + hashlib.sha256(dep.read_bytes()).hexdigest(),
        "size": dep.stat().st_size,
    }
    lock = {"package": [{"wheels": [record]}]}
    build_assets(release, application, deps, lock, "1.0.0")
    log = []

    def fetch(source, dest, limit):
        log.append(source)
        blob = (dep if source == url else release / dest.name).read_bytes()
        assert len(blob) <= limit
        dest.write_bytes(blob)

    monkeypatch.setattr(u, "_download", fetch)
    monkeypatch.setattr(u, "_verify", lambda path, tag: log.append("verified " + path.suffix))
    return release, dep, application, lock, log


def test_authenticate_before_fetching_third_party_files(tmp_path, assets):
    release, dep, application, lock, log = assets
    with ZipFile(release / (u.STEM + ".zip")) as bundle:
        assert set(bundle.namelist()) == {application.name, "dependencies.json"}
    files = u._fetch(tmp_path, "1.0.0")
    assert {f.read_bytes() for f in files} == {dep.read_bytes(), application.read_bytes()}
    assert log[1::2] == ["verified .json", "verified .zip"]
    assert log[-1] == lock["package"][0]["wheels"][0]["url"]


def test_modified_dependency_not_installed(tmp_path, assets):
    _release, dep, _app, _lock, _log = assets
    dep.write_bytes(b"x" * dep.stat().st_size)
    with pytest.raises(Problem, match="integrity"):
        u._fetch(tmp_path, "1.0.0")


def test_packaging_requires_locked_bytes(tmp_path, assets):
    from polymermcp.release import build_assets

    _, dep, app, lock, _ = assets
    dep.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        build_assets(tmp_path, app, dep.parent, lock, "1.0.0")
    assert not list(tmp_path.glob("*.zip"))


@pytest.mark.parametrize(
    "bad",
    [
        "https://example.org/a.whl",
        "file:///d.whl",
        "https://files.pythonhosted.org/packages/aa/bb/" + "c" * 60 + "/../x.whl",
    ],
)
def test_unrecognized_deps_never_contact_network(tmp_path, assets, bad):
    _, _, app, lock, log = assets
    entry = lock["package"][0]["wheels"][0]
    bundle = tmp_path / "test.zip"
    with ZipFile(bundle, "w") as z:
        z.write(app, app.name)
        z.writestr("dependencies.json", json.dumps([entry, dict(entry, url=bad)]))
    with pytest.raises(Problem):
        u._wheels(bundle, "1.0.0")
    assert log == []
