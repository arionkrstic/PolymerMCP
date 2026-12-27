"""Only synthetic releases. No network, credentials, real gh or user installs."""

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from filelock import FileLock

from polymermcp import updater as u
from polymermcp.domain import Problem

REAL_VERIFY = u._verify


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "managed install"
    monkeypatch.setenv("POLYMERMCP_INSTALL_ROOT", str(root))
    monkeypatch.delenv("POLYMERMCP_OFFLINE", raising=False)
    monkeypatch.setattr(u, "_download", lambda *a: pytest.fail("unexpected network"))
    monkeypatch.setattr(u, "_verify", lambda *a: pytest.fail("unexpected gh"))
    return root


def release(version):
    return {
        "tag_name": f"v{version}",
        "prerelease": "-" in version,
        "draft": False,
        "assets": [{"name": u.STEM + ext} for ext in (".json", ".zip")],
    }


def wheelhouse(version, broken=False):
    # This tiny CLI is the only payload executed in integration tests.
    cli = f'''import json, sys, os
from pathlib import Path
def main():
    if sys.argv[1] == "--version":
        print("polymermcp {version}")
    elif sys.argv[1] == "serve":
        print("ready", flush=True)
        sys.stdin.readline()
    elif sys.argv[1] == "init":
        Path(sys.argv[3], "started").write_text("{version}")
    else:
        assert not os.environ.get("PYTHONPATH")
        assert "--json" in sys.argv
        print(json.dumps({{"ok": {not broken}, "mcp_initialized": True, "matched": True, "version": "{version}"}}))
'''
    wheel = io.BytesIO()
    with ZipFile(wheel, "w") as archive:
        prefix = f"polymermcp-{version}.dist-info/"
        archive.writestr("polymermcp/__init__.py", "")
        archive.writestr("polymermcp/cli.py", cli)
        if version == "1.0.0":
            archive.writestr("only_old.py", "")
        archive.writestr(
            prefix + "METADATA", f"Metadata-Version: 2.1\nName: polymermcp\nVersion: {version}\n"
        )
        archive.writestr(
            prefix + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(prefix + "RECORD", "")
    bundle = io.BytesIO()
    with ZipFile(bundle, "w") as archive:
        archive.writestr(f"polymermcp-{version}-py3-none-any.whl", wheel.getvalue())
    return bundle.getvalue()


@pytest.fixture
def publisher(monkeypatch):
    """Test-only trust boundary: stand in for GitHub and gh with exact approved bytes."""
    files, approved, events, releases = {}, {}, [], []

    def publish(version, *, broken=False, bundle=None, **fields):
        releases.append(release(version))
        if bundle is None:
            bundle = wheelhouse(version, broken)
        manifest = {
            "schema": 1,
            "version": version,
            "platform": u.PLATFORM,
            "python": ">=3.12,<3.13",
            "size": len(bundle),
            "sha256": hashlib.sha256(bundle).hexdigest(),
        } | fields
        for ext, content in ((".json", json.dumps(manifest).encode()), (".zip", bundle)):
            key = (f"v{version}", u.STEM + ext)
            files[key] = approved[key] = content

    def download(url, path, limit):
        events.append(url)
        if (
            url
            == "https://api.github.com/repos/arionkrstic/PolymerMCP/releases?per_page=100&page=1"
        ):
            content = json.dumps(releases).encode()
        else:
            assert url.startswith("https://github.com/arionkrstic/PolymerMCP/releases/download/")
            content = files[tuple(url.rsplit("/", 2)[1:])]
        assert len(content) <= limit
        path.write_bytes(content)

    def verify(path, tag):
        events.append((tag, path.name))
        if path.read_bytes() != approved.get((tag, path.name)):
            raise Problem("provenance", "fixture rejected unsigned bytes")

    monkeypatch.setattr(u, "_download", download)
    monkeypatch.setattr(u, "_verify", verify)
    return publish, files, approved, events


def test_unmanaged_offline_and_nonempty_are_not_adopted(isolated):
    with pytest.raises(Problem, match="managed"):
        u.update()
    with pytest.raises(Problem):
        u.rollback()
    with pytest.raises(Problem):
        u.bootstrap(root=isolated, offline=True)
    assert not isolated.exists()
    isolated.mkdir()
    (isolated / "mine").write_text("keep")
    with pytest.raises(Problem):
        u.bootstrap(root=isolated)
    assert [p.name for p in isolated.iterdir()] == ["mine"]


def test_selection():
    rows = [
        release(v) for v in ("1.9.0", "1.10.0", "2.0.0-rc.11", "2.0.0-rc.2", "01.2.3", "../bad")
    ]
    rows += [release("3.0.0") | {"draft": True}, release("4.0.0") | {"prerelease": True}]
    assert u._select(rows, None, "stable") == "1.10.0"
    assert u._select(rows, None, "preview") == "2.0.0-rc.11"
    assert u._select(rows, "1.9.0", "stable") == "1.9.0"
    for version, channel in [
        ("2.0.0-rc.2", "stable"),
        ("2.0.0", "stable"),
        (None, "edge"),
        ("../bad", "preview"),
    ]:
        with pytest.raises(Problem):
            u._select(rows, version, channel)
    with pytest.raises(Problem):
        u._select([release("1.0.0") | {"assets": []}], None, "stable")


def test_real_verifier_arguments(tmp_path, monkeypatch):
    # Exercise the original verifier with a fake subprocess, never invoke a real gh.
    calls = []
    monkeypatch.setattr(u.shutil, "which", lambda *a, **kw: str(tmp_path / "gh.exe"))

    monkeypatch.setattr(u, "_download", lambda url, path, size: path.write_bytes(b"test"))

    def fail(args, **kw):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(Problem):
        REAL_VERIFY(tmp_path / "artifact", "v1.0.0")
    (args,) = calls
    workflow = "arionkrstic/PolymerMCP/.github/workflows/release.yml"
    assert args[1:3] == ["attestation", "verify"]
    # gh permits exactly one identity selector. Pin the full workflow URI and tag.
    assert "--deny-self-hosted-runners" in args
    assert not {"--signer-workflow", "--signer-repo", "--cert-identity-regex"}.intersection(args)
    for key, value in {
        "--repo": "arionkrstic/PolymerMCP",
        "--bundle": str(tmp_path / "provenance.json"),
        "--cert-oidc-issuer": "https://token.actions.githubusercontent.com",
        "--predicate-type": "https://slsa.dev/provenance/v1",
        "--source-ref": "refs/tags/v1.0.0",
        "--cert-identity": f"https://github.com/{workflow}@refs/tags/v1.0.0",
    }.items():
        assert args[args.index(key) + 1] == value


def test_reject_ambiguous_manifest(isolated, publisher):
    publish, files, approved, _ = publisher
    publish("1.0.0")
    key = ("v1.0.0", u.STEM + ".json")
    approved[key] = files[key] = b'{"schema":2,' + files[key][1:]
    with pytest.raises(Problem):
        u.bootstrap(root=isolated)


@pytest.mark.parametrize("name", ["install.py", "../escape.whl", "C:/bad.whl", "folder/wheel.whl"])
def test_no_scripts_or_paths(tmp_path, name):
    bundle = tmp_path / "wheels.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr(name, b"not a wheel")
    with pytest.raises(Problem, match="flat wheelhouse"):
        u._wheels(bundle, "1.0.0")


@pytest.mark.parametrize(
    "bad", ["manifest", "bundle", "digest", "python", "platform", "schema", "archive"]
)
def test_untrusted_or_incompatible_never_installs(isolated, publisher, monkeypatch, bad):
    publish, _files, approved, events = publisher
    fields = {
        "python": {"python": "<3"},
        "platform": {"platform": "other"},
        "schema": {"schema": 2},
        "digest": {"sha256": "0" * 64},
        "archive": {"bundle": b"not zip"},
    }
    publish("1.0.0", **fields.get(bad, {}))
    if bad in ("manifest", "bundle"):
        ext = ".json" if bad == "manifest" else ".zip"
        approved.pop(("v1.0.0", u.STEM + ext))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("executed payload"))
    with pytest.raises(Problem):
        u.bootstrap(root=isolated)
    assert not isolated.exists()
    assert ("v1.0.0", u.STEM + ".json") in events


def test_two_version_install_and_rollback(isolated, publisher, tmp_path, monkeypatch):
    publish, files, approved, events = publisher
    publish("1.0.0")
    result = u.bootstrap(root=isolated)
    launcher = Path(result["launcher"])
    assert result["current"] == "1.0.0" and launcher.is_file()
    assert ("v1.0.0", u.STEM + ".zip") in events
    project = tmp_path / "project with spaces"
    project.mkdir()
    launcher_bytes = launcher.read_bytes()

    # Allow the test checkout via PYTHONPATH instead of installing the controller.
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if k in os.environ}
    env.update(
        PYTHONPATH=str(Path(u.__file__).parents[1]), HOME=str(tmp_path), USERPROFILE=str(tmp_path)
    )
    command = [sys.executable, "-P", "-s", "-B", launcher]

    def launch(*args):
        return subprocess.check_output([*command, *args], cwd=project, env=env, text=True).strip()

    launch("init", "--project", project)
    assert (project / "started").read_text() == "1.0.0"
    state = isolated / "state.json"
    original = state.read_bytes()
    publish("1.1.0")
    assert u.update(check=True)["target"] == "1.1.0"
    assert u.update(dry_run=True)["current"] == "1.0.0"
    assert state.read_bytes() == original
    assert len(list((isolated / "versions").iterdir())) == 1
    with FileLock(isolated / "update.lock"), pytest.raises(Problem, match="lock"):
        u.update()
    with subprocess.Popen(
        [*command, "serve", "--project", project],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=project,
        env=env,
    ) as server:
        try:
            assert server.stdout.readline().strip() == "ready"
            with pytest.raises(Problem, match="active process"):
                u.update()
        finally:
            server.communicate(input="stop\n", timeout=30)
    assert server.returncode == 0
    with u.active_job():
        with pytest.raises(Problem, match="active"):
            u.update()
        with pytest.raises(Problem, match="active"):
            u.rollback()
    events.clear()
    with pytest.raises(Problem):
        u.update(version="../bad")
    with pytest.raises(Problem):
        u.update(channel="edge")
    with pytest.raises(Problem):
        u.update(check=True, dry_run=True)
    monkeypatch.setenv("POLYMERMCP_OFFLINE", "1")
    with pytest.raises(Problem):
        u.update()
    assert not events
    monkeypatch.delenv("POLYMERMCP_OFFLINE")
    with monkeypatch.context() as network:

        def unavailable(*args):
            raise OSError("synthetic network failure")

        network.setattr(u, "_download", unavailable)
        with pytest.raises(Problem):
            u.update()
    assert state.read_bytes() == original
    files["v1.1.0", u.STEM + ".zip"] = b"corrupt"
    with pytest.raises(Problem):
        u.update()
    assert state.read_bytes() == original
    files["v1.1.0", u.STEM + ".zip"] = approved["v1.1.0", u.STEM + ".zip"]
    assert u.update(version="1.1.0")["current"] == "1.1.0"
    assert launcher.read_bytes() == launcher_bytes
    assert launch("--version") == "polymermcp 1.1.0"
    assert len(list(isolated.rglob("only_old.py"))) == 1
    assert u.update()["status"] == "current"
    with pytest.raises(Problem):
        u.update(version="1.0.0")
    events.clear()
    assert u.rollback()["current"] == "1.0.0"
    assert not events
    assert launch("--version") == "polymermcp 1.0.0"
    assert (project / "started").read_text() == "1.0.0"
    old = state.read_bytes()
    for cli in isolated.glob("versions/**/polymermcp/cli.py"):
        if "1.1.0" in cli.read_text():
            cli.write_text("raise AssertionError()")
    with pytest.raises(Problem):
        u.rollback()
    assert state.read_bytes() == old


def test_atomic_replace_failure_keeps_original(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    state.write_bytes(b"original")

    def deny(*args):
        raise PermissionError

    monkeypatch.setattr(os, "replace", deny)
    with pytest.raises(PermissionError):
        u._commit(tmp_path, {"candidate": True})
    assert state.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [state]


def test_failed_smoke_preserves_pointer(isolated, publisher):
    publish, *_ = publisher
    publish("1.0.0")
    u.bootstrap(root=isolated)
    state = isolated / "state.json"
    original = state.read_bytes()
    publish("1.1.0", broken=True)
    with pytest.raises(Problem):
        u.update()
    assert state.read_bytes() == original
    assert len(list((isolated / "versions").iterdir())) == 1
    state.write_text('{"current": "../escape"}')
    with pytest.raises(Problem):
        u.update()
