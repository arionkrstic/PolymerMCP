"""Synthetic release bytes only. Never invoke gh, Python, pip or the network."""

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

import install

REPO = "arionkrstic/PolymerMCP"
DEP = "sample_pkg-1.2-py3-none-any.whl"
URL = "https://files.pythonhosted.org/packages/ab/cd/" + "a" * 60 + "/" + DEP
PIN = {"url": URL, "size": 4, "hash": "sha256:" + hashlib.sha256(b"good").hexdigest()}
MANIFEST = install.STEM + ".json"
ZIP = install.STEM + ".zip"


@pytest.fixture
def release(tmp_path, monkeypatch):
    parent = tmp_path / "new install"
    gh = str(tmp_path / ("gh.exe" if os.name == "nt" else "gh"))
    files: dict[str, bytes | str | Exception] = {}
    approved: dict[str, bytes] = {}
    events: list[str | list[str]] = []
    monkeypatch.delenv("POLYMERMCP_OFFLINE", raising=False)
    monkeypatch.setenv("PIP_TARGET", str(tmp_path / "outside"))
    monkeypatch.setenv("PYTHONPATH", "untrusted")
    monkeypatch.setenv("POLYMERMCP_INSTALL_ROOT", "untrusted")
    monkeypatch.setattr(install.shutil, "which", lambda *a, **kw: gh)

    def publish(version="1.2.3", *, pins=None, app=None, **fields):
        base = f"https://github.com/{REPO}/releases/download/v{version}/"
        wheel = (
            app
            or f"polymermcp-{version.replace('-rc.', 'rc').replace('-alpha.', 'a').replace('-beta.', 'b')}-py3-none-any.whl"
        )
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr(wheel, b"application")
            archive.writestr("dependencies.json", json.dumps([PIN] if pins is None else pins))
        data = buffer.getvalue()
        manifest = {
            "schema": 1,
            "platform": install.PLATFORM,
            "version": version,
            "python": ">=3.12,<3.13",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        } | fields
        approved.update({ZIP: data, MANIFEST: json.dumps(manifest).encode()})
        files.update({base + name: body for name, body in approved.items()})
        files[base + "provenance.json"] = b"proof"
        files[URL] = b"good"
        return base

    class Connection:
        def __init__(self, host, *, timeout):
            assert 0 < timeout <= 30
            self.host = host

        def request(self, method, path, headers):
            assert method == "GET"
            self.url = f"https://{self.host}{path}"
            events.append(self.url)

        def getresponse(self):
            body = files[self.url]
            if isinstance(body, Exception):
                raise body
            if isinstance(body, str):
                return Response(b"", body)
            return Response(body)

        def close(self):
            pass

    class Response(io.BytesIO):
        def __init__(self, data, redirect=None):
            super().__init__(data)
            self.status = 302 if redirect else 200
            self.redirect = redirect

        def getheader(self, name):
            assert name == "Location"
            return self.redirect

        def read(self, size=-1):
            assert 0 < size <= 1024**2
            return super().read(size)

    def run(cmd, **kwargs):
        events.append(cmd)
        assert kwargs["check"] and 0 < kwargs["timeout"] <= 3600 and not kwargs.get("shell")
        assert Path(kwargs["cwd"]).is_relative_to(parent)
        env = kwargs["env"]
        assert not {"PIP_TARGET", "PYTHONPATH", "POLYMERMCP_INSTALL_ROOT"}.intersection(env)
        assert env["PIP_CONFIG_FILE"] == os.devnull
        if cmd[0] == gh or "-c" in cmd:
            assert env["PATH"] == str(tmp_path) and env["POLYMERMCP_OFFLINE"] == "0"
        else:
            assert env["POLYMERMCP_OFFLINE"] == "1"
        if cmd[0] == gh:
            subject = Path(cmd[3])
            proof = Path(cmd[cmd.index("--bundle") + 1])
            if proof.read_bytes() != b"proof" or approved.get(subject.name) != subject.read_bytes():
                raise subprocess.CalledProcessError(1, cmd)
        elif "install" in cmd:
            assert {Path(p).read_bytes() for p in cmd if p.endswith(".whl")} == {
                b"application",
                b"good",
            }
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(install, "HTTPSConnection", Connection)
    monkeypatch.setattr(install.subprocess, "run", run)
    return parent, publish, files, approved, events


def invoke(parent, tag="v1.2.3"):
    return install.main(["--parent", str(parent), "--tag", tag])


@pytest.mark.parametrize(
    ("version", "channel"),
    [
        ("1.2.3", "stable"),
        ("1.2.3-rc.4", "preview"),
        ("1.2.3-alpha.1", "preview"),
        ("1.2.3-beta.2", "preview"),
    ],
)
def test_first_install_contract(release, version, channel):
    parent, publish, files, _, events = release
    base = publish(version)
    redirect = "https://release-assets.githubusercontent.com/asset?signature=example"
    files[redirect] = files[base + ZIP]
    files[base + ZIP] = redirect
    assert invoke(parent, "v" + version) == 0
    verify, attest, venv, pip, check, bootstrap = [e for e in events if isinstance(e, list)]
    ref = f"refs/tags/v{version}"
    for cmd, name in ((verify, MANIFEST), (attest, ZIP)):
        assert cmd[1:3] == ["attestation", "verify"] and Path(cmd[3]).name == name
        assert cmd[4:] == [
            "--repo",
            REPO,
            "--bundle",
            str(Path(cmd[3]).with_name("provenance.json")),
            "--source-ref",
            ref,
            "--cert-identity",
            f"https://github.com/{REPO}/.github/workflows/release.yml@{ref}",
            "--cert-oidc-issuer",
            "https://token.actions.githubusercontent.com",
            "--predicate-type",
            "https://slsa.dev/provenance/v1",
            "--deny-self-hosted-runners",
        ]
    assert events.index(verify) < events.index(base + ZIP) < events.index(attest)
    assert events.index(attest) < events.index(URL) < events.index(venv)
    control = parent / "control"
    python = control / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    assert venv == [sys.executable, "-I", "-B", "-m", "venv", "--copies", str(control)]
    assert pip[:5] == check[:5] == [str(python), "-I", "-B", "-m", "pip"]
    assert {"--isolated", "--no-index", "--no-deps", "--only-binary=:all:"} <= set(pip)
    assert check[-1] == "check"
    assert bootstrap[:4] == [str(python), "-I", "-B", "-c"]
    assert bootstrap[4] == (
        "import sys; from polymermcp import updater; "
        "updater.bootstrap(root=sys.argv[1], version=sys.argv[2], channel=sys.argv[3])"
    )
    assert bootstrap[5:] == [str(parent / "managed"), version, channel]
    assert list(parent.iterdir()) == [control]


@pytest.mark.parametrize("tag", ["1.2.3", "v1.2", "v01.2.3", "v1.2.3-rc.01", "v1.2.3/other"])
def test_reject_tag_before_io(release, tag):
    parent, _, _, _, events = release
    assert invoke(parent, tag) != 0
    assert not parent.exists() and not events


def test_redirected_install_output_preserves_unicode_paths(release, monkeypatch):
    parent, publish, _, _, events = release
    publish()
    parent.mkdir()
    target = parent / "Δ install"
    buffer = io.BytesIO()
    stdout = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    assert invoke(target) == 0
    stdout.flush()
    assert events[-1][5] == str(target / "managed")
    assert buffer.getvalue().decode("utf-8").splitlines() == [
        f"Controller: {events[-1][0]}",
        f"Launcher: {target / 'managed' / 'launcher.py'}",
    ]


def test_fresh_absolute_online_only(release, monkeypatch):
    parent, _, _, _, events = release
    assert invoke("relative") != 0
    parent.mkdir()
    assert invoke(parent) != 0
    mine = parent / "mine"
    mine.write_bytes(b"safe")
    assert invoke(parent) != 0 and mine.read_bytes() == b"safe"
    monkeypatch.setenv("POLYMERMCP_OFFLINE", "1")
    assert invoke(parent / "other") != 0
    monkeypatch.delenv("POLYMERMCP_OFFLINE")
    monkeypatch.setattr(install.shutil, "which", lambda *a, **kw: None)
    assert invoke(parent / "other") != 0
    assert not events


@pytest.mark.parametrize("name", [MANIFEST, ZIP])
def test_publisher_rejection_stops_before_use(release, name, monkeypatch):
    parent, publish, files, approved, events = release
    base = publish()
    del approved[name]
    monkeypatch.setattr(install, "ZipFile", lambda *a: pytest.fail("opened unverified ZIP"))
    if name == MANIFEST:
        files[base + name] = b"not valid JSON"
    assert invoke(parent) != 0
    assert Path(events[-1][3]).name == name
    assert URL not in events and not parent.exists()


@pytest.mark.parametrize(
    ("field", "change"),
    [
        (b'"version": "1.2.3"', b'"version": "9.9.9"'),
        (b'"schema": 1', b'"schema": 1, "schema": 1'),
    ],
)
def test_signed_but_ambiguous_or_wrong_version(release, field, change):
    parent, publish, files, approved, events = release
    base = publish()
    approved[MANIFEST] = files[base + MANIFEST] = approved[MANIFEST].replace(field, change)
    assert invoke(parent) != 0
    assert base + ZIP not in events and not parent.exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"schema": True},
        {"platform": "other"},
        {"python": ">=3.13"},
        {"size": 2**30 + 1},
        {"extra": 1},
        {"sha256": "0" * 64},
        {"app": "../outside.whl"},
        {"app": "polymermcp-2.0.0-py3-none-any.whl"},
        {"pins": []},
        {"pins": [PIN, PIN]},
        {"pins": [PIN, PIN | {"url": URL.replace(".org/", ".org.evil/")}]},
        {"pins": [PIN | {"size": True}]},
        {"pins": [PIN | {"size": 2**30 + 1}]},
    ],
)
def test_invalid_authenticated_release_fails_before_wheel_fetch(release, fields):
    parent, publish, _, _, events = release
    publish(**fields)
    assert invoke(parent) != 0
    assert URL not in events and not parent.exists()


@pytest.mark.parametrize(
    ("asset", "body"),
    [
        (MANIFEST, b" " * 16385),
        ("provenance.json", b"wrong proof"),
        (ZIP, TimeoutError()),
        (ZIP, b"short"),
        (ZIP, "https://github.com.evil/unsafe"),
        (ZIP, "http://github.com/unsafe"),
        (DEP, "https://github.com/unsafe"),
        (DEP, b"evil"),
        (DEP, b"good!"),
        (DEP, b"goo"),
    ],
)
def test_download_failure_never_starts_python(release, asset, body):
    parent, publish, files, _, events = release
    base = publish()
    files[URL if asset == DEP else base + asset] = body
    assert invoke(parent) != 0
    assert all(e[1] == "attestation" for e in events if isinstance(e, list))
    assert not parent.exists()


@pytest.mark.parametrize("stage", ["install", "check", "-c"])
def test_late_failure_preserves_user_files(release, monkeypatch, stage):
    parent, publish, _, _, events = release
    publish()
    run = subprocess.run
    mine = parent / "mine"

    def fail(cmd, **kwargs):
        if stage in cmd:
            mine.write_bytes(b"keep")
            raise subprocess.TimeoutExpired(cmd, 300)
        return run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail)
    assert invoke(parent) != 0
    assert mine.read_bytes() == b"keep"
    assert not any("-c" in e for e in events if isinstance(e, list))
