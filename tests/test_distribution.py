"""Synthetic archives and a command recorder. Never launch uv or the application."""

import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from polymermcp import distribution as dist
from polymermcp.domain import Problem

REVISION = "a1" * 20
BASE = "polymermcp-1.0"
INFO = BASE + ".dist-info"
METADATA = b"""Metadata-Version: 2.4
Name: polymermcp
Version: 1.0
Requires-Python: <3.13,>=3.12
Requires-Dist: packaging>=25
License-Expression: Apache-2.0
"""
DEMO = {
    "matched": True,
    "evidence": "synthetic",
    "r1": 2.0,
    "r2": 0.5,
    "original_job": "job_1",
    "refit_job": "job_2",
}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "checkout"
    (root / "dist").mkdir(parents=True)
    files = {
        "pyproject.toml": b"""[project]
name = "polymermcp"
version = "1.0"
requires-python = ">=3.12,<3.13"
dependencies = ["packaging >= 25"]
license = "Apache-2.0"
[project.scripts]
polymermcp = "polymermcp.cli:main"
""",
        "README.md": b"synthetic",
        "LICENSE": b"Apache-2.0",
        "examples/synthetic.csv": b"run_id,group\nrun1,g1\n",
        "schemas/tools.json": b'{"tools": []}',
        "schemas/starter.json": b'{"tools": []}',
        "uv.lock": b"synthetic lock",
    }
    package = {
        f"polymermcp/{name}.py": b"# synthetic\n"
        for name in ("__init__", "__main__", "cli", "domain", "distribution")
    }
    for module in ("updater.py", "release.py"):
        package["polymermcp/" + module] = Path(dist.__file__).with_name(module).read_bytes()
    package["polymermcp/data/synthetic.csv"] = files["examples/synthetic.csv"]
    files.update({"src/" + name: body for name, body in package.items()})
    for name, body in files.items():
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        (root / name).write_bytes(body)
    wheel = {
        **package,
        f"{INFO}/METADATA": METADATA,
        f"{INFO}/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
        f"{INFO}/RECORD": b"synthetic record",
        f"{INFO}/entry_points.txt": b"[console_scripts]\npolymermcp = polymermcp.cli:main\n",
    }
    return root, wheel, {**files, "PKG-INFO": METADATA}


def build(project, *, link=False):
    root, wheel, source = project
    with zipfile.ZipFile(root / "dist" / f"{BASE}-py3-none-any.whl", "w") as archive:
        for name, body in wheel.items():
            archive.writestr(name, body)
    with tarfile.open(root / "dist" / f"{BASE}.tar.gz", "w:gz") as archive:
        for name, body in source.items():
            info = tarfile.TarInfo(f"{BASE}/{name}")
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
        if link:
            info = tarfile.TarInfo(f"{BASE}/copy")
            info.type = tarfile.SYMTYPE
            info.linkname = "README.md"
            archive.addfile(info)
    return root


def test_archive_counts(project):
    # The scanner and its own synthetic test cases also ship in source releases.
    cache = project[0] / "src/polymermcp/__pycache__"
    cache.mkdir()
    (cache / "updater.cpython-312.pyc").write_bytes(b"local cache")
    project[2]["tests/test_distribution.py"] = Path(__file__).read_bytes()
    module = Path(dist.__file__).read_bytes()
    project[2]["src/polymermcp/distribution.py"] = module
    project[1]["polymermcp/distribution.py"] = module
    (project[0] / "src/polymermcp/distribution.py").write_bytes(module)
    root = build(project)
    assert dist.inspect_distributions(root, root / "dist") == {
        "wheel_files": len(project[1]),
        "sdist_files": len(project[2]),
    }


@pytest.mark.parametrize("index, prefix", [(1, "polymermcp/"), (2, "src/polymermcp/")])
@pytest.mark.parametrize("module", ["updater.py", "release.py"])
@pytest.mark.parametrize("change", ["missing", "modified"])
def test_runtime_module_must_match_checkout(project, index, prefix, module, change):
    root = build(project)
    dist.inspect_distributions(root, root / "dist")

    archive = project[index]
    name = prefix + module
    if change == "missing":
        del archive[name]
    else:
        archive[name] += b"\nSTALE_BUILD = True\n"
    build(project)
    with pytest.raises(Problem) as caught:
        dist.inspect_distributions(root, root / "dist")
    assert caught.value.detail["code"] == "code"


@pytest.mark.parametrize(
    "index, name, body",
    [
        (1, "polymermcp/data/synthetic.csv", None),
        (1, "polymermcp/data/synthetic.csv", b"stale"),
        (2, "examples/synthetic.csv", None),
        (2, "schemas/tools.json", b"stale"),
        (2, "schemas/starter.json", None),
        (2, "pyproject.toml", None),
        (2, "docs/synthetic.csv", b"stale"),
        (1, f"{INFO}/METADATA", METADATA.replace(b"2.4", b"bogus")),
        (1, f"{INFO}/WHEEL", b"not a wheel"),
        (1, "polymermcp/__main__.py", None),
        (1, f"{INFO}/entry_points.txt", b"[console_scripts]\npolymermcp = wrong:main"),
        (1, f"{INFO}/METADATA", METADATA.replace(b"1.0", b"1.1")),
        (2, "PKG-INFO", METADATA.replace(b"packaging", b"other")),
        (2, "PKG-INFO", METADATA.replace(b"3.13", b"3.14")),
        (2, "PKG-INFO", METADATA + b"Name: other\n"),
        (1, "polymermcp/plugins/extra.py", b"extra"),
        (2, "src/polymermcp/plugins/extra.py", b"extra"),
        (1, "polymermcp/extra.txt", b"extra"),
        (2, "src/polymermcp/extra.txt", b"extra"),
        (1, "polymermcp/../extra.py", b"extra"),
        (1, "/polymermcp/extra.py", b"extra"),
        (2, "docs/../extra.md", b"extra"),
        (2, "docs/hidden\\extra.md", b"extra"),
    ],
)
def test_invalid_contents(project, index, name, body):
    if body is None:
        del project[index][name]
    else:
        project[index][name] = body
    root = build(project)
    with pytest.raises(Problem):
        dist.inspect_distributions(root, root / "dist")


@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize(
    "path, body",
    [
        (".env.local", b"synthetic"),
        (".git-credentials", b"synthetic"),
        (".cache/settings.json", b"synthetic"),
        ("nested/CATALOG.SQLite3-wal", b"synthetic"),
        ("private/note.md", b"synthetic"),
        ("observations.csv", b"synthetic"),
        ("trace.log", b"synthetic"),
        ("secret_notes.json", b"synthetic"),
        ("note.md", b"api_key=" + b"synthetic_example"),
        ("note.md", b"-----BEGIN " + b"PRIVATE KEY-----"),
        ("note.md", b"C:/" + b"Users/synthetic/note"),
        ("note.md", b"/" + b"home/synthetic/note"),
        ("note.md", b"https://synthetic" + b":example@example.invalid"),
    ],
)
def test_private_material_is_not_echoed(project, index, path, body):
    prefix = "polymermcp/" if index == 1 else "docs/"
    project[index][prefix + path] = body
    root = build(project)
    with pytest.raises(Problem) as caught:
        dist.inspect_distributions(root, root / "dist")
    detail = str(caught.value.detail)
    assert "synthetic" not in detail and path not in detail and str(root) not in detail


def test_links_and_ambiguous_or_broken_builds(project):
    root = build(project, link=True)
    folder = root / "dist"
    with pytest.raises(Problem):
        dist.inspect_distributions(root, folder)
    build(project)
    other = folder / "old.whl"
    other.write_bytes(b"broken")
    with pytest.raises(Problem):
        dist.inspect_distributions(root, folder)
    other.unlink()
    next(folder.glob("*.tar.gz")).write_bytes(b"broken")
    with pytest.raises(Problem):
        dist.inspect_distributions(root, folder)


@pytest.fixture
def recorder(project, tmp_path, monkeypatch):
    root = build(project)
    monkeypatch.chdir(root)
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    monkeypatch.setenv("VIRTUAL_ENV", "unrelated")
    monkeypatch.setenv("SYNTHETIC_SENTINEL", "unrelated")
    monkeypatch.setattr(dist.tempfile, "gettempdir", lambda: str(tmp_path))
    commands = []
    replies = {"doctor": {"ok": True}, "demo": DEMO, "replay": {"result": {"matched": True}}}

    replies["polymermcp.windows"] = {"ok": True, "unicode_spaced_entrypoint": True}

    def record(args, *, cwd, env, **options):
        argv = list(map(str, args))
        commands.append((argv, Path(cwd)))
        assert not Path(cwd).is_relative_to(root)
        assert not {"PYTHONPATH", "VIRTUAL_ENV", "SYNTHETIC_SENTINEL"}.intersection(env)
        assert env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "1"
        assert options["timeout"] > 0 and not options.get("shell")
        if "backup" in argv:
            dest = Path(argv[argv.index("backup") + 1])
            dest.mkdir()
            (dest / "catalog.sqlite3").write_bytes(b"snapshot")
            (dest / "catalog.sha256").write_bytes(b"checksum")
        if "--project" in argv and "export" not in argv:
            dest = Path(argv[argv.index("--project") + 1])
            if "init" in argv or "restore" in argv:
                dest.mkdir()
                (dest / "catalog.sqlite3").write_bytes(b"catalog")
            assert (dest / "catalog.sqlite3").is_file()
        reply = next((value for cmd, value in replies.items() if cmd in argv), {})
        if callable(reply):
            reply = reply()
        if isinstance(reply, Exception):
            raise reply
        output = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
        return subprocess.CompletedProcess(argv, 0, stdout=output, stderr=b"not-for-logs")

    monkeypatch.setattr(dist.subprocess, "run", record)
    return commands, replies


def test_command_contract(recorder, capsys):
    commands, _ = recorder
    assert dist.main(["--revision", REVISION]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report == {
        "revision": REVISION,
        "wheel_files": 12,
        "sdist_files": 16,
        "replays": 2,
    }
    assert not captured.err
    work = commands[0][1]
    assert all(cwd == work for _, cwd in commands) and not work.exists()
    argv = [args for args, _ in commands]
    export = next(a for a in argv if "export" in a)
    assert {"--frozen", "--no-dev", "--no-emit-project"}.issubset(export)
    assert any("venv" in a for a in argv)
    venv = Path(next(a for a in argv if "venv" in a)[-1])
    assert " " in venv.name and not venv.name.isascii()
    if dist.os.name == "nt":
        probe = next(a for a in argv if "polymermcp.windows" in a)
        assert Path(probe[0]).is_relative_to(venv)
        assert "-I" in probe
    sync = next(a for a in argv if "sync" in a)
    assert "--require-hashes" in sync and export[export.index("--output-file") + 1] in sync
    install = next(a for a in argv if "install" in a)
    assert {"--no-deps", "--no-index"}.issubset(install) and any(
        arg.endswith(".whl") for arg in install
    )
    assert install[install.index("--python") + 1] == sync[sync.index("--python") + 1]
    assert any("check" in a and "pip" in a for a in argv)
    assert any("-I" in a and "-c" in a and "__file__" in " ".join(a) for a in argv)
    assert any(Path(a[0]).name in {"polymermcp", "polymermcp.exe"} for a in argv)
    assert any("-m" in a and "polymermcp" in a for a in argv)
    assert any("demo" in a and "--offline" in a and "--json" in a for a in argv)
    replay = [a for a in argv if "replay" in a]
    assert len(replay) == 2 and all("job_1" in a and "--json" in a for a in replay)
    assert (
        replay[0][replay[0].index("--project") + 1] != replay[1][replay[1].index("--project") + 1]
    )
    assert "restore" in argv[-2] and "backup" in argv[-3]


@pytest.mark.parametrize(
    "command, reply",
    [
        ("sync", subprocess.CalledProcessError(1, "not-for-logs")),
        ("install", subprocess.CalledProcessError(1, "not-for-logs")),
        ("doctor", {"ok": 1}),
        ("demo", DEMO | {"evidence": "unknown"}),
        ("demo", DEMO | {"matched": False}),
        ("demo", DEMO | {"r1": float("nan")}),
        ("demo", DEMO | {"r1": 0.5, "r2": 2.0}),
        ("demo", DEMO | {"r2": True}),
        ("demo", DEMO | {"original_job": "--help"}),
        ("demo", DEMO | {"refit_job": "job_1"}),
        ("replay", {"matched": True}),
        ("replay", {"result": {"matched": False}}),
        ("replay", b"not-for-logs"),
        ("replay", subprocess.CalledProcessError(1, "not-for-logs")),
        ("replay", subprocess.TimeoutExpired("not-for-logs", 1)),
    ],
)
def test_fails_closed(recorder, capsys, command, reply):
    commands, replies = recorder
    replies[command] = reply
    assert dist.main(["--revision", REVISION]) == 1
    captured = capsys.readouterr()
    assert command in commands[-1][0]
    assert not captured.out and "not-for-logs" not in captured.err
    assert str(Path.cwd()) not in captured.err and "job_1" not in captured.err
    assert not commands[0][1].exists()


def test_restored_replay_is_checked(recorder, capsys):
    commands, replies = recorder
    answers = iter([replies["replay"], {"result": {"matched": False}}])
    replies["replay"] = lambda: next(answers)
    assert dist.main(["--revision", REVISION]) == 1
    assert json.loads(capsys.readouterr().err) == {"error": "replay"}
    assert "restore" in commands[-2][0]


def test_inside_checkout_is_not_isolated(recorder, monkeypatch, capsys):
    commands, _ = recorder
    monkeypatch.setattr(dist.tempfile, "gettempdir", lambda: str(Path.cwd()))
    assert dist.main(["--revision", REVISION]) == 1
    assert not commands and json.loads(capsys.readouterr().err) == {"error": "temp_location"}


def test_bad_inputs_never_launch(recorder, capsys):
    commands, _ = recorder
    assert dist.main(["--revision", "not-for-logs"]) == 1
    (Path.cwd() / "uv.lock").unlink()
    assert dist.main(["--revision", REVISION]) == 1
    assert not commands and "not-for-logs" not in capsys.readouterr().err
