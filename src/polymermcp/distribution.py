"""Inspect release artifacts, then exercise the installed CLI outside the checkout."""

import argparse
import configparser
import json
import math
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

from .domain import Problem

# This project ships small text resources, never catalogs, credentials or local caches.
_PRIVATE_NAME = re.compile(
    r"(?:^|/)(?:\.env[^/]*|\.venv[^/]*|\.git(?:-credentials)?|\.ssh|\.aws|\.local|\.netrc|\.pypirc|"
    r"\.cache|\.coverage[^/]*|\.idea|\.vscode|\.DS_Store|"
    r"\.?(?:private|secrets?|credentials?|projects?|reports?|artifacts?|backups?|logs?)|"
    r"__pycache__|\.\w+_cache|id_(?:rsa|ed25519)|catalog\.sha256)(?:/|$)|"
    r"(?:^|/)(?:secrets?|credentials?|private)[._-]|"
    r"\.(?:db|sqlite)\d*(?:[-.].*)?$|\.(?:key|pem|pfx|p12|log|pyc|bak|zip|gz)$",
    re.IGNORECASE,
)
_PRIVATE_TEXT = re.compile(
    rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|(?:[a-z]:)?[/\\]+(?:home|users)[/\\]+|"
    rb"https?://[^\s/]+:[^\s/]+@|\b(?:gh[pousr]_|github_pat_|pypi-AgEI)[\w-]{20,}|"
    rb"\b(?:password|api[_-]?key|access[_-]?token)\s*[\"']?\s*[:=]\s*[\"']?[\w-]{8,}",
    re.IGNORECASE,
)
_MAX_BYTES = 32 * 1024 * 1024


def _require(condition: object, code: str) -> None:
    if not condition:
        raise Problem(code, "Distribution check failed")


def _archive(path: Path, prefix: str = "") -> dict[str, bytes]:
    """Read regular files in memory; never extract archive-supplied paths."""
    files: dict[str, bytes] = {}
    seen: set[str] = set()
    remaining = _MAX_BYTES

    def check(name: str, size: int) -> str:
        nonlocal remaining
        _require(
            name.startswith(prefix)
            and not re.search(r"[\\:\x00-\x1f]", name)
            and not {"", ".", ".."}.intersection(name.split("/"))
            and name.casefold() not in seen
            and len(seen) < 4096
            and 0 <= size <= remaining,
            "archive_member",
        )
        seen.add(name.casefold())
        remaining -= size
        _require(not _PRIVATE_NAME.search(name), "private_name")
        return name.removeprefix(prefix)

    if prefix:
        with tarfile.open(path, "r:gz") as source:
            for member in source:
                if member.isdir() and member.name == prefix[:-1]:
                    continue
                name = check(member.name, member.size)
                if member.isdir():
                    continue
                _require(member.isfile(), "archive_type")
                stream = source.extractfile(member)
                if stream is None:
                    raise Problem("archive_member", "Missing member data")
                with stream:
                    files[name] = stream.read()
    else:
        with zipfile.ZipFile(path) as wheel:
            for item in wheel.infolist():
                name = check(item.orig_filename.removesuffix("/"), item.file_size)
                mode = stat.S_IFMT(item.external_attr >> 16)
                _require(
                    mode in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG), "archive_type"
                )
                if not item.is_dir():
                    files[name] = wheel.read(item)
    for name, data in files.items():
        _require(not (b"\x00" in data or _PRIVATE_TEXT.search(data)), "private_content")
        if name.lower().endswith(".csv"):
            package = "src/polymermcp/" if prefix else "polymermcp/"
            _require(
                (prefix and name == "examples/synthetic.csv")
                or (name.startswith(package) and name.endswith("/synthetic.csv")),
                "unexpected_data",
            )
    return files


def _metadata(raw: bytes, project: dict) -> None:
    headers = BytesParser().parsebytes(raw, headersonly=True)
    for field in ("Metadata-Version", "Name", "Version", "Requires-Python", "License-Expression"):
        _require(len(headers.get_all(field, [])) == 1, "metadata_field")
    _require(
        not headers.defects
        and re.fullmatch(r"2\.\d+", headers["Metadata-Version"])
        and headers["Name"] == project["name"] == "polymermcp"
        and Version(headers["Version"]) == Version(project["version"])
        and headers["License-Expression"] == project["license"]
        and SpecifierSet(headers["Requires-Python"]) == SpecifierSet(project["requires-python"])
        and {Requirement(dep) for dep in headers.get_all("Requires-Dist", [])}
        == {Requirement(dep) for dep in project["dependencies"]},
        "metadata_mismatch",
    )


def _artifact(folder: Path, pattern: str) -> Path:
    paths = list(folder.glob(pattern))
    _require(len(paths) == 1 and paths[0].is_file() and not paths[0].is_symlink(), "artifact_count")
    return paths[0]


def _check_package(root: Path, binary: dict[str, bytes], source: dict[str, bytes]) -> None:
    package = root / "src/polymermcp"
    # Ignore interpreter caches only in the checkout, never in the archives.
    expected = {
        path.relative_to(package).as_posix(): path
        for path in package.rglob("*")
        if "__pycache__" not in path.relative_to(package).parts
        and path.suffix not in (".pyc", ".pyo")
        and path.is_file()
    }
    required = {"__init__.py", "__main__.py", "cli.py", "distribution.py", "domain.py"}
    _require(required <= expected.keys(), "code")
    for archive, prefix in ((binary, "polymermcp/"), (source, "src/polymermcp/")):
        names = {name.removeprefix(prefix) for name in archive if name.startswith(prefix)}
        _require(names == expected.keys(), "code")
    for name, path in expected.items():
        _require(
            binary["polymermcp/" + name] == source["src/polymermcp/" + name] == path.read_bytes(),
            "code",
        )


def inspect_distributions(root: Path, dist: Path) -> dict[str, int]:
    """Validate a matching wheel/sdist pair against this checkout, returning only counts."""
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
        wheel = _artifact(dist, "*.whl")
        sdist = _artifact(dist, "*.tar.gz")
        identity = ("polymermcp", Version(project["version"]))
        dist_name, version, _, tags = parse_wheel_filename(wheel.name)
        _require(
            (dist_name, version) == parse_sdist_filename(sdist.name) == identity,
            "artifact_identity",
        )
        base = f"polymermcp-{identity[1]}"
        info = f"{base}.dist-info/"
        binary = _archive(wheel)
        source = _archive(sdist, base + "/")
        _require(all(name.startswith(("polymermcp/", info)) for name in binary), "wheel_layout")
        _metadata(binary[info + "METADATA"], project)
        _metadata(source["PKG-INFO"], project)
        layout = BytesParser().parsebytes(binary[info + "WHEEL"], headersonly=True)
        _require(
            layout.get("Wheel-Version") == "1.0"
            and set(layout.get_all("Tag", [])) == {str(tag) for tag in tags}
            and binary[info + "RECORD"],
            "wheel_layout",
        )

        class ExactConfig(configparser.ConfigParser):
            def optionxform(self, optionstr: str) -> str:
                return optionstr

        entries = ExactConfig(interpolation=None)
        entries.read_string(binary[info + "entry_points.txt"].decode())
        _require(
            entries["console_scripts"]["polymermcp"]
            == project["scripts"]["polymermcp"]
            == "polymermcp.cli:main",
            "entry_point",
        )
        _check_package(root, binary, source)
        for name in (
            "pyproject.toml",
            "README.md",
            "LICENSE",
            "examples/synthetic.csv",
            "schemas/starter.json",
            "schemas/tools.json",
        ):
            _require(source[name] and source[name] == (root / name).read_bytes(), "sdist_fixture")
        samples = [data for name, data in binary.items() if name.endswith("/synthetic.csv")]
        _require(samples == [source["examples/synthetic.csv"]], "wheel_fixture")
        for name, data in source.items():
            if name.endswith("/synthetic.csv"):
                _require(data == samples[0], "sdist_fixture")
        return {"wheel_files": len(binary), "sdist_files": len(source)}
    except Problem:
        raise
    except Exception:  # noqa: BLE001
        # Parser errors often contain paths, member names or untrusted header values.
        raise Problem("invalid_distribution", "Invalid or incomplete distribution") from None


def _environment(work: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
    env.update(dict.fromkeys(("HOME", "USERPROFILE", "TMP", "TEMP", "TMPDIR"), str(work)))
    env.update(
        dict.fromkeys(
            (
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        )
    )
    env.update(UV_NO_CONFIG="1", UV_PYTHON_DOWNLOADS="never", UV_CACHE_DIR=str(work / "cache"))
    return env


_PROBE = """\
from importlib.metadata import version
from pathlib import Path
import sys, polymermcp
prefix = Path(sys.argv[1]).resolve()
if (Path(sys.prefix).resolve() != prefix or not Path(polymermcp.__file__).resolve().is_relative_to(prefix)
        or version('polymermcp') != sys.argv[2]):
    sys.exit(1)
"""


def _exercise(root: Path, wheel: Path, work: Path) -> int:
    env = _environment(work)
    venv = work / "Polymer Δ"
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    cli = scripts / ("polymermcp.exe" if os.name == "nt" else "polymermcp")
    module = (python, "-I", "-m", "polymermcp")
    requirements = work / "runtime.txt"

    def run(stage: str, *args: str | Path) -> bytes:
        try:
            return subprocess.run(
                args,
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=300,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            raise Problem(stage, "Command failed or timed out") from None

    def query(stage: str, *args: str | Path) -> dict:
        raw = run(stage, *args, "--json")
        try:
            data = json.loads(raw)
        except ValueError:
            raise Problem(stage, "Invalid JSON response") from None
        _require(isinstance(data, dict), stage)
        return data

    run("venv", "uv", "venv", "--python", sys.executable, venv)
    run(
        "export",
        "uv",
        "export",
        "--project",
        root,
        "--frozen",
        "--no-dev",
        "--no-default-groups",
        "--no-emit-project",
        "--format",
        "requirements-txt",
        "--output-file",
        requirements,
    )
    run(
        "dependencies",
        "uv",
        "pip",
        "sync",
        "--python",
        python,
        "--require-hashes",
        "--only-binary",
        ":all:",
        requirements,
    )
    run("install", "uv", "pip", "install", "--python", python, "--no-index", "--no-deps", wheel)
    run("dependencies_check", "uv", "pip", "check", "--python", python)
    # The installed program must not find any checkout tools on the runner's PATH.
    env["PATH"] = os.pathsep.join((str(scripts), os.defpath))
    version = str(parse_wheel_filename(wheel.name)[1])
    run("provenance", python, "-I", "-c", _PROBE, venv, version)
    if os.name == "nt":
        probe = json.loads(
            run("windows", python, "-I", "-m", "polymermcp.windows", "--workdir", work)
        )
        _require(probe == {"ok": True, "unicode_spaced_entrypoint": True}, "windows")
    _require(query("doctor", cli, "doctor").get("ok") is True, "doctor")
    project, backup, restored = work / "project", work / "backup", work / "restored"
    run("init", cli, "init", "--project", project)
    demo = query("demo", *module, "demo", "--offline", "--project", project)
    _require(demo.get("matched") is True and demo.get("evidence") == "synthetic", "demo")
    for key, expected in (("r1", 2.0), ("r2", 0.5)):
        value = demo.get(key)
        _require(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isclose(value, expected, abs_tol=1e-4),
            "fit",
        )
    original, refit = demo.get("original_job"), demo.get("refit_job")
    for job in (original, refit):
        _require(
            isinstance(job, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,95}", job), "job"
        )
    _require(original != refit, "job")

    def replay(path: Path) -> None:
        result = query("replay", cli, "replay", str(original), "--project", path).get("result")
        _require(isinstance(result, dict) and result.get("matched") is True, "replay")

    replay(project)
    run("backup", cli, "backup", backup, "--project", project)
    _require(all((backup / f).is_file() for f in ("catalog.sqlite3", "catalog.sha256")), "backup")
    project.rename(work / "retired")
    run("restore", *module, "restore", backup, "--project", restored)
    backup.rename(work / "retired-backup")
    _require((restored / "catalog.sqlite3").is_file(), "restore")
    replay(restored)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--revision", required=True, help="full checkout commit SHA")
    args = parser.parse_args(argv)
    try:
        root = Path.cwd().resolve()
        folder = args.dist.resolve()
        _require(re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", args.revision), "revision")
        _require((root / "uv.lock").is_file(), "lock")
        counts = inspect_distributions(root, folder)
        parent = Path(tempfile.gettempdir()).resolve()
        _require(not parent.is_relative_to(root), "temp_location")
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            counts["replays"] = _exercise(root, _artifact(folder, "*.whl"), Path(tmp))
    except Problem as exc:
        print(json.dumps({"error": exc.detail["code"]}), file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - never emit paths or command output in CI
        print(json.dumps({"error": "distribution"}), file=sys.stderr)
        return 1
    print(json.dumps({"revision": args.revision, **counts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
