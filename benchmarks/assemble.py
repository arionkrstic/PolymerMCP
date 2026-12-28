"""Verify and flatten the three native CI candidates without installing or signing anything."""

import argparse
import json
import re
import shutil
import stat
import sys
import tempfile
import tomllib
from io import BytesIO
from pathlib import Path
from subprocess import SubprocessError, check_output
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from packaging.markers import Marker
from packaging.tags import Tag, compatible_tags, cpython_tags, mac_platforms
from packaging.version import Version

from polymermcp import updater
from polymermcp.distribution import inspect_distributions

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"Linux": "linux-x86_64", "macOS": "macos-arm64", "Windows": "win-amd64"}
NUMBER = updater.NUMBER
TAG = re.compile(rf"v{NUMBER}\.{NUMBER}\.{NUMBER}(?:-(?:alpha|beta|rc)\.{NUMBER})?")


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def checkout(tag: str, commit: str) -> dict[str, dict]:
    require(TAG.fullmatch(tag), "Expected vX.Y.Z with optional alpha, beta or rc serial")
    require(re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit), "Expected full commit SHA")
    head = check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True, timeout=10)
    require(head.strip() == commit, "Commit does not match checkout HEAD")
    version = str(Version(tag[1:]))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    init = (ROOT / "src/polymermcp/__init__.py").read_text("utf-8")
    versions = re.findall(r'^__version__ = "([^"]+)"$', init, re.MULTILINE)
    lock = tomllib.loads((ROOT / "uv.lock").read_text("utf-8"))
    packages = {item["name"]: item for item in lock["package"]}
    require(len(packages) == len(lock["package"]), "Ambiguous locked package")
    require(
        project["version"] == packages["polymermcp"]["version"] == version
        and versions == [version],
        "Tag does not match source and lock versions",
    )
    return packages


def regular_directory(path: Path) -> bool:
    return not path.is_symlink() and not path.is_junction() and path.is_dir()


def snapshot(inputs: Path, stage: Path, wheel: str, sdist: str) -> None:
    require(regular_directory(inputs), "Unsafe candidate root")
    require(
        {item.name for item in inputs.iterdir()} == {f"candidate-{runner}" for runner in TARGETS},
        "Expected exactly three native candidates",
    )
    for runner, platform in TARGETS.items():
        folder = inputs / f"candidate-{runner}"
        stem = f"polymermcp-cp312-{platform}"
        names = {stem + ext for ext in (".zip", ".json", ".txt")}
        if runner == "Linux":
            names.update((wheel, sdist, "uv.lock"))
        require(
            regular_directory(folder) and {p.name for p in folder.iterdir()} == names,
            f"Invalid {runner} candidate layout",
        )
        for name in names:
            path = folder / name
            info = path.lstat()
            require(
                stat.S_ISREG(info.st_mode)
                and info.st_nlink == 1
                and 0 < info.st_size <= 64 * 1024**2,
                f"Unsafe or oversized {runner} asset",
            )
            shutil.copyfile(path, stage / name)


def runtime(packages: dict[str, dict], runner: str) -> dict[str, dict]:
    """Follow only runtime edges, including requested extras, for the target (not the host)."""
    environment = {
        "python_version": "3.12",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
        "sys_platform": {"Linux": "linux", "macOS": "darwin", "Windows": "win32"}[runner],
        "os_name": "nt" if runner == "Windows" else "posix",
        "platform_system": "Darwin" if runner == "macOS" else runner,
        "platform_machine": {"Linux": "x86_64", "macOS": "arm64", "Windows": "AMD64"}[runner],
    }
    pending = [("polymermcp", "")]
    seen: set[tuple[str, str]] = set()
    while pending:
        name, extra = pending.pop()
        if (name, extra) in seen:
            continue
        seen.add((name, extra))
        package = packages[name]
        edges = (
            package["optional-dependencies"][extra] if extra else package.get("dependencies", [])
        )
        for edge in edges:
            if "marker" in edge and not Marker(edge["marker"]).evaluate(environment):
                continue
            pending.append((edge["name"], ""))
            pending.extend((edge["name"], option) for option in edge.get("extra", []))
    return {name: packages[name] for name, _ in seen if name != "polymermcp"}


def supported_tags(runner: str) -> set[Tag]:
    # ci.yml: Ubuntu 24.04 (glibc 2.39), macOS 15 arm64 and Windows x64.
    if runner == "Linux":
        platforms = [f"manylinux_2_{n}_x86_64" for n in range(5, 40)]
        platforms.extend(["manylinux1_x86_64", "manylinux2010_x86_64", "manylinux2014_x86_64"])
        platforms.append("linux_x86_64")
    elif runner == "macOS":
        platforms = list(mac_platforms((15, 0), "arm64"))
    else:
        platforms = ["win_amd64"]
    tags = set(cpython_tags((3, 12), abis=["cp312"], platforms=platforms))
    tags.update(compatible_tags((3, 12), interpreter="cp312", platforms=platforms))
    return tags


def dependencies(raw: bytes, pins: Path, runner: str, packages: dict[str, dict]) -> None:
    # Reuse the updater's offline origin, digest, type, uniqueness and compatibility checks.
    plan = updater._dependency_plan(json.loads(raw.decode("utf-8")), supported_tags(runner))
    required = runtime(packages, runner)
    require(plan.keys() == required.keys(), f"Incorrect {runner} runtime dependency set")
    records = []
    lines = []

    def filename(name: str) -> str:
        value: str = plan[name][1]
        return value.lower() if runner == "Windows" else value

    for name in sorted(plan, key=filename):
        version, _, url, _, _ = plan[name]
        package = required[name]
        record = next((w for w in package["wheels"] if w["url"] == url), None)
        if record is None or Version(package["version"]) != version:
            raise ValueError("Wheel not in uv.lock")
        records.append({key: record[key] for key in ("url", "hash", "size")})
        lines.append(f"{name}=={version} --hash={record['hash']}\n")
    # Exact producer bytes also reject duplicate JSON keys, extra fields and reordered pins.
    require(raw == json.dumps(records, sort_keys=True).encode(), "Dependency lock mismatch")
    require(pins.read_bytes() == "".join(lines).encode(), "Dependency pins mismatch")


def bundle(stage: Path, runner: str, version: str, wheel: Path, packages: dict[str, dict]) -> None:
    platform = TARGETS[runner]
    path = stage / f"polymermcp-cp312-{platform}.zip"
    manifest = {
        "schema": 1,
        "version": version,
        "platform": platform,
        "python": ">=3.12,<3.13",
        "size": path.stat().st_size,
        "sha256": updater._digest(path),
    }
    expected = (json.dumps(manifest, sort_keys=True) + "\n").encode()
    require(path.with_suffix(".json").read_bytes() == expected, f"Invalid {runner} manifest")
    with ZipFile(path) as archive:
        require(archive.namelist() == [wheel.name, "dependencies.json"], "Invalid bundle layout")
        app, deps = archive.infolist()
        require(
            deps.file_size <= 262144 and deps.compress_type == ZIP_STORED and not deps.flag_bits,
            "Invalid dependency list",
        )
        raw = archive.read(deps)
    dependencies(raw, path.with_suffix(".txt"), runner, packages)

    # release.build_assets uses fixed ZipInfo defaults except for the writer's OS.
    # Reconstruct in memory to catch hidden entries, links, trailing bytes and even
    # a rehashed bundle containing a different application. Never extract its wheel.
    require(app.create_system in (0, 3), "Unexpected ZIP creator")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as rebuilt:
        for name, data in ((wheel.name, wheel.read_bytes()), ("dependencies.json", raw)):
            info = ZipInfo(name)
            info.create_system = app.create_system
            rebuilt.writestr(info, data)
    require(buffer.getvalue() == path.read_bytes(), f"Inconsistent {runner} bundle")


def assemble(inputs: Path, out: Path, tag: str, commit: str) -> None:
    packages = checkout(tag, commit)
    require(regular_directory(out.parent), "Expected an existing, non-link output parent")
    require(
        not out.exists() and not out.is_symlink() and not out.is_junction(), "Output must be new"
    )
    require(not out.resolve().is_relative_to(inputs.resolve()), "Output overlaps candidates")
    base = "polymermcp-" + packages["polymermcp"]["version"]
    wheel = f"{base}-py3-none-any.whl"
    # Validate exactly the bytes to be published. No archive paths are extracted.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "assets"
        stage.mkdir()
        snapshot(inputs, stage, wheel, f"{base}.tar.gz")
        require((stage / "uv.lock").read_bytes() == (ROOT / "uv.lock").read_bytes(), "Stale lock")
        inspect_distributions(ROOT, stage)
        for runner in TARGETS:
            bundle(stage, runner, tag[1:], stage / wheel, packages)
        hashes = {p.name: updater._digest(p) for p in stage.iterdir()}
        index = {"schema": 1, "tag": tag, "source_sha": commit, "sha256": hashes}
        path = stage / "release-index.json"
        path.write_bytes((json.dumps(index, sort_keys=True, indent=2) + "\n").encode())
        hashes[path.name] = updater._digest(path)
        sums = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
        (stage / "SHA256SUMS").write_bytes(sums.encode())
        stage.rename(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args(argv)
    try:
        assemble(args.input, args.out, args.tag, args.commit)
    except (OSError, ValueError, BadZipFile, SubprocessError, RuntimeError) as exc:
        print(f"Release assembly failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
