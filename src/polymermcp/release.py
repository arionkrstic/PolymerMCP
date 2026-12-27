"""Prepare the platform assets for a reviewed source build. No publishing credentials."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from packaging.utils import parse_wheel_filename
from packaging.version import Version

from . import __version__, updater
from .distribution import inspect_distributions


def build_assets(release: Path, application: Path, deps: Path, lock: dict, version: str) -> None:
    name, parsed, _, _ = parse_wheel_filename(application.name)
    if name != "polymermcp" or parsed != Version(version):
        raise ValueError("Unexpected application or version")
    locked = {
        entry["url"].rsplit("/", 1)[1]: entry
        for package in lock["package"]
        for entry in package.get("wheels", [])
    }
    records = []
    pins = []
    for wheel in sorted(deps.iterdir()):
        record = locked.get(wheel.name)
        if (
            not record
            or record["size"] != wheel.stat().st_size
            or record["hash"] != "sha256:" + updater._digest(wheel)
        ):
            raise ValueError("Runtime wheel differs from uv.lock")
        records.append({key: record[key] for key in ("url", "hash", "size")})
        pkg, dep_version, _, _ = parse_wheel_filename(wheel.name)
        pins.append(f"{pkg}=={dep_version} --hash={record['hash']}")
    if not records:
        raise ValueError("Missing runtime dependencies")
    bundle = release / (updater.STEM + ".zip")
    with ZipFile(bundle, "x") as archive:
        archive.writestr(ZipInfo(application.name), application.read_bytes())
        archive.writestr(ZipInfo("dependencies.json"), json.dumps(records, sort_keys=True))
    manifest = {
        "schema": 1,
        "version": version,
        "platform": updater.PLATFORM,
        "python": ">=3.12,<3.13",
        "size": bundle.stat().st_size,
        "sha256": updater._digest(bundle),
    }
    bundle.with_suffix(".json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    bundle.with_suffix(".txt").write_text("\n".join(pins) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    dist = root / "dist"
    counts = inspect_distributions(root, dist)
    version = re.sub(
        r"(a|b|rc)([0-9]+)$",
        lambda m: "-" + {"a": "alpha", "b": "beta", "rc": "rc"}[m[1]] + "." + m[2],
        __version__,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    lock = root / "uv.lock"
    build_assets(
        args.out,
        next(dist.glob("*.whl")),
        args.wheels,
        tomllib.loads(lock.read_text("utf-8")),
        version,
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        bundle = next(args.out.glob("*.zip"))
        shutil.copyfile(bundle, work / bundle.name)
        wheels = updater._wheels(
            work / bundle.name, version, local=args.wheels if args.offline else None
        )
        env = work / "candidate"
        updater._install(env, wheels, work)
        updater._smoke(env, version, work)
        subprocess.run(
            [
                sys.executable,
                str(root / "benchmarks" / "acceptance.py"),
                "--python",
                str(updater._python(env)),
            ],
            check=True,
            timeout=330,
        )
    if sys.platform == "linux":
        for source in (next(dist.glob("*.whl")), next(dist.glob("*.tar.gz")), lock):
            shutil.copyfile(source, args.out / source.name)
    print(
        json.dumps(dict(platform=updater.PLATFORM, version=version, wheels=len(wheels), **counts))
    )


if __name__ == "__main__":
    main()
