"""Exercise two full local builds. No public releases or real publisher authentication.

Run from a locked development install. Supply only trusted locked dependency wheels.
The transport and attestation stand-ins live here, never in the installed application.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from polymermcp import updater as u

SOURCE = Path(__file__).resolve().parents[1]


def build(base, wheels, version):
    project = base / ("v" + version)
    shutil.copytree(SOURCE / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("LICENSE", "README.md", "pyproject.toml"):
        shutil.copyfile(SOURCE / name, project / name)
    current = tomllib.loads((project / "pyproject.toml").read_text("utf8"))["project"]["version"]
    for name in ("pyproject.toml", "src/polymermcp/__init__.py"):
        path = project / name
        text = path.read_text("utf8")
        assert text.count(current) == 1
        path.write_text(text.replace(current, version), encoding="utf8")
    subprocess.run(
        [sys.executable, "-I", "-m", "hatchling", "build", "-t", "wheel"], cwd=project, check=True
    )
    archive = project / (u.STEM + ".zip")
    with ZipFile(archive, "w") as bundle:
        for directory in (wheels, project / "dist"):
            for wheel in sorted(directory.glob("*.whl")):
                bundle.write(wheel, wheel.name)
    manifest = project / (u.STEM + ".json")
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "version": version,
                "platform": u.PLATFORM,
                "python": ">=3.12,<3.13",
                "size": archive.stat().st_size,
                "sha256": u._digest(archive),
            }
        ),
        encoding="ascii",
    )
    return manifest, archive


def exercise(base, wheels):
    root = base / "managed"
    project = base / "Synthetic Δ"
    approved = {}
    releases = []

    def publish(version):
        assets = build(base, wheels, version)
        tag = "v" + version
        for asset in assets:
            approved[tag, asset.name] = u._digest(asset)
        releases.append(
            {
                "tag_name": tag,
                "prerelease": False,
                "draft": False,
                "assets": [{"name": x.name} for x in assets],
            }
        )

    def download(url, path, limit):
        if url == f"https://api.github.com/repos/{u.REPO}/releases?per_page=100&page=1":
            path.write_text(json.dumps(releases), encoding="ascii")
        else:
            tag, name = url.rsplit("/", 2)[1:]
            assert (tag, name) in approved
            shutil.copyfile(base / tag / name, path)
        assert path.stat().st_size <= limit

    def verify(path, tag):
        assert u._digest(path) == approved[tag, path.name]

    launcher = [sys.executable, "-I", "-B", str(root / "launcher.py")]

    def cli(*args):
        output = subprocess.check_output([*launcher, *args, "--json"], cwd=base, timeout=300)
        return json.loads(output)

    def replay(job):
        record = cli("replay", job, "--project", project)
        assert record["result"]["matched"]

    with (
        patch.object(u, "_download", download),
        patch.object(u, "_verify", verify),
        patch.dict(os.environ, {u.ROOT_VAR: str(root)}),
    ):
        publish("0.0.1")
        a = u.bootstrap(root=root)
        assert a["current"] == "0.0.1"
        digest = u._digest(root / "launcher.py")
        old = cli("demo", "--offline", "--project", project)
        assert old["matched"]
        publish("0.0.2")
        candidate = u.update(check=True)
        assert candidate["target"] == "0.0.2"
        b = u.update()
        assert b["current"] == cli("doctor", "--mcp")["version"] == "0.0.2"
        replay(old["original_job"])
        sample = SOURCE / "examples/synthetic.csv"
        new = cli("ingest", sample, "--evidence", "synthetic", "--standard", "--project", project)
        table = new["result"]["table_id"]
        job = cli("fit", table, "--bootstrap", "3", "--seed", "9", "--project", project)
        rollback = cli("rollback")
        assert rollback["current"] == cli("doctor", "--mcp")["version"] == "0.0.1"
        replay(old["refit_job"])
        replay(job["result"]["job_id"])
        assert u._digest(root / "launcher.py") == digest
        print(
            json.dumps(
                {
                    "platform": u.PLATFORM,
                    "fixture_only": True,
                    "versions": [a["current"], b["current"], rollback["current"]],
                    "replays": 3,
                    "same_launcher": True,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", type=Path, required=True)
    if not __debug__:
        parser.error("Run with assertions enabled")
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp).resolve(), parser.parse_args().wheels.resolve())
