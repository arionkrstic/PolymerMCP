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

from polymermcp import release
from polymermcp import updater as u
from polymermcp.domain import Problem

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
    lock = tomllib.loads((SOURCE / "uv.lock").read_text("utf8"))
    release.build_assets(project, next((project / "dist").glob("*.whl")), wheels, lock, version)
    return project / (u.STEM + ".json"), project / (u.STEM + ".zip")


def exercise(base, wheels):
    root = base / "managed"
    project = base / "Synthetic Δ"
    files = {}
    approved = {}
    releases = []

    def publish(version):
        manifest, bundle = build(base, wheels, version)
        tag = "v" + version
        for asset in (manifest, bundle):
            files[f"https://github.com/{u.REPO}/releases/download/{tag}/{asset.name}"] = asset
            approved[tag, asset.name] = u._digest(asset)
        with ZipFile(bundle) as archive:
            records = json.loads(archive.read("dependencies.json"))
        urls = [record["url"] for record in records]
        for url in urls:
            files[url] = wheels / url.rsplit("/", 1)[1]
        releases.append(
            {
                "tag_name": tag,
                "prerelease": False,
                "draft": False,
                "assets": [{"name": x.name} for x in (manifest, bundle)],
            }
        )
        return files[urls[0]].name

    def download(url, path, limit):
        if url == f"https://api.github.com/repos/{u.REPO}/releases?per_page=100&page=1":
            path.write_text(json.dumps(releases), encoding="ascii")
        else:
            shutil.copyfile(files[url], path)
        assert path.stat().st_size <= limit

    def verify(path, tag):
        if u._digest(path) != approved.get((tag, path.name)):
            raise Problem("provenance", "Missing or mismatched simulated fixture proof")

    def assert_rejected(code, corrupt=None):
        def faulty_download(url, path, limit):
            download(url, path, limit)
            if path.name == corrupt:
                # Change only the downloaded copy, preserving the expected size.
                with path.open("r+b") as stream:
                    first = stream.read(1)[0]
                    stream.seek(0)
                    stream.write(bytes([first ^ 1]))

        state = (root / "state.json").read_bytes()
        with (
            patch.object(u, "_download", faulty_download),
            patch.object(u, "_install", side_effect=AssertionError("Unverified install")),
        ):
            try:
                u.update()
            except Problem as exc:
                assert exc.detail["code"] == code, exc
            else:
                raise AssertionError("Accepted unverified fixture")
        assert (root / "state.json").read_bytes() == state
        assert u._digest(root / "launcher.py") == digest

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
        dependency = publish("0.0.2")
        candidate = u.update(check=True)
        assert candidate["target"] == "0.0.2"
        with patch.dict(approved):
            del approved["v0.0.2", u.STEM + ".zip"]
            assert_rejected("provenance")
        assert_rejected("provenance", u.STEM + ".json")
        assert_rejected("integrity", u.STEM + ".zip")
        assert_rejected("integrity", dependency)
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
                    "verification": "simulated",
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
