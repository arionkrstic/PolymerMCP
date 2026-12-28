"""After publication, exercise the real anonymous GitHub RC-to-stable path."""

import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO = "arionkrstic/PolymerMCP"
TAG = "v0.1.0-rc.1"
REV = "dcdbfb75b167d9c8568c5c46445c9b591883644b"
STABLE = "0.1.0"


def environment(work):
    env = os.environ.copy()
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH"):
        env.pop(key, None)
    env.update(GH_CONFIG_DIR=str(work / "gh"), GH_PROMPT_DISABLED="1")
    return env


def exercise(cli, launcher):
    original = launcher.read_bytes()
    project = "sample project"

    def check(expected):
        if launcher.read_bytes() != original or cli("doctor", "--mcp")["version"] != expected:
            raise RuntimeError("Unexpected launcher or running version")
        for key in ("original_job", "refit_job"):
            if cli("replay", demo[key], "--project", project)["result"]["matched"] is not True:
                raise RuntimeError(f"{key} failed replay on {expected}")
        print(expected, "MCP initialization and both replays passed", flush=True)

    demo = cli("demo", "--offline", "--project", project)
    if demo["matched"] is not True:
        raise RuntimeError("Initial demo failed replay")
    check("0.1.0rc1")
    for flag, status in (("--check", "available"), ("--dry-run", "verified")):
        plan = cli("update", flag, "--version", STABLE)
        if plan["status"] != status or plan["target"] != STABLE:
            raise RuntimeError("Pinned release missing or unverified")
    if cli("update", "--version", STABLE)["current"] != STABLE:
        raise RuntimeError("Update failed")
    check(STABLE)
    if cli("rollback")["current"] != TAG[1:]:
        raise RuntimeError("Rollback failed")
    check("0.1.0rc1")


def main():
    print(platform.system(), platform.machine(), platform.python_version(), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        env = environment(work)
        parent = work / "app"
        launcher = parent / "managed" / "launcher.py"
        control = parent / "control" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            return subprocess.run(
                args, cwd=work, env=env, stdout=subprocess.PIPE, timeout=900, check=True
            ).stdout

        def cli(*args):
            return json.loads(run(control, "-I", "-B", launcher, *args, "--json"))

        base = f"https://github.com/{REPO}"
        for name in ("install.py", "provenance.json"):
            with urllib.request.urlopen(f"{base}/releases/download/{TAG}/{name}", timeout=90) as r:
                if not r.geturl().startswith("https://"):
                    raise RuntimeError("Insecure download")
                (work / name).write_bytes(r.read(8_000_000))
        ref = f"refs/tags/{TAG}"
        run(
            "gh",
            "attestation",
            "verify",
            "./install.py",
            "--repo",
            REPO,
            "--bundle",
            "provenance.json",
            "--source-ref",
            ref,
            "--source-digest",
            REV,
            "--cert-identity",
            f"{base}/.github/workflows/release.yml@{ref}",
            "--cert-oidc-issuer",
            "https://token.actions.githubusercontent.com",
            "--predicate-type",
            "https://slsa.dev/provenance/v1",
            "--deny-self-hosted-runners",
        )
        run(sys.executable, "-I", "install.py", "--parent", parent, "--tag", TAG)
        exercise(cli, launcher)


if __name__ == "__main__":
    main()
