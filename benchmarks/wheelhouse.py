"""Download only the runtime wheels pinned in uv.lock for this interpreter."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="new directory outside the checkout")
    target = parser.parse_args().target.resolve()
    if target.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Choose a new directory outside the checkout.")
    target.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        lock = Path(tmp) / "requirements.txt"
        env = Path(tmp) / "env"
        subprocess.run(
            [
                "uv",
                "export",
                "--locked",
                "--no-dev",
                "--no-emit-project",
                "--format",
                "requirements-txt",
                "--no-header",
                "-o",
                str(lock),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        subprocess.run([sys.executable, "-I", "-m", "venv", str(env)], check=True)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "download",
                "--only-binary=:all:",
                "--require-hashes",
                "--no-deps",
                "--dest",
                str(target),
                "-r",
                str(lock),
                "-q",
            ],
            check=True,
        )
    print(f"Downloaded {len(list(target.glob('*.whl')))} locked wheels.")


if __name__ == "__main__":
    main()
