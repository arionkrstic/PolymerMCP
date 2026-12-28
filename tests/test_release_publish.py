"""Exercise the final publication gate locally, without a GitHub connection."""

import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest


@pytest.mark.parametrize("changed", ["main", "v0.1.0-rc.1", "neither", "assets"])
def test_publish_after_draft_download(tmp_path: Path, changed: str) -> None:
    bash = shutil.which("bash")
    if not bash or Path(bash).parent.name.lower() == "system32":
        pytest.skip("Release workflow tests require native Bash")
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
    script = workflow.read_text(encoding="utf-8")
    start = script.index("          diff -qr assets roundtrip")
    publish = textwrap.dedent(script[start:])
    (tmp_path / "assets").mkdir()
    (tmp_path / "roundtrip").mkdir()
    if changed == "assets":
        (tmp_path / "roundtrip" / "extra").touch()
    harness = """
set -euo pipefail
GH_REPO=fixture/project
GITHUB_SHA=reviewed
tag=v0.1.0-rc.1
PREVIEW=true
changed=$1
gh() {
  case "$1 $2" in
    "api repos/$GH_REPO/commits/main"|"api repos/$GH_REPO/commits/$tag")
      if [[ ${2##*/} == "$changed" ]]; then echo moved; else echo reviewed; fi ;;
    "release edit")
      [[ $3 == "$tag" && $4 == --draft=false && $5 == --prerelease=true ]] || return 2
      : > published ;;
    *) return 2 ;;
  esac
}
"""
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-c", harness + publish, "test", changed],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        timeout=10,
    )
    assert (result.returncode == 0) == (changed == "neither"), result.stderr
    assert (tmp_path / "published").exists() == (changed == "neither")
