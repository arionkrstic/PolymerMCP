"""Check a tag against the release grammar, tagged source and live main ref."""

import os
import re
import tomllib
from pathlib import Path

_COMPONENT = r"(?:0|[1-9][0-9]{0,8})"
_TAG = re.compile(
    rf"v({_COMPONENT}\.{_COMPONENT}\.{_COMPONENT})(?:-(alpha|beta|rc)\.({_COMPONENT}))?"
)


def check_tag(tag: str, version: str, tagged: str, main: str, protected: str) -> bool:
    """Return the GitHub prerelease flag or refuse to continue."""
    if protected != "true" or not re.fullmatch("[0-9a-f]{40}", tagged) or tagged != main:
        raise ValueError("Use a protected tag at the current main commit")
    match = _TAG.fullmatch(tag)
    if not match:
        raise ValueError("Unsupported release tag")
    number, phase, serial = match.groups()
    if phase:
        number += {"alpha": "a", "beta": "b", "rc": "rc"}[phase] + serial
    if number != version:
        raise ValueError("Tag does not match the package version")
    return bool(phase)


if __name__ == "__main__":
    package = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]
    preview = check_tag(
        os.environ["GITHUB_REF_NAME"],
        package["version"],
        os.environ["GITHUB_SHA"],
        os.environ["MAIN_SHA"],
        os.environ["GITHUB_REF_PROTECTED"],
    )
    print("preview=" + str(preview).lower())
