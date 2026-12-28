"""Inventory a wheelhouse.py directory offline, from the checkout root.

python benchmarks/licenses.py --wheels DIR --out NEW.json

Checks the supplied subset against uv.lock, not dependency closure or platform
compatibility. Never extracts, imports or installs wheel contents.
"""

import argparse
import hashlib
import json
import re
import stat
import sys
import tomllib
import zlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from packaging.licenses import InvalidLicenseExpression, canonicalize_license_expression
from packaging.metadata import parse_email
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

# Same public wheel origin and path shape as updater._dependency_plan.
PUBLIC_WHEEL = re.compile(
    r"https://files\.pythonhosted\.org/packages/[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/"
    r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]*\.whl"
)
NOTICE = re.compile(r"licen[cs]es?|notices?|copying|copyright", re.IGNORECASE)
CLASSIFIER = re.compile(r"License :: [A-Za-z0-9][A-Za-z0-9 .,+()'&:_-]*(?:/[A-Za-z0-9 ._-]+)?")


def _members(archive: ZipFile) -> set[str]:
    names = set()
    for entry in archive.infolist():
        name = entry.filename
        if (
            name != entry.orig_filename
            or name in names
            or not name.isprintable()
            or ":" in name
            or "\\" in name
            or any(part in ("", ".", "..") for part in name.removesuffix("/").split("/"))
            or stat.S_ISLNK(entry.external_attr >> 16)
        ):
            raise ValueError("Unsafe archive member")
        names.add(name)
    return {name for name in names if not name.endswith("/")}


def _notices(archive: ZipFile, names: set[str], declared: set[str]) -> list[dict[str, str]]:
    files = []
    for name in sorted(names):
        *parents, leaf = name.split("/")
        # A Python package can itself be named "licenses" (e.g. packaging.licenses).
        document = not leaf.lower().endswith((".py", ".pyi", ".pyc", ".so", ".pyd"))
        matched = NOTICE.search(leaf) or any(NOTICE.fullmatch(part) for part in parents)
        if name in declared or (document and matched):
            with archive.open(name) as stream:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: stream.read(65536), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
            files.append({"name": name, "sha256": digest})
    return files


def _metadata(archive: ZipFile, project: str, version: Version) -> dict:
    names = _members(archive)
    (member,) = [n for n in names if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
    info = member.split("/")[0]
    dist, release = info.removesuffix(".dist-info").rsplit("-", 1)
    raw, unparsed = parse_email(archive.read(member))
    if (
        canonicalize_name(dist) != project
        or Version(release) != version
        or canonicalize_name(raw["name"], validate=True) != project
        or Version(raw["version"]) != version
    ):
        raise ValueError("Inconsistent wheel metadata")

    review = []
    expression = raw.get("license_expression")
    if "license-expression" in unparsed:
        expression = None
        review.append("invalid_expression")
    elif expression:
        try:
            expression = canonicalize_license_expression(expression)
            if " OR " in expression or "LicenseRef-" in expression:
                review.append("license_choice_or_reference")
        except InvalidLicenseExpression:
            expression = None
            review.append("invalid_expression")
    else:
        expression = None
        review.append("missing_expression")
    if "license" in raw or "license" in unparsed:
        review.append("legacy_license")  # Free text can contain entire license documents.

    labels = {c for c in raw.get("classifiers", []) if c.startswith("License :: ")}
    classifiers = sorted(c for c in labels if CLASSIFIER.fullmatch(c))
    if len(classifiers) > 1:
        review.append("multiple_classifiers")
    if expression and classifiers:
        review.append("mixed_metadata")
    if len(classifiers) != len(labels) or "classifier" in unparsed:
        review.append("invalid_classifier")

    # PEP 639 places declared paths under licenses/; older wheels used dist-info/.
    declared = set()
    for path in raw.get("license_files", []):
        matches = names.intersection({f"{info}/licenses/{path}", f"{info}/{path}"})
        if not matches:
            review.append("missing_declared_file")
        declared.update(matches)
    if "license-file" in unparsed:
        review.append("invalid_declaration")
    files = _notices(archive, names, declared)
    if not files:
        review.append("no_license_files")
    elif len(files) > 1:
        review.append("multiple_license_files")
    return {
        "license_expression": expression,
        "license_classifiers": classifiers,
        "license_files": files,
        "manual_review": sorted(set(review)),
    }


def _inspect(path: Path, package: dict, record: dict) -> dict:
    project, version, _, _ = parse_wheel_filename(path.name)
    details = path.lstat()
    if (
        project == "polymermcp"
        or project != canonicalize_name(package["name"], validate=True)
        or version != Version(package["version"])
        or not PUBLIC_WHEEL.fullmatch(record["url"])
        or not stat.S_ISREG(details.st_mode)
        or type(record["size"]) is not int
        or details.st_size != record["size"]
    ):
        raise ValueError("Unexpected wheel or lock record")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if record["hash"] != "sha256:" + digest:
            raise ValueError("Wheel differs from uv.lock")
        stream.seek(0)
        with ZipFile(stream) as archive:
            metadata = _metadata(archive, project, version)
    return {
        "project": project,
        "version": str(version),
        "filename": path.name,
        "url": record["url"],
        "sha256": digest,
        **metadata,
    }


def inventory(wheels: Path) -> dict:
    with Path("uv.lock").open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    locked = {}
    project_version = None
    for package in packages:
        if package["name"] == "polymermcp":
            project_version = str(Version(package["version"]))
        for record in package.get("wheels", []):
            filename = record["url"].rsplit("/", 1)[-1]
            if filename in locked:
                raise ValueError("Ambiguous wheel in uv.lock")
            locked[filename] = (package, record)

    paths = sorted(wheels.iterdir(), key=lambda path: path.name)
    records = [_inspect(path, *locked[path.name]) for path in paths]
    if not records or len({r["project"] for r in records}) != len(records):
        raise ValueError("Empty wheelhouse or duplicate project")
    return {
        "schema": 1,
        "project_version": project_version,
        "scope": (
            "Supplied wheels only; metadata and filename matches, not legal clearance. "
            "Manually review all licenses, notices and bundled libraries before redistribution."
        ),
        "wheels": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = json.dumps(inventory(args.wheels), sort_keys=True, indent=2)
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(report + "\n")
    except (OSError, BadZipFile, zlib.error, KeyError, ValueError, TypeError, RuntimeError):
        print("Check uv.lock, wheelhouse contents and new inventory path.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
