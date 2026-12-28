"""Offline synthetic wheelhouse checks; no dependency downloads or installations."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmarks import licenses

ORIGIN = "https://files.pythonhosted.org/packages/aa/bb/" + "c" * 60 + "/"
INFO = "demo_pkg-1.0.dist-info/"


@pytest.fixture
def wheels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("uv.lock").write_text(
        '[[package]]\nname = "polymermcp"\nversion = "1.2.3"\nsource = { editable = "." }\n',
        encoding="utf-8",
    )
    path = tmp_path / "private-wheelhouse"
    path.mkdir()
    return path


def wheel(wheels, headers="", files=None, name="demo_pkg", metadata=None):
    path = wheels / f"{name}-1.0-py3-none-any.whl"
    if metadata is None:
        metadata = f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n{headers}\n\nPRIVATE BODY"
    with ZipFile(path, "w") as archive:
        if metadata:
            archive.writestr(f"{name}-1.0.dist-info/METADATA", metadata)
        for member, data in (files or {}).items():
            archive.writestr(member, data)
    return path


def lock(path, *, name="demo-pkg", version="1.0", origin=ORIGIN, size=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Path("uv.lock").open("a", encoding="utf-8") as stream:
        stream.write(
            f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
            f'[[package.wheels]]\nurl = "{origin}{path.name}"\n'
            f'hash = "sha256:{digest}"\nsize = {size or path.stat().st_size}\n'
        )
    return digest


def run(wheels, out="inventory.json"):
    return licenses.main(["--wheels", str(wheels), "--out", out])


def test_deterministic_public_inventory(wheels):
    legacy = wheel(
        wheels,
        "License: PRIVATE LEGAL TEXT\n    continued\n"
        "Classifier: License :: OSI Approved :: MIT License\nClassifier: Topic :: PRIVATE",
        {"vendor/lib/COPYING": b"PRIVATE COPYING"},
        name="legacy",
    )
    lock(legacy, name="legacy")
    files = {
        "vendor/nested/ThirdPartyNotices.txt": b"PRIVATE NOTICE",
        INFO + "licenses/lib/BSD.txt": b"PRIVATE TERMS",
        INFO + "licenses/LICENSE": b"PRIVATE LICENSE",
        "demo_pkg/vendor/LICENSE-MIT": b"PRIVATE MIT",
    }
    path = wheel(
        wheels,
        "License-Expression: MIT OR Apache-2.0\nLicense-File: lib/BSD.txt",
        {**files, "demo_pkg/licenses/__init__.py": b"raise RuntimeError('PRIVATE CODE')"},
    )
    digest = lock(path)
    assert run(wheels) == run(wheels, "again.json") == 0
    raw = Path("inventory.json").read_bytes()
    assert raw == Path("again.json").read_bytes()
    assert b"PRIVATE" not in raw and b"private-wheelhouse" not in raw and b"\r" not in raw
    report = json.loads(raw)
    assert report["project_version"] == "1.2.3"
    assert "not legal clearance" in report["scope"]
    modern, old = report["wheels"]
    assert modern["project"] == "demo-pkg" and modern["version"] == "1.0"
    assert modern["filename"] == path.name and modern["url"] == ORIGIN + path.name
    assert modern["sha256"] == digest
    assert modern["license_expression"] == "MIT OR Apache-2.0"
    assert modern["license_classifiers"] == []
    assert modern["license_files"] == [
        {"name": name, "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in sorted(files.items())
    ]
    assert modern["manual_review"]
    assert old["license_expression"] is None
    assert old["license_classifiers"] == ["License :: OSI Approved :: MIT License"]
    assert old["license_files"][0]["name"] == "vendor/lib/COPYING"
    assert "legacy_license" in old["manual_review"]


@pytest.mark.parametrize(
    "headers, reason",
    [
        ("", "missing_expression"),
        ("License-Expression: PRIVATE FREE TEXT", "invalid_expression"),
        ("License-Expression: MIT\nLicense-Expression: ISC", "invalid_expression"),
        ("License-File: absent.txt", "missing_declared_file"),
        ("Classifier: License :: /home/PRIVATE", "invalid_classifier"),
        ("Classifier: License :: MIT\nClassifier: License :: ISC", "multiple_classifiers"),
    ],
)
def test_ambiguous_metadata(wheels, headers, reason):
    lock(wheel(wheels, headers))
    assert run(wheels) == 0
    raw = Path("inventory.json").read_bytes()
    assert b"PRIVATE" not in raw
    entry = json.loads(raw)["wheels"][0]
    assert entry["license_expression"] is None
    assert reason in entry["manual_review"] and "no_license_files" in entry["manual_review"]


def rejected(wheels):
    assert run(wheels) != 0
    assert not Path("inventory.json").exists()


def test_reject_empty_unlocked_and_extra_entries(wheels):
    rejected(wheels)
    path = wheel(wheels)
    rejected(wheels)
    lock(path)
    extra = wheels / "zzz.txt"
    extra.write_text("PRIVATE", encoding="utf-8")
    rejected(wheels)
    extra.unlink()
    extra.mkdir()
    rejected(wheels)


@pytest.mark.parametrize(
    "changes",
    [
        {"size": 1},
        {"name": "other"},
        {"version": "1.1"},
        {"origin": "https://PRIVATE@files.pythonhosted.org/"},
    ],
)
def test_reject_lock_mismatch(wheels, changes, capsys):
    lock(wheel(wheels), **changes)
    rejected(wheels)
    assert "PRIVATE" not in capsys.readouterr().err


def test_declared_legacy_filename_and_mixed_metadata(wheels):
    path = wheel(
        wheels,
        "License-File: terms.txt\nLicense-Expression: MIT\nClassifier: License :: MIT",
        {INFO + "terms.txt": b"PRIVATE"},
    )
    lock(path)
    assert run(wheels) == 0
    entry = json.loads(Path("inventory.json").read_bytes())["wheels"][0]
    assert entry["license_expression"] == "MIT"
    assert entry["license_files"][0]["name"] == INFO + "terms.txt"
    assert entry["manual_review"] == ["mixed_metadata"]


def test_reject_ambiguous_record(wheels):
    path = wheel(wheels)
    lock(path)
    lock(path)
    rejected(wheels)


def test_reject_same_size_tampering(wheels):
    path = wheel(wheels, "License-Expression: MIT")
    lock(path)
    size = path.stat().st_size
    wheel(wheels, "License-Expression: ISC")
    assert path.stat().st_size == size
    rejected(wheels)


@pytest.mark.parametrize(
    "metadata",
    ["", "Name: other\nVersion: 1.0", "Name: demo-pkg\nVersion: 2", "Name: demo-pkg"],
)
def test_reject_bad_identity(wheels, metadata):
    lock(wheel(wheels, metadata=metadata))
    rejected(wheels)


@pytest.mark.parametrize("member", ["../LICENSE", "/NOTICE", "other-1.dist-info/METADATA"])
def test_reject_unsafe_or_ambiguous_archive(wheels, member):
    lock(wheel(wheels, files={member: b"PRIVATE"}))
    rejected(wheels)


def test_reject_duplicate_notice(wheels):
    path = wheel(wheels, files={"LICENSE": b"first"})
    with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("LICENSE", b"second")
    lock(path)
    rejected(wheels)


def test_reject_bad_zip(wheels):
    path = wheel(wheels)
    path.write_bytes(b"not a zip")
    lock(path)
    rejected(wheels)


def test_never_overwrite(wheels):
    lock(wheel(wheels))
    existing = Path("inventory.json")
    existing.write_bytes(b"keep")
    assert run(wheels) != 0
    assert existing.read_bytes() == b"keep"
