"""Run the offline gate on synthetic distributions and real release.build_assets output."""

import hashlib
import io
import json
import tarfile
import tomllib
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from benchmarks import assemble
from polymermcp import release, updater

SHA = "ab" * 20
TARGETS = {"Linux": "linux-x86_64", "macOS": "macos-arm64", "Windows": "win-amd64"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def distributions(root: Path, linux: Path, version: str) -> Path:
    project = f"""[project]
name = "polymermcp"
version = "{version}"
license = "Apache-2.0"
requires-python = ">=3.12,<3.13"
dependencies = ["example[client]==1.0"]
[project.scripts]
polymermcp = "polymermcp.cli:main"
"""
    metadata = f"""Metadata-Version: 2.4
Name: polymermcp
Version: {version}
License-Expression: Apache-2.0
Requires-Python: >=3.12,<3.13
Requires-Dist: example[client]==1.0
""".encode()
    package = {
        f"polymermcp/{name}.py": b"# synthetic\n"
        for name in ("__main__", "domain", "cli", "distribution")
    }
    package["polymermcp/__init__.py"] = f'__version__ = "{version}"\n'.encode()
    package["polymermcp/updater.py"] = Path(updater.__file__).read_bytes()
    package["polymermcp/synthetic.csv"] = b"a,b\n"
    files = {
        **{"src/" + name: value for name, value in package.items()},
        "pyproject.toml": project.encode(),
        "README.md": b"synthetic",
        "LICENSE": b"Apache-2.0",
        "examples/synthetic.csv": package["polymermcp/synthetic.csv"],
        "schemas/tools.json": b"{}",
        "schemas/starter.json": b"{}",
        "uv.lock": (root / "uv.lock").read_bytes(),
    }
    base = f"polymermcp-{version}"
    for name, value in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(value)
    with tarfile.open(linux / f"{base}.tar.gz", "w:gz") as source:
        for name, value in {**files, "PKG-INFO": metadata}.items():
            member = tarfile.TarInfo(f"{base}/{name}")
            member.size = len(value)
            source.addfile(member, io.BytesIO(value))
    wheel = linux / f"{base}-py3-none-any.whl"
    info = f"{base}.dist-info"
    with ZipFile(wheel, "w") as archive:
        for name, value in package.items():
            archive.writestr(name, value)
        archive.writestr(f"{info}/METADATA", metadata)
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        archive.writestr(f"{info}/RECORD", "record")
        archive.writestr(
            f"{info}/entry_points.txt", "[console_scripts]\npolymermcp=polymermcp.cli:main\n"
        )
    return wheel


def locked(filename: str) -> str:
    url = "https://files.pythonhosted.org/packages/aa/bb/" + "c" * 60 + "/" + filename
    return f'{{url = "{url}", hash = "sha256:{digest(b"dep")}", size = 3}}'


@pytest.fixture
def candidate(tmp_path, monkeypatch, request):
    version = getattr(request, "param", "1.2.3rc1")
    tag = "v" + version.replace("rc", "-rc.").replace("a", "-alpha.").replace("b", "-beta.")
    root = tmp_path / "checkout"
    root.mkdir()
    example = "example-1.0-py3-none-any.whl"
    addon = "addon-2.0-cp312-cp312-win_amd64.whl"
    lock = f"""[[package]]
name = "polymermcp"
version = "{version}"
dependencies = [{{name = "example", extra = ["client"]}}]
[[package]]
name = "example"
version = "1.0"
wheels = [{locked(example)}, {locked("example-1.0-cp312-cp312-win_amd64.whl")}]
[package.optional-dependencies]
client = [{{name = "addon", marker = "sys_platform == 'win32'"}}]
[[package]]
name = "addon"
version = "2.0"
wheels = [{locked(addon)}]
"""
    (root / "uv.lock").write_bytes(lock.encode())
    inputs = tmp_path / "candidates"
    linux = inputs / "candidate-Linux"
    linux.mkdir(parents=True)
    (linux / "uv.lock").write_bytes(lock.encode())
    wheel = distributions(root, linux, version)
    deps = tmp_path / "deps"
    deps.mkdir()
    (deps / example).write_bytes(b"dep")
    for runner, platform in TARGETS.items():
        folder = inputs / f"candidate-{runner}"
        folder.mkdir(exist_ok=True)
        if runner == "Windows":
            (deps / addon).write_bytes(b"dep")
        monkeypatch.setattr(updater, "PLATFORM", platform)
        monkeypatch.setattr(updater, "STEM", f"polymermcp-cp312-{platform}")
        release.build_assets(folder, wheel, deps, tomllib.loads(lock), tag[1:])

    def git(command, *, cwd, **kwargs):
        assert cwd == root and command == ["git", "rev-parse", "--verify", "HEAD"]
        return SHA + "\n"

    monkeypatch.setattr(assemble, "ROOT", root)
    monkeypatch.setattr(assemble, "check_output", git)
    return inputs, tmp_path / "out", tag


def run(candidate, *, tag=None, commit=SHA):
    inputs, out, default = candidate
    return assemble.main(
        ["--input", str(inputs), "--out", str(out), "--tag", tag or default, "--commit", commit]
    )


@pytest.mark.parametrize("candidate", ["1.2.3", "1.2.3rc1", "1.2.3a3", "1.2.3b2"], indirect=True)
def test_exact_flat_assets_and_reproducible_checksums(candidate):
    inputs, out, tag = candidate
    originals = {path.name: path.read_bytes() for path in inputs.glob("*/*")}
    assert len(originals) == 12
    assert run(candidate) == 0
    assert {p.name for p in out.iterdir()} == set(originals) | {"SHA256SUMS", "release-index.json"}
    for name, value in originals.items():
        assert (out / name).read_bytes() == value
    hashes = {name: digest(data) for name, data in originals.items()}
    index = (out / "release-index.json").read_bytes()
    assert json.loads(index) == {"schema": 1, "tag": tag, "source_sha": SHA, "sha256": hashes}
    hashes["release-index.json"] = digest(index)
    sums = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
    assert (out / "SHA256SUMS").read_bytes() == sums.encode()
    other = out.with_name("again")
    assert run((inputs, other, tag)) == 0
    assert (other / "SHA256SUMS").read_bytes() == sums.encode()
    assert run(candidate) == 1  # Never replace even a previously verified output.
    assert (out / "release-index.json").read_bytes() == index


def test_matching_candidates_with_stale_updater(candidate):
    inputs, out, tag = candidate
    assert run((inputs, out.with_name("control"), tag)) == 0
    # All three bundles, the wheel and the sdist still agree with each other.
    module = assemble.ROOT / "src/polymermcp/updater.py"
    module.write_bytes(module.read_bytes() + b"\nNEW_BUILD = True\n")
    assert run(candidate) == 1
    assert not out.exists()


def test_cross_platform_zip_creator(candidate):
    inputs, out, _ = candidate
    path = next((inputs / "candidate-Windows").glob("*.zip"))
    with ZipFile(path) as archive:
        entries = [(entry, archive.read(entry)) for entry in archive.infolist()]
    with ZipFile(path, "w") as archive:
        for entry, data in entries:
            entry.create_system = 0
            archive.writestr(entry, data)
    reseal(path)
    assert run(candidate) == 0
    assert (out / path.name).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("commit", [SHA[:12], SHA.upper(), "c" * 40, "x" * 40])
def test_checkout_head_required(candidate, commit):
    assert run(candidate, commit=commit) == 1
    assert not candidate[1].exists()


@pytest.mark.parametrize(
    "tag", ["v1.2.3", "v1.2.3rc1", "v1.2.3-rc.01", "v1.2.3-beta.1", "1.2.3-rc.1"]
)
def test_wrong_tag(candidate, tag):
    assert run(candidate, tag=tag) == 1
    assert not candidate[1].exists()


@pytest.mark.parametrize("candidate", ["1.2.3.dev1"], indirect=True)
def test_dev_build_cannot_be_released(candidate):
    assert run(candidate) == 1
    assert not candidate[1].exists()


@pytest.mark.parametrize("case", ["extra", "missing", "nested", "link", "lock", "sdist", "wheel"])
def test_bad_input_tree(candidate, case):
    inputs, out, _ = candidate
    linux = inputs / "candidate-Linux"
    if case == "extra":
        (inputs / "candidate-extra").mkdir()
    elif case == "missing":
        next((inputs / "candidate-Windows").glob("*.txt")).unlink()
    elif case == "nested":
        (linux / "nested").mkdir()
    elif case == "link":
        path = linux / "uv.lock"
        target = path.rename(inputs.parent / "external")
        try:
            path.symlink_to(target)
        except OSError:
            pytest.skip("symlinks unavailable")
    elif case == "lock":
        (linux / "uv.lock").write_bytes((linux / "uv.lock").read_bytes() + b"\n")
    elif case == "sdist":
        next(linux.glob("*.tar.gz")).write_bytes(b"broken")
    else:
        with ZipFile(next(linux.glob("*.whl")), "a") as wheel:
            wheel.writestr("polymermcp/../unsafe", "bad")
    assert run(candidate) == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("platform", "linux-x86_64"),
        ("version", "1.2.3rc1"),
        ("schema", True),
        ("python", ">=3.12"),
        ("size", 1),
        ("sha256", "0" * 64),
        ("other", "extra"),
    ],
)
def test_strict_manifest(candidate, field, value):
    inputs, out, _ = candidate
    path = next((inputs / "candidate-macOS").glob("*.json"))
    data = json.loads(path.read_bytes())
    data[field] = value
    path.write_bytes((json.dumps(data, sort_keys=True) + "\n").encode())
    assert run(candidate) == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "case",
    [
        "pins",
        "wheel",
        "path",
        "link",
        "extra",
        "trailing",
        "url",
        "size",
        "hash",
        "duplicate",
        "omit",
        "abi",
    ],
)
def test_resealed_bundle_is_not_trusted(candidate, case):
    inputs, out, _ = candidate
    runner = "Windows" if case == "omit" else "macOS"
    bundle = next((inputs / f"candidate-{runner}").glob("*.zip"))
    with ZipFile(bundle) as archive:
        app, deps = archive.namelist()
        wheel = archive.read(app)
        records = json.loads(archive.read(deps))
    pins = bundle.with_suffix(".txt")
    item = records[0]
    if case == "pins":
        pins.write_bytes(pins.read_bytes() + b"\n")
    elif case == "wheel":
        wheel += b"changed"
    elif case == "url":
        item["url"] = item["url"].replace("/aa/", "/bb/")
    elif case == "size":
        item["size"] += 1
    elif case == "hash":
        item["hash"] = "sha256:" + "0" * 64
        pins.write_bytes(f"example==1.0 --hash={item['hash']}\n".encode())
    elif case == "duplicate":
        records *= 2
        pins.write_bytes(pins.read_bytes() * 2)
    elif case == "omit":
        records.pop(0)  # Remove Windows-only transitive dependency and its matching pin.
        pins.write_bytes(pins.read_bytes().split(b"\n", 1)[1])
    elif case == "abi":
        item["url"] = item["url"].replace("py3-none-any", "cp312-cp312-win_amd64")
    with ZipFile(bundle, "w") as archive:
        entry = ZipInfo("../" + app if case == "path" else app)
        if case == "link":
            entry.external_attr = 0o120777 << 16
        archive.writestr(entry, wheel)
        archive.writestr(ZipInfo(deps), json.dumps(records, sort_keys=True))
        if case == "extra":
            archive.writestr("surprise", "bad")
    if case == "trailing":
        bundle.write_bytes(bundle.read_bytes() + b"unexpected")
    reseal(bundle)
    assert run(candidate) == 1
    assert not out.exists()


def reseal(bundle: Path) -> None:
    manifest = bundle.with_suffix(".json")
    data = json.loads(manifest.read_bytes())
    data.update(size=bundle.stat().st_size, sha256=digest(bundle.read_bytes()))
    manifest.write_bytes((json.dumps(data, sort_keys=True) + "\n").encode())
