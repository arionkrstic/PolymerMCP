"""First install only. Independently verify this script with gh attestation verify FIRST.

Use trusted CPython 3.12 and gh on a trusted PATH, and a new directory in a private
local folder: python -I install.py --parent ABS --tag vX.Y.Z[-rc.N]
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import zlib
from contextlib import closing, suppress
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

REPO = "arionkrstic/PolymerMCP"
PLATFORM = sysconfig.get_platform()
if sys.platform == "darwin" and os.uname().machine == "arm64":
    PLATFORM = "macos-arm64"
STEM = f"polymermcp-cp312-{PLATFORM}"
NUMBER = r"(?:0|[1-9][0-9]{0,8})"
TAG = re.compile(rf"v{NUMBER}\.{NUMBER}\.{NUMBER}(?:-(?:alpha|beta|rc)\.{NUMBER})?")
MAX_BYTES = 1024**3
RELEASE_HOSTS = {
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}
WHEEL_URL = re.compile(
    r"https://files\.pythonhosted\.org/packages/[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/"
    r"([a-zA-Z0-9_][a-zA-Z0-9_.]*)-[a-zA-Z0-9_.+]+-(?:[0-9][a-zA-Z0-9_.]*-)?"
    r"[a-zA-Z0-9_.]+-[a-zA-Z0-9_.]+-[a-zA-Z0-9_.]+\.whl"
)
BOOTSTRAP = (
    "import sys; from polymermcp import updater; "
    "updater.bootstrap(root=sys.argv[1], version=sys.argv[2], channel=sys.argv[3])"
)


class InstallError(Exception):
    """A diagnostic safe to show without disclosing paths or subprocess output."""


def _require(condition, message):
    if not condition:
        raise InstallError(message)


def _download(url, dest, limit, digest=None):
    # Handle redirects ourselves: never drain an unbounded redirect response, use a
    # proxy from the environment, or follow a pinned PyPI URL to another host.
    hosts = RELEASE_HOSTS if url.startswith("https://github.com/") else {"files.pythonhosted.org"}
    for _ in range(5):
        parts = urlsplit(url)
        _require(parts.scheme == "https" and parts.netloc in hosts, "Unexpected HTTPS origin")
        target = parts.path + ("?" + parts.query if parts.query else "")
        with closing(HTTPSConnection(parts.netloc, timeout=30)) as connection:
            connection.request("GET", target, headers={"User-Agent": "PolymerMCP-installer/1"})
            with connection.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    url = response.getheader("Location")
                    _require(hosts == RELEASE_HOSTS and url, "Unexpected redirect")
                    continue
                _require(response.status == 200, "Download failed")
                with dest.open("xb") as output:
                    while chunk := response.read(min(limit + 1, 1024**2)):
                        limit -= len(chunk)
                        _require(limit >= 0, "Oversize download")
                        output.write(chunk)
                if digest is not None:
                    _require(limit == 0, "Incomplete download")
                    with dest.open("rb") as stream:
                        actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    _require(actual == digest, "Integrity check failed")
                return
    raise InstallError("Too many redirects")


def _run(command, work, *, timeout=300, gh=None):
    # Do not inherit pip configuration, project roots, tokens or Python search paths.
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "COMSPEC") if k in os.environ}
    for key in (
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
    ):
        env[key] = str(work)
    env.update(PIP_CONFIG_FILE=os.devnull, POLYMERMCP_OFFLINE="1")
    if gh:
        env.update(
            PATH=str(Path(gh).parent),
            GH_HOST="github.com",
            GH_PROMPT_DISABLED="1",
            GH_NO_UPDATE_NOTIFIER="1",
            GH_CONFIG_DIR=str(work / "gh"),
            POLYMERMCP_OFFLINE="0",
        )
    subprocess.run(
        command,
        cwd=work,
        env=env,
        check=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _verify(gh, path, tag):
    ref = f"refs/tags/{tag}"
    _run(
        [
            gh,
            "attestation",
            "verify",
            str(path),
            "--repo",
            REPO,
            "--bundle",
            str(path.parent / "provenance.json"),
            "--source-ref",
            ref,
            "--cert-identity",
            f"https://github.com/{REPO}/.github/workflows/release.yml@{ref}",
            "--cert-oidc-issuer",
            "https://token.actions.githubusercontent.com",
            "--predicate-type",
            "https://slsa.dev/provenance/v1",
            "--deny-self-hosted-runners",
        ],
        path.parent,
        timeout=90,
        gh=gh,
    )


def _unique(pairs):
    data = dict(pairs)
    _require(len(data) == len(pairs), "Duplicate JSON key")
    return data


def _plan(records):
    _require(isinstance(records, list) and 0 < len(records) < 512, "Invalid dependency count")
    wheels = {}
    remaining = MAX_BYTES
    for item in records:
        _require(isinstance(item, dict) and set(item) == {"url", "size", "hash"}, "Invalid pin")
        url, size, digest = item["url"], item["size"], item["hash"]
        if not isinstance(url, str) or len(url) >= 512 or not (match := WHEEL_URL.fullmatch(url)):
            raise InstallError("Invalid wheel URL")
        name = re.sub(r"[_.]+", "-", match[1].lower())
        filename = url.rsplit("/", 1)[1]
        _require(
            name != "polymermcp" and name not in wheels and not Path(filename).is_reserved(),
            "Duplicate or reserved wheel",
        )
        _require(
            type(size) is int
            and 0 < size <= remaining
            and isinstance(digest, str)
            and re.fullmatch("sha256:[0-9a-f]{64}", digest),
            "Invalid wheel size or hash",
        )
        remaining -= size
        wheels[name] = (filename, url, size, digest[7:])
    return wheels.values()


def _fetch(gh, work, tag):
    base = f"https://github.com/{REPO}/releases/download/{tag}/"
    manifest = work / (STEM + ".json")
    bundle = work / (STEM + ".zip")
    _download(base + manifest.name, manifest, 16384)
    _download(base + "provenance.json", work / "provenance.json", 4 * 1024**2)
    _verify(gh, manifest, tag)
    data = json.loads(manifest.read_text("utf-8"), object_pairs_hook=_unique)
    version = tag[1:]
    _require(
        isinstance(data, dict)
        and set(data) == {"schema", "platform", "python", "version", "size", "sha256"}
        and type(data["schema"]) is int
        and data["schema"] == 1
        and data["platform"] == PLATFORM
        and data["python"] == ">=3.12,<3.13"
        and data["version"] == version
        and type(data["size"]) is int
        and 0 < data["size"] <= MAX_BYTES
        and isinstance(data["sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", data["sha256"]),
        "Invalid release manifest",
    )
    _download(base + bundle.name, bundle, data["size"], data["sha256"])
    _verify(gh, bundle, tag)

    # release.build_assets emits exactly these two files; never extract arbitrary names.
    package = version.replace("-rc.", "rc").replace("-alpha.", "a").replace("-beta.", "b")
    app = work / f"polymermcp-{package}-py3-none-any.whl"
    with ZipFile(bundle) as archive:
        entries = archive.infolist()
        _require(
            len(entries) == 2
            and {e.orig_filename for e in entries} == {app.name, "dependencies.json"}
            and not any(e.flag_bits & 1 for e in entries)
            and sum(e.file_size for e in entries) <= MAX_BYTES
            and archive.getinfo("dependencies.json").file_size <= 262144,
            "Invalid release archive",
        )
        plan = _plan(json.loads(archive.read("dependencies.json"), object_pairs_hook=_unique))
        with archive.open(app.name) as src, app.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    wheels = [app]
    for filename, url, size, digest in plan:
        _download(url, work / filename, size, digest)
        wheels.append(work / filename)
    return wheels


def _install(parent, tag):
    _require(
        sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12),
        "Expected CPython 3.12",
    )
    _require(PLATFORM in {"win-amd64", "macos-arm64", "linux-x86_64"}, "Unsupported platform")
    _require(TAG.fullmatch(tag), "Invalid release tag")
    _require(parent.is_absolute() and ".." not in parent.parts, "Expected absolute path")
    _require(os.environ.get("POLYMERMCP_OFFLINE", "0").lower() in ("0", "false", "no"), "Offline")
    executable = "gh.exe" if os.name == "nt" else "gh"
    gh = shutil.which(executable)
    _require(
        gh and Path(gh).is_absolute() and Path(gh).name.lower() == executable,
        "A trusted gh executable is required",
    )

    parent.mkdir(mode=0o700)
    control = parent / "control"
    python = control / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    try:
        with TemporaryDirectory(dir=parent) as tmp:
            work = Path(tmp)
            wheels = _fetch(gh, work, tag)
            # Entry points embed the final path. Never move or adopt an existing venv.
            control.mkdir(mode=0o700)
            _run([sys.executable, "-I", "-B", "-m", "venv", "--copies", str(control)], work)
            pip = [
                str(python),
                "-I",
                "-B",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "--no-input",
            ]
            _run(
                [
                    *pip,
                    "install",
                    "--no-index",
                    "--only-binary=:all:",
                    "--no-deps",
                    "--no-compile",
                    *map(str, wheels),
                ],
                work,
            )
            _run([*pip, "check"], work)
        root = parent / "managed"
        channel = "preview" if "-" in tag else "stable"
        with TemporaryDirectory(dir=parent) as tmp:
            _run(
                [str(python), "-I", "-B", "-c", BOOTSTRAP, str(root), tag[1:], channel],
                Path(tmp),
                timeout=3600,
                gh=gh,
            )
    except BaseException:
        # A late failure may follow publication. Never recursively remove the install.
        with suppress(OSError):
            parent.rmdir()
        raise
    if isinstance(sys.stdout, io.TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"Controller: {python}\nLauncher: {root / 'launcher.py'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    try:
        _install(args.parent, args.tag)
    except InstallError as exc:
        print(f"First install failed: {exc}", file=sys.stderr)
        return 1
    except subprocess.SubprocessError as exc:
        command = getattr(exc, "cmd", [])
        stage = "Managed bootstrap" if "-c" in command else "Controller setup"
        if "attestation" in command:
            stage = "GitHub verification"
        print(f"{stage} failed. No fallback was attempted.", file=sys.stderr)
        return 1
    except FileExistsError:
        print("First install requires a new directory.", file=sys.stderr)
        return 1
    except (OSError, HTTPException, ValueError, RuntimeError, EOFError, BadZipFile, zlib.error):
        print("First install failed. Check the release, gh and install path.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if not sys.flags.isolated:
        sys.exit("Use python -I install.py with a separately verified copy of this script.")
    sys.exit(main())
