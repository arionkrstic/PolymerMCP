"""Local-only control plane for managed PolymerMCP installs. See docs/updater.md."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import zlib
from contextlib import contextmanager, suppress
from functools import wraps
from http.client import HTTPException
from itertools import takewhile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from filelock import FileLock, Timeout
from packaging.metadata import parse_email
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from .domain import Problem

REPO = "arionkrstic/PolymerMCP"
WORKFLOW = f"{REPO}/.github/workflows/release.yml"
PLATFORM = sysconfig.get_platform()
if sys.platform == "darwin" and os.uname().machine == "arm64":
    PLATFORM = "macos-arm64"
STEM = f"polymermcp-cp312-{PLATFORM}"
ROOT_VAR = "POLYMERMCP_INSTALL_ROOT"
MAX_BUNDLE = 1024**3
MINIMUM_FREE_GIB = 5
NUMBER = r"(?:0|[1-9][0-9]{0,8})"
SEMVER = re.compile(rf"{NUMBER}\.{NUMBER}\.{NUMBER}(?:-(?:alpha|beta|rc)\.{NUMBER})?")
SHA256 = re.compile("[0-9a-f]{64}")
LAUNCHER = b"""from pathlib import Path
import sys
from polymermcp.updater import _launch
raise SystemExit(_launch(Path(__file__).resolve().parent, sys.argv[1:]))
"""
ENTRY = "from polymermcp.cli import main; raise SystemExit(main())"


def _require(condition, message, code="invalid_release"):
    if not condition:
        raise Problem(code, message)


def _boundary(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Problem:
            raise
        except Timeout as exc:
            raise Problem("busy", "Install lock is held", retryable=True) from exc
        except (
            OSError,
            ValueError,
            TypeError,
            BadZipFile,
            EOFError,
            RuntimeError,
            zlib.error,
            HTTPException,
            subprocess.SubprocessError,
        ) as exc:
            raise Problem(
                "update_failed", "Install operation failed; check files and tools"
            ) from exc

    return call


def _unique_object(pairs):
    data = dict(pairs)
    _require(len(data) == len(pairs), "Ambiguous JSON object")
    return data


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _request(version, channel):
    _require(channel in ("stable", "preview"), "Unknown release channel")
    if version is not None:
        _require(isinstance(version, str) and SEMVER.fullmatch(version), "Invalid release version")
        _require(channel == "preview" or "-" not in version, "Prerelease requires preview channel")


def _select(rows, version, channel):
    _request(version, channel)
    candidates = {}
    for row in rows:
        _require(isinstance(row, dict), "Malformed GitHub release")
        tag = row.get("tag_name")
        if not isinstance(tag, str) or not tag.startswith("v") or not SEMVER.fullmatch(tag[1:]):
            continue
        name = tag[1:]
        pre = "-" in name
        if row.get("draft") is not False or row.get("prerelease") is not pre:
            continue
        if (channel == "stable" and pre) or (version is not None and version != name):
            continue
        _require(name not in candidates, "Ambiguous release")
        candidates[name] = row
    _require(candidates, "No matching published release", "not_found")
    latest = max(candidates, key=Version)
    assets = candidates[latest].get("assets")
    _require(isinstance(assets, list), "Missing release assets")
    names = [item.get("name") for item in assets if isinstance(item, dict)]
    for ext in (".json", ".zip"):
        _require(
            names.count(STEM + ext) == 1, "Missing or ambiguous platform asset", "incompatible"
        )
    return latest


class _Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        _require(
            url.scheme == "https"
            and url.netloc
            in {
                "github.com",
                "release-assets.githubusercontent.com",
                "objects.githubusercontent.com",
            },
            "Unexpected release redirect",
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(url, path, limit):
    request = Request(url, headers={"User-Agent": "PolymerMCP-updater/1"})
    try:
        opener = build_opener(ProxyHandler({}), _Redirects())
        with opener.open(request, timeout=30) as response, path.open("wb") as out:
            while chunk := response.read(1024**2):
                limit -= len(chunk)
                _require(limit >= 0, "Oversize release data")
                out.write(chunk)
    except (OSError, HTTPException) as exc:
        raise Problem(
            "download_failed", "Release or dependency download failed", retryable=True
        ) from exc


def _discover(work, version, channel):
    rows = []
    path = work / "releases.json"
    for page in range(1, 21):
        url = f"https://api.github.com/repos/{REPO}/releases?per_page=100&page={page}"
        _download(url, path, 8 * 1024**2)
        batch = _read_json(path)
        _require(isinstance(batch, list), "Invalid release index")
        rows.extend(batch)
        if len(batch) < 100:
            return _select(rows, version, channel)
    raise Problem("invalid_release", "Incomplete release index")


def _verify(path, tag):
    gh = shutil.which("gh.exe" if os.name == "nt" else "gh")
    _require(gh and Path(gh).is_absolute(), "A trusted gh CLI is required", "provenance")
    assert gh is not None
    ref = f"refs/tags/{tag}"
    proof = path.parent / "provenance.json"
    if not proof.exists():
        _download(
            f"https://github.com/{REPO}/releases/download/{tag}/provenance.json", proof, 4194304
        )
    command = [
        gh,
        "attestation",
        "verify",
        str(path),
        "--repo",
        REPO,
        "--bundle",
        str(proof),
        "--source-ref",
        ref,
        "--cert-identity",
        f"https://github.com/{WORKFLOW}@{ref}",
        "--cert-oidc-issuer",
        "https://token.actions.githubusercontent.com",
        "--predicate-type",
        "https://slsa.dev/provenance/v1",
        "--deny-self-hosted-runners",
    ]
    try:
        subprocess.run(
            command,
            check=True,
            timeout=90,
            cwd=path.parent,
            env=dict(os.environ, GH_HOST="github.com", GH_PROMPT_DISABLED="1"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Problem("provenance", "GitHub publisher verification failed") from exc


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _supports_python(spec):
    if not isinstance(spec, str):
        return False
    constraints = SpecifierSet(spec)
    return bool(constraints) and sys.version.split()[0] in constraints


def _fetch(work, target):
    tag = "v" + target
    base = f"https://github.com/{REPO}/releases/download/{tag}/"
    manifest = work / (STEM + ".json")
    _download(base + manifest.name, manifest, 16384)
    _verify(manifest, tag)
    data = _read_json(manifest)
    _require(
        isinstance(data, dict)
        and set(data) == {"version", "platform", "python", "schema", "size", "sha256"},
        "Invalid release manifest",
    )
    _require(
        type(data["schema"]) is int and data["schema"] == 1 and data["version"] == target,
        "Wrong manifest schema or version",
    )
    _require(
        data["platform"] == PLATFORM
        and sys.implementation.name == "cpython"
        and sys.version_info[:2] == (3, 12)
        and _supports_python(data["python"]),
        "Unsupported platform or Python",
        "incompatible",
    )
    size = data["size"]
    _require(
        type(size) is int and 0 < size <= MAX_BUNDLE and SHA256.fullmatch(data["sha256"]),
        "Invalid bundle metadata",
    )
    bundle = work / (STEM + ".zip")
    _download(base + bundle.name, bundle, size)
    _require(
        bundle.stat().st_size == size and _digest(bundle) == data["sha256"],
        "Release bundle integrity failure",
        "integrity",
    )
    _verify(bundle, tag)
    return _wheels(bundle, target)


def _wheel_metadata(path, name, version):
    # A compatible filename tag does not imply a compatible Requires-Python.
    with ZipFile(path) as wheel:
        entries = [
            e for e in wheel.infolist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", e.filename)
        ]
        _require(
            len(entries) == 1 and entries[0].file_size <= 16 * 1024**2, "Invalid wheel metadata"
        )
        fields, invalid = parse_email(wheel.read(entries[0]))
    _require(
        canonicalize_name(fields.get("name", "")) == name
        and Version(fields.get("version", "")) == version,
        "Wheel metadata does not match filename",
    )
    _require(
        "requires-python" not in invalid
        and ("requires_python" not in fields or _supports_python(fields["requires_python"])),
        "Unsupported wheel Python requirement",
        "incompatible",
    )


def _dependency_plan(records, supported):
    """Validate the whole signed selection before downloading any dependencies."""
    _require(isinstance(records, list) and 0 < len(records) < 512, "Invalid dependency count")
    result = {}
    total = 0
    for item in records:
        _require(
            isinstance(item, dict) and set(item) == {"url", "size", "hash"}, "Invalid wheel record"
        )
        url, size, digest = item["url"], item["size"], item["hash"]
        _require(
            isinstance(url, str)
            and len(url) < 512
            and re.fullmatch(
                r"https://files\.pythonhosted\.org/packages/[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/"
                r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]*\.whl",
                url,
            ),
            "Unexpected wheel origin or name",
        )
        filename = url.rsplit("/", 1)[1]
        _require(not Path(filename).is_reserved(), "Reserved filename")
        _require(
            type(size) is int
            and size > 0
            and isinstance(digest, str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", digest),
            "Invalid wheel size or digest",
        )
        total += size
        _require(total <= MAX_BUNDLE, "Oversize dependencies")
        name, version, _, tags = parse_wheel_filename(filename)
        _require(
            name != "polymermcp" and name not in result and supported.intersection(tags),
            "Duplicate or incompatible wheel",
        )
        result[name] = (version, filename, url, size, digest[7:])
    return result


def _wheels(bundle, target, *, local: Path | None = None):
    # On Windows sysconfig already gives the wheel platform; avoid a redundant WMI query.
    platforms = [PLATFORM.replace("-", "_")] if os.name == "nt" else None
    supported = set(cpython_tags(platforms=platforms))
    supported.update(compatible_tags(interpreter="cp312", platforms=platforms))
    packages = {}
    with ZipFile(bundle) as archive:
        entries = archive.infolist()
        _require(
            len(entries) <= 512 and sum(e.file_size for e in entries) <= MAX_BUNDLE,
            "Oversize wheelhouse",
        )
        plan = {}
        if "dependencies.json" in archive.namelist():
            record = archive.getinfo("dependencies.json")
            _require(
                len(entries) == 2
                and record.orig_filename == record.filename
                and record.file_size <= 262144
                and not (record.flag_bits & 1),
                "Invalid wheel lock",
            )
            plan = _dependency_plan(
                json.loads(archive.read(record), object_pairs_hook=_unique_object), supported
            )
            entries.remove(record)
        for entry in entries:
            filename = entry.filename
            _require(
                entry.orig_filename == filename
                and not (entry.flag_bits & 1)
                and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]*\.whl", filename)
                and not Path(filename).is_reserved(),
                "Expected flat wheelhouse",
            )
            name, version, _, tags = parse_wheel_filename(filename)
            _require(
                name not in packages and supported.intersection(tags),
                "Duplicate or incompatible wheel",
            )
            if name == "polymermcp":
                _require(version == Version(target), "Wrong application wheel")
            dest = bundle.parent / filename
            with archive.open(entry) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            _wheel_metadata(dest, name, version)
            packages[name] = dest
    _require("polymermcp" in packages, "Missing application wheel")
    for name, (version, filename, url, size, digest) in plan.items():
        dest = bundle.parent / filename
        if local is None:
            _download(url, dest, size)
        else:
            # Offline build rehearsal only. Installed updates always use the signed URL.
            shutil.copyfile(local / filename, dest)
        _require(
            dest.stat().st_size == size and _digest(dest) == digest,
            "Dependency integrity failure",
            "integrity",
        )
        _wheel_metadata(dest, name, version)
        packages[name] = dest
    return list(packages.values())


def _python(env):
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _cli(env, *args):
    return [str(_python(env)), "-I", "-B", "-c", ENTRY, *args]


def _run(command, work):
    # No inherited package indexes, Python search paths, project or application profile.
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
    env.update(
        PIP_CONFIG_FILE=os.devnull,
        POLYMERMCP_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    return subprocess.run(
        command,
        cwd=work,
        env=env,
        check=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    ).stdout


def _install(env, wheels, work):
    # Console entry points embed absolute paths: build at the final location, never move it.
    _run([sys.executable, "-I", "-B", "-m", "venv", "--copies", str(env)], work)
    pip = [
        str(_python(env)),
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


def _smoke(env, version, work):
    # Keep the exact SemVer in state and proof refs; Python reports e.g. 0.1.0rc1.
    expected = Version(version)
    result = _run(_cli(env, "--version"), work).decode().strip()
    _require(result and Version(result.split()[-1]) == expected, "Wrong installed version")
    for args in (("doctor", "--mcp", "--json"), ("demo", "--offline", "--json")):
        result = json.loads(_run(_cli(env, *args), work), object_pairs_hook=_unique_object)
        _require(
            isinstance(result, dict)
            and result
            and result.get("ok") is True
            and result.get("mcp_initialized" if args[0] == "doctor" else "matched") is True
            and not result.get("error"),
            "Candidate smoke test failed",
            "smoke_failed",
        )
        if args[0] == "doctor" and "version" in result:
            reported = result["version"]
            _require(
                isinstance(reported, str) and Version(reported) == expected,
                "Candidate smoke test reported a different version",
                "smoke_failed",
            )


def _tree(env):
    digest = hashlib.sha256()
    _require(env.is_dir() and not env.is_symlink() and not env.is_junction(), "Missing environment")
    for path in sorted(env.rglob("*")):
        # venv creates this alias even with --copies on 64-bit Linux.
        if path == env / "lib64" and path.is_symlink() and path.readlink() == Path("lib"):
            continue
        _require(not path.is_symlink() and not path.is_junction(), "Unexpected environment link")
        if not path.is_dir():
            _require(path.is_file(), "Unexpected environment entry")
            digest.update(path.relative_to(env).as_posix().encode() + b"\0")
            digest.update(bytes.fromhex(_digest(path)))
    return digest.hexdigest()


def _root():
    path = Path(os.environ.get(ROOT_VAR, ""))
    _require(path.is_absolute(), f"Set {ROOT_VAR} to a managed install", "unmanaged")
    return path


def _state(root):
    state = _read_json(root / "state.json")
    _require(
        isinstance(state, dict)
        and set(state) == {"schema", "repo", "current", "previous"}
        and type(state["schema"]) is int
        and state["schema"] == 1
        and state["repo"] == REPO,
        "Invalid managed state",
    )
    for key in ("current", "previous"):
        ref = state[key]
        if key == "previous" and ref is None:
            continue
        _require(
            isinstance(ref, dict)
            and set(ref) == {"version", "id", "digest"}
            and SEMVER.fullmatch(ref["version"])
            and re.fullmatch("[0-9a-f]{32}", ref["id"])
            and SHA256.fullmatch(ref["digest"]),
            "Invalid managed reference",
        )
    if state["previous"] is not None:
        _require(
            state["previous"]["id"] != state["current"]["id"]
            and state["previous"]["version"] != state["current"]["version"],
            "Duplicate managed reference",
        )
    return state


def _environment(root, ref):
    return root / "versions" / ref["id"]


def _validated(root, ref):
    env = _environment(root, ref)
    _require(_tree(env) == ref["digest"], "Installed files changed", "integrity")
    return env


def _check_root(root):
    _require(
        root.is_absolute()
        and not root.is_symlink()
        and not root.is_junction()
        and (root / "state.json").is_file()
        and (root / "launcher.py").is_file(),
        "Not a managed install",
        "unmanaged",
    )
    for name in ("versions", "busy", "state.json", "launcher.py", "update.lock"):
        path = root / name
        _require(not path.is_symlink() and not path.is_junction(), "Unexpected managed link")


def _managed_state(root):
    _require((root / "launcher.py").read_bytes() == LAUNCHER, "Invalid managed launcher")
    return _state(root)


def _check_busy(root, current=None):
    # Only a dedicated switch CLI in current may ignore its own process marker.
    # Controller recovery has no marker and must not trust an inherited owner.
    for marker in (root / "busy").iterdir():
        _require(
            current is not None
            and marker.name.startswith("process-")
            and marker.name == os.getenv("POLYMERMCP_SWITCH_OWNER")
            and Path(sys.prefix) == current,
            "An active process or job blocks switching",
            "busy",
        )


@contextmanager
def _locked(root, *, switching=False):
    _check_root(root)
    with FileLock(root / "update.lock", timeout=0):
        state = _managed_state(root)
        if switching:
            _check_busy(root, _environment(root, state["current"]))
        yield state


@_boundary
def _register_job():
    root = _root()
    marker = root / "busy" / ("job-" + uuid4().hex)
    with _locked(root):
        marker.touch(exist_ok=False)
    return marker


@_boundary
def _claim_job(handoff):
    # The parent already registered under update.lock. Keep that marker in place
    # throughout the job, even if a read-only check currently holds the lock.
    root = _root()
    _check_root(root)
    _managed_state(root)
    _require(re.fullmatch("job-[a-f0-9]{32}", handoff), "Invalid worker handoff")
    marker = root / "busy" / handoff
    claim = marker.with_suffix(".claimed")
    claim.touch(exist_ok=False)
    try:
        _require(marker.is_file() and not marker.is_symlink(), "Missing worker handoff")
    except Exception:
        claim.unlink()
        raise
    return marker, claim


@contextmanager
def active_job():
    """Hold a switch inhibitor for the full lifetime of a managed background job."""
    handoff = os.environ.pop("POLYMERMCP_HANDOFF", "")
    markers = _claim_job(handoff) if handoff else (_register_job(),)
    try:
        yield
    finally:
        for marker in markers:
            marker.unlink()


def _command(args):
    # cli.main consumes these common options before parsing the subcommand.
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--project":
            i += 2
        elif arg in ("--json", "--human") or arg.startswith("--project="):
            i += 1
        else:
            return arg
    return None


def _switch_command(args):
    return _command(args) in ("update", "rollback")


def _recover(root, state, args):
    from .cli import _JsonParser, parser

    # Mirror cli.main's common options, then use the controller's command parser.
    # Never dispatch arbitrary commands or reacquire the launcher's lock.
    common = _JsonParser(add_help=False, allow_abbrev=False)
    common.add_argument("--project", type=Path)
    output = common.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--human", action="store_true")
    options, rest = common.parse_known_args(args)
    command = parser(_JsonParser).parse_args(rest)
    _require(command.command == "rollback", "Expected rollback", "invalid_input")
    _check_busy(root)
    result = _rollback_locked(root, state)
    print(json.dumps(result, indent=None if options.json else 2))
    return 0


def _launch(root, args):
    try:
        return _launch_checked(root, args)
    except Problem as exc:
        json_mode = "--json" in takewhile(lambda arg: arg != "--", args)
        print(json.dumps(exc.detail) if json_mode else str(exc), file=sys.stderr)
        return 2


@_boundary
def _launch_checked(root, args):
    with _locked(root) as state:
        try:
            env = _validated(root, state["current"])
        except (Problem, OSError):
            if _command(args) != "rollback":
                raise
            return _recover(root, state, args)
        marker = root / "busy" / ("process-" + uuid4().hex)
        child_env = os.environ.copy()
        child_env[ROOT_VAR] = str(root)
        child_env.pop("POLYMERMCP_SWITCH_OWNER", None)
        child_env.pop("POLYMERMCP_HANDOFF", None)
        if _switch_command(args):
            child_env["POLYMERMCP_SWITCH_OWNER"] = marker.name
        marker.touch(exist_ok=False)
        try:
            process = subprocess.Popen(_cli(env, *args), env=child_env)
        except OSError:
            marker.unlink()
            raise
    try:
        return process.wait()
    finally:
        if process.poll() is not None:
            marker.unlink()


def _commit(root, state):
    path = root / (uuid4().hex + ".tmp")
    out = path.open("x", encoding="utf-8")
    try:
        with out:
            json.dump(state, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(path, root / "state.json")
    except OSError:
        path.unlink(missing_ok=True)
        raise


def _result(root, status, current, target):
    repo_url = f"https://github.com/{REPO}"
    tag = f"v{target}"
    release_url = f"{repo_url}/releases/tag/{tag}"
    result = {
        "status": status,
        "current": current,
        "target": target,
        "tag": tag,
        "package_version": str(Version(target)),
        "launcher": str(root / "launcher.py"),
        "repository": REPO,
        "release_url": release_url,
        "release_notes": release_url,
        "platform": PLATFORM,
        "requires_python": "CPython 3.12",
        "minimum_free_gib": MINIMUM_FREE_GIB,
        "project_migration": "none; only project schema 1 is supported",
    }
    if status in ("available", "verified"):
        # Link to the diff without trusting release body text or fetching more metadata.
        result["changes"] = {
            "scope": "managed core environment",
            "compare_url": f"{repo_url}/compare/v{current}...{tag}",
            "rollback_version": current,
        }
    elif status == "current":
        result["changes"] = {}
    return result


def _online(offline):
    _require(offline is None or type(offline) is bool, "Expected an offline boolean")
    _require(
        not offline and os.environ.get("POLYMERMCP_OFFLINE", "0").lower() in ("0", "false", "no"),
        "Offline: discovery and publisher verification required",
        "offline",
    )


def _upgrade(root, previous, check, dry_run, version, channel):
    current = previous["version"] if previous else None
    candidate = None
    try:
        with TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp)
            target = _discover(work, version, channel)
            if current and Version(target) <= Version(current):
                _require(version is None or target == current, "Use rollback to downgrade")
                return _result(root, "current", current, target)
            if check:
                return _result(root, "available", current, target)
            _require(
                shutil.disk_usage(root).free >= MINIMUM_FREE_GIB * 1024**3,
                f"Free at least {MINIMUM_FREE_GIB} GiB of disk space before updating",
                "disk_space",
            )
            wheels = _fetch(work, target)
            if dry_run:
                return _result(root, "verified", current, target)
            ref = {"version": target, "id": uuid4().hex}
            env = _environment(root, ref)
            env.mkdir()
            candidate = env
            _install(env, wheels, work)
            ref["digest"] = _tree(env)
            _smoke(env, target, work)
        _validated(root, ref)
        _commit(root, {"schema": 1, "repo": REPO, "current": ref, "previous": previous})
    except Exception:
        if candidate is not None:
            # A late error can follow a successful replacement. Only discard a
            # candidate if we can still establish that it was not published.
            with suppress(OSError, ValueError, TypeError):
                if not (root / "state.json").exists() or _state(root)["current"] == previous:
                    shutil.rmtree(candidate, ignore_errors=True)
        raise
    return _result(root, "updated" if previous else "installed", target, target)


@_boundary
def bootstrap(*, root: str | Path, version=None, channel="stable", offline=None) -> dict:
    """Explicitly create a new managed root. Never adopt an existing directory."""
    _request(version, channel)
    _online(offline)
    root = Path(root)
    _require(root.is_absolute() and not root.exists(), "Expected a new absolute install root")
    root.mkdir(mode=0o700)
    try:
        with FileLock(root / "update.lock", timeout=0):
            (root / "busy").mkdir()
            (root / "versions").mkdir()
            with (root / "launcher.py").open("xb") as launcher:
                launcher.write(LAUNCHER)
            return _upgrade(root, None, False, False, version, channel)
    except Exception:
        # Never recursively delete a root: publication may have completed or
        # another writer may have added files since mkdir.
        with suppress(OSError):
            if not (root / "state.json").exists():
                (root / "versions").rmdir()
                (root / "busy").rmdir()
                launcher_path = root / "launcher.py"
                if launcher_path.read_bytes() == LAUNCHER:
                    launcher_path.unlink()
                (root / "update.lock").unlink(missing_ok=True)
                root.rmdir()
        raise


@_boundary
def update(*, check=False, dry_run=False, version=None, channel="stable", offline=None) -> dict:
    """Discover, verify or install a release for the explicitly selected managed root."""
    _require(
        type(check) is bool and type(dry_run) is bool and not (check and dry_run),
        "Use either check or dry_run",
    )
    _request(version, channel)
    root = _root()
    with _locked(root, switching=not (check or dry_run)) as state:
        _online(offline)
        _validated(root, state["current"])
        return _upgrade(root, state["current"], check, dry_run, version, channel)


@_boundary
def rollback() -> dict:
    """Switch to the retained, verified previous environment without using the network."""
    root = _root()
    with _locked(root, switching=True) as state:
        return _rollback_locked(root, state)


def _rollback_locked(root, state):
    previous = state["previous"]
    _require(previous is not None, "No previous install", "no_rollback")
    env = _validated(root, previous)
    with TemporaryDirectory(dir=root) as tmp:
        _smoke(env, previous["version"], Path(tmp))
    _validated(root, previous)
    state["current"], state["previous"] = previous, state["current"]
    _commit(root, state)
    return _result(root, "rolled_back", previous["version"], previous["version"])
