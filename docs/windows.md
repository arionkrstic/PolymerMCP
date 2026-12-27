# Native Windows quickstart

Use a **fresh integrated checkout** with `uv.lock`, the CLI and `polymermcp.__main__`.
Use local storage, native CPython 3.12 and `uv` (not WSL). Put the checkout itself in a
short path containing both a space and a non-ASCII character so the **installed launcher**
is covered too. Do not move a populated virtual environment.

Open a fresh `pwsh -NoProfile` session. Substitute the absolute checkout path below.
These settings last only in this shell; no activation, profile, execution-policy or global
PATH change is needed. `sync` populates the checkout's `.venv` from the existing lock;
it may need package downloads. For an already populated uv cache, add `--offline` to sync.

```powershell
$root = (Resolve-Path -LiteralPath 'C:\work\Polymer Δ').Path
Set-Location -LiteralPath $root
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root '.venv'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = $env:VECLIB_MAXIMUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
uv sync --frozen --python 3.12 --no-python-downloads
if ($LASTEXITCODE -ne 0) { throw 'Frozen sync failed' }
$python = Join-Path $root '.venv\Scripts\python.exe'
$cli = Join-Path $root '.venv\Scripts\polymermcp.exe'
& $python -m pytest -q tests/test_windows.py
if ($LASTEXITCODE -ne 0) { throw 'Windows tests failed' }
& $python -m polymermcp.windows --workdir $root --entrypoint $cli
if ($LASTEXITCODE -ne 0) { throw 'Installed Windows probe failed' }
```

`--workdir` must be an existing absolute directory. `--entrypoint` is an absolute trusted
`.exe`; omit it to use `polymermcp.exe` beside the running Python. The Python API is
`polymermcp.windows.run(*, workdir: Path, entrypoint: Path) -> dict`. The module prints
one JSON report: expect `{"ok": true, "unicode_spaced_entrypoint": true}` and exit 0.
A false second field means the project and scratch paths were exercised but **not** a
Unicode-and-space launcher path. Require both for that coverage. Probe failures exit 1
with `ok: false` and `error` (a `domain.Problem` detail); argument syntax errors exit 2.
Non-Windows hosts cannot report native success.

## What runs

The harness creates a fresh Unicode-and-space child of `--workdir` and removes it on
exit. It passes absolute paths as distinct arguments, without a shell. Child processes
get a System32-only PATH, isolated home and temp variables, UTF-8, one BLAS thread,
`POLYMERMCP_OFFLINE=1` and **no** inherited `PYTHONPATH`. This tests the installation,
not an import from the caller's working directory. It is not a network sandbox.

- Check a missing executable and an actual Windows sharing violation during updater
  pointer publication. Check the old bytes, temporary-file cleanup and unlocked retry.
- Require `doctor --json` to return `ok: true` through both launchers. Run `init`,
  `demo --offline --json` and `replay` against the fresh project. Check synthetic evidence,
  finite `r1` and `r2`, both job IDs, `matched: true` and replay's `result.matched: true`.
- Start `serve`, send CRLF-framed MCP initialization and `tools/list`, verify
  `poly_capabilities`, then close stdin and require clean exit. Back up to a new directory,
  restore to another and replay the original job through `python -m polymermcp`.
- Each command has a 120-second timeout. A Windows Job Object contains the suspended
  launcher before it starts. Surviving descendants fail the probe and are terminated;
  a host policy that prevents job assignment is a failure, not a skip. Child output and
  paths are not copied into error reports.

`tests/test_windows.py` runs separately without an integrated CLI. It checks the command
contract with synthetic replies, UTF-8 BOM/CRLF CSV, real SDK stdio discovery, timeouts,
worker cleanup and upgrade failures. It runs the updater's `bootstrap`/`update` logic
against synthetic trees with test-only replacements for discovery, fetching, installation
and smoke checks. Missing verifier, rejected candidate and locked pointer cases must keep
both versions and their digests intact. No installed release, GitHub access, signing or
real upgrade is tested. See [updater.md](updater.md) for the managed release procedure.

## Manual CLI example

In the same shell, use new paths for every run. These commands retain the synthetic
project and backup, unlike the harness. Stop if a command returns nonzero.

```powershell
$project = Join-Path $root 'Trial α'
$backup = Join-Path $root 'Trial backup α'
$restored = Join-Path $root 'Trial restored α'
& $cli doctor --json
& $python -m polymermcp doctor --json
& $cli init --project $project
$demo = & $cli demo --offline --project $project --json | ConvertFrom-Json
& $cli replay $demo.original_job --project $project --json
& $cli backup $backup --project $project
& $cli restore $backup --project $restored
& $python -m polymermcp replay $demo.original_job --project $restored --json
```

For [MCP stdio](server.md), use `$cli` as the client's absolute command and pass
`serve`, `--project`, `$project` as three arguments. `& $cli serve --project $project`
waits for protocol input until EOF; it is not an interactive prompt.
