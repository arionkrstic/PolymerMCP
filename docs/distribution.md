# Linux distribution and replay check

Run from the checkout root **after** the locked Python 3.12 environment is ready and
`uv build` has produced one wheel and one `.tar.gz` sdist in a clean `dist/` directory.
Use the same checkout for the build, `uv.lock` and revision. Keep `uv` on `PATH` and
use a temporary directory outside the checkout. For a Linux CI step:

```sh
PYTHONPATH=src .venv/bin/python -m polymermcp.distribution --dist dist --revision "$(git rev-parse HEAD)"
```

`--dist` defaults to `dist`. `--revision` is required: the caller supplies the full
lowercase 40- or 64-hex commit ID. The harness validates its form, not Git provenance.
It does not build, publish, edit the lock or start a server. Run the normal lock freshness
and `twine check --strict` checks separately.

On success, exit 0 and one JSON object on stdout: `revision`, `wheel_files`,
`sdist_files` (regular files), and `replays` (two matched replays). A failed check
exits 1 with an error code on stderr, for example `{"error":"restore"}`. Argument
syntax errors use argparse's exit 2. Child output, job IDs, fits, paths and archive
member names are not included in the report.

## Artifact contract

`polymermcp.distribution.inspect_distributions(root: Path, dist: Path) -> dict[str, int]`
checks both archives without extracting, installing or running them. Returns
`wheel_files` and `sdist_files` or raises `domain.Problem`.

- Check filenames, project name/version, license expression, Python range and runtime
  requirements against `pyproject.toml`. Check wheel layout, tags, nonempty `RECORD`
  and `polymermcp = polymermcp.cli:main`. Both archives must ship the checkout's
  `__init__.py`, `__main__.py`, `cli.py`, `distribution.py` and `domain.py`.
- The sdist must preserve `pyproject.toml`, `README.md`, `LICENSE`, `examples/synthetic.csv`,
  `schemas/starter.json` and `schemas/tools.json` byte for byte. **Package exactly one
  copy of `examples/synthetic.csv` under `polymermcp/` in the wheel**, named `synthetic.csv`
  (a resource subdirectory is fine). Any package copy in the sdist must also match.
  No other CSVs are expected.
- Reject unsafe paths, links, duplicate names, non-regular payloads, NUL bytes and
  common signs of accidentally bundled private material: local projects, catalogs,
  caches, credentials, logs, home paths and key/token patterns. Limits per archive:
  4,096 members and 32 MiB declared uncompressed data. This is a heuristic check for
  small text-only builds, not an exhaustive privacy review or artifact authentication.
  Only run the installation step on trusted CI builds.

## Installed-wheel check

`main(argv: list[str] | None = None) -> int` runs inspection first. In a fresh external
working directory it creates a venv with the invoking interpreter. `uv export --frozen`
excludes the project and development/default groups; `uv pip sync --require-hashes`
installs only locked binary dependencies. This step uses a temporary cache and may
need network access to public package wheels. The local wheel is installed with
`--no-index --no-deps`. The harness runs `uv pip check` and verifies the interpreter
prefix, package import location and installed version with isolated Python.

Child processes have a temporary home, no inherited Python path or active environment,
one BLAS thread and a 300-second timeout each. The installed console script runs
`doctor --json` and `init`; the venv's `python -I -m polymermcp` runs `demo --offline --json`.
Require `ok: true`, a matched synthetic demo, distinct original/refit job identifiers
and the analytic reference ratios `r1=2`, `r2=0.5` within `0.0001` (see `examples/generate.py`).
Replay the original job, back up its project, move the original aside, restore via the
module to a new directory, then move the backup aside and replay the same ID there.
Both CLI replay responses must have `result.matched: true`. Temporary state is removed
on normal exit and check failures.

For the isolated tests run `python -m pytest -q tests/test_distribution.py`. They use
synthetic archives and record subprocess calls; they do not install dependencies,
contact a registry or demonstrate a successful run on any target OS.
