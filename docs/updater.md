# Managed PolymerMCP installs

This is a local operator API, not an MCP tool. It only installs published GitHub releases of
`arionkrstic/PolymerMCP`. It does not update a checkout, the controller, an activated venv,
a pip/uv installation, or a project in place. There is no source-build or unsigned fallback.

## Install PolymerMCP

Check that [v0.1.0](https://github.com/arionkrstic/PolymerMCP/releases/tag/v0.1.0) is published. You need native CPython 3.12 with `venv` and `ensurepip`, a current [GitHub CLI](https://cli.github.com/) on PATH, internet access and at least 5 GiB free. No GitHub login is required. Use an empty private working directory and a new install path. Stop if verification fails. The downloads are separate from your projects.

### Linux x86-64 and macOS Apple Silicon

```sh
base=https://github.com/arionkrstic/PolymerMCP/releases/download/v0.1.0
curl -fLSs "$base/install.py" -o install.py &&
curl -fLSs "$base/provenance.json" -o provenance.json &&
gh attestation verify ./install.py --repo arionkrstic/PolymerMCP --bundle provenance.json --source-ref refs/tags/v0.1.0 --cert-identity https://github.com/arionkrstic/PolymerMCP/.github/workflows/release.yml@refs/tags/v0.1.0 --cert-oidc-issuer https://token.actions.githubusercontent.com --predicate-type https://slsa.dev/provenance/v1 --deny-self-hosted-runners &&
python3.12 -I install.py --parent "$HOME/PolymerMCP-app" --tag v0.1.0
```

```sh
polymermcp() { "$HOME/PolymerMCP-app/control/bin/python" -I -B "$HOME/PolymerMCP-app/managed/launcher.py" "$@"; }
polymermcp doctor --mcp
polymermcp demo --offline --project "$HOME/polymer-example" --out "$HOME/polymer-report"
```

### Windows x86-64 (PowerShell)

```powershell
$ErrorActionPreference = 'Stop'
$base = 'https://github.com/arionkrstic/PolymerMCP/releases/download/v0.1.0'
Invoke-WebRequest "$base/install.py" -OutFile install.py -UseBasicParsing -ErrorAction Stop
Invoke-WebRequest "$base/provenance.json" -OutFile provenance.json -UseBasicParsing -ErrorAction Stop
gh attestation verify ./install.py --repo arionkrstic/PolymerMCP --bundle provenance.json --source-ref refs/tags/v0.1.0 --cert-identity https://github.com/arionkrstic/PolymerMCP/.github/workflows/release.yml@refs/tags/v0.1.0 --cert-oidc-issuer https://token.actions.githubusercontent.com --predicate-type https://slsa.dev/provenance/v1 --deny-self-hosted-runners
if ($LASTEXITCODE -ne 0) { throw 'Installer verification failed' }
py -3.12 -I install.py --parent "$HOME\PolymerMCP-app" --tag v0.1.0
if ($LASTEXITCODE -ne 0) { throw 'Installation failed' }
```

```powershell
function polymermcp { & "$HOME\PolymerMCP-app\control\Scripts\python.exe" -I -B "$HOME\PolymerMCP-app\managed\launcher.py" @args }
polymermcp doctor --mcp
polymermcp demo --offline --project "$HOME\polymer-example" --out "$HOME\polymer-report"
```

The function defines a shortcut for this shell. Reuse the function definition in new sessions. Keep `control` and `managed` together. For [Hermes](server.md), use the absolute control Python path as the command with `-I`, `-B`, the absolute launcher path, `serve`, `--project` and your absolute project path as separate arguments. The demo is synthetic. It does not establish experimental performance.

## Updates

A source checkout uses [a separate workflow](setup.md). For a managed installation the operator commands are `polymermcp update --check`, `polymermcp update --dry-run`, `polymermcp update`, `polymermcp update --version 0.1.0`, `polymermcp update --channel prerelease` and `polymermcp rollback`. Here `polymermcp` means the stable controller invocation below. Put `update` or `rollback` first, before `--json`. Allow at least 5 GiB free. Only the core environment is managed. Shut down the server before switching and reconnect afterward. No startup update or project migration is performed.

## Advanced: bootstrap with an existing trusted controller

Start with a **separately trusted**, retained CPython 3.12 controller environment containing
this updater and its dependencies. The base Python must include `venv` and `ensurepip`.
Use a trusted PATH with a current GitHub CLI (`gh`) supporting the verification flags below.
The release carries `provenance.json` for verification. A maintainer token is not required.
Discovery and asset downloads use public HTTPS.

Choose a **new absolute directory** in an existing private local parent, separate from the
controller and every project. Keep the path short on Windows. The following PowerShell
examples assume the controller Python is at the indicated path; substitute local paths.
The first call needs a published release matching the contract below.

```powershell
$control = 'C:\Tools\pm-control\Scripts\python.exe'
$env:POLYMERMCP_INSTALL_ROOT = 'C:\Tools\pm-managed'
& $control -I -B -c "import os; from polymermcp.updater import bootstrap; print(bootstrap(root=os.environ['POLYMERMCP_INSTALL_ROOT']))"
$launcher = Join-Path $env:POLYMERMCP_INSTALL_ROOT 'launcher.py'
& $control -I -B $launcher --version
& $control -I -B $launcher serve --project 'C:\Projects\sample'
& $control -I -B -c "from polymermcp.updater import update; print(update(check=True))"
```

Configure clients with the **controller interpreter** and the stable arguments `-I -B`,
`<root>\launcher.py`, then the normal CLI arguments. Keep that interpreter and launcher in
place. No shell interpolation, PATH modifications, user-site packages or per-version paths
are needed. The launcher sets `POLYMERMCP_INSTALL_ROOT` for the child, preserves stdio and
working directory, and returns its exit code. For direct controller API calls, set the
variable explicitly as above. Bootstrap does not persist any environment settings.

Python signatures (`from polymermcp import updater`):

```text
updater.bootstrap(*, root: str | Path, version=None, channel="stable", offline=None) -> dict
updater.update(*, check=False, dry_run=False, version=None, channel="stable", offline=None) -> dict
updater.rollback() -> dict
```

- `bootstrap` creates a new root only. No implicit adoption or repair of unknown installs.
- `update(check=True)` reports GitHub metadata and asset availability only. **Not** proof of
  authenticity or compatibility. `update(dry_run=True)` verifies both assets and inspects
  the wheel set for a newer release, without installing or executing it. These options are
  mutually exclusive. Both use temporary files and the lock, not a pointer change.
- `update()` installs only a newer release. `version` is an exact bare version, not a URL,
  tag, range or branch. Use rollback for downgrades. `stable` excludes prereleases;
  `--channel prerelease` includes them. Highest supported SemVer wins, not publication order. No silent
  fallback when its assets are missing, invalid or incompatible.
- Discovery, bootstrap and verification refuse `offline=True` or `POLYMERMCP_OFFLINE=1`.
  Only `0`, `false`, `no` or an unset variable permit online access. `offline=False` cannot
  override an offline environment. No previously downloaded bundle is executed as fallback.
- `rollback()` requires no network or gh. It rechecks the previous environment's local
  fingerprint and smoke tests, then swaps current and previous. It can recover from a
  damaged current environment if the state and previous environment are intact.
- Successful calls return a JSON-compatible dict with `status` (`installed`, `current`,
  `available`, `verified`, `updated` or `rolled_back`), `current` (active version after the
  call), `target` (selected version) and `launcher` (absolute path). Failures raise
  `polymermcp.domain.Problem`; use `exc.detail`, not subprocess output, for CLI errors.

## Switching, jobs and recovery

`update.lock` is an exclusive, non-waiting filesystem lock. Launcher startup, job registration
and switching share it. Every running launcher command, including `serve`, has a `busy/`
marker. Stop servers and finish work before switching. A dedicated managed `update`
or `rollback` CLI invocation can exclude only its own process marker. Do not expose these
operations through the server. Detached fits register a handoff marker before launch. Registered workers hold a guard for the lifetime of the job:

```python
with updater.active_job():
    run_job_to_completion()
```

This guard is cooperative. Direct version-interpreter launches or unregistered detached
workers bypass it. It does not enumerate unrelated processes or open project databases.
A killed supervisor can leave a blocking marker. Only after stopping all launchers and
confirming that no worker or job is live, remove that stale marker under `busy/`. Never
remove an in-use lock. If control files are damaged, bootstrap a different fresh root.

Each candidate is a fresh `versions/<random-id>` venv built at its **final path** (entry
points must not move). Installation is wheel-only, local, `--no-index --no-deps`, followed
by `pip check`. Smoke checks run in temporary working and home directories: `--version`
(last token must match), `doctor --mcp --json`, `demo --offline --json` (zero exit, true `ok`,
initialized stdio and matching replay). The wheel must provide `polymermcp.cli:main`. No project
is selected, initialized, backed up, migrated or restored during switching. Project schema
backward compatibility is a release responsibility, not a rollback guarantee.

Only after validation does one flushed, atomic `state.json` replacement publish both
references. Ordinary failures clean up the candidate and retain the prior pointer. Interrupted
operations can leave unreferenced files. There is no automatic garbage collection. Only the
immediately previous version is selectable. The launcher hashes the selected tree before
execution; keep environments immutable. This costs a full environment read. Local fingerprints
detect corruption, **not** an attacker who can rewrite the controller, launcher or state.
Protect those files, the install parent, interpreter and gh with OS permissions.

## Maintainer runbook

1. Review the change on `main`, update the changelog, set the same package version in `pyproject.toml` and `src/polymermcp/__init__.py`, and regenerate `uv.lock`. Commit the three together. A `.dev` build cannot be released.
2. Require green native checks on that exact commit. The build job creates one pure Python wheel and one source archive. All three runners install that same wheel, collect their own locked dependency pins and license inventories, run outside the checkout, and rehearse switching versions. Check the candidate artifacts and license reports for each platform. Dependencies are downloaded from pinned PyPI URLs, not redistributed in the bundle. Inventory flags require human review; an empty list does not establish clearance.
3. Confirm the repository rules protect release tags from replacement and deletion and restrict creation to trusted maintainers. Check `main` still points at the reviewed commit. Push a new matching version tag, never move an existing tag. The policy job requires the GitHub protected-ref flag, which alone cannot establish the ruleset contents.
4. The release workflow repeats native checks, compares all bundles with the same application wheel, and verifies locked wheel identities. A separate job attests the inspected files. Publishing verifies each subject, compares every draft download byte for byte and only then publishes. If it stops, inspect the failed step and any draft. Do not bypass verification, overwrite published assets or reuse a tag for changed code.
5. Independently verify `install.py` against `provenance.json` using the policy below **before running any downloaded Python**. Check the anonymous first install in a new private directory, run the offline demo, reconnect MCP and replay. Record the tested tag, commit, platform, verification and any failed operations. Keep old projects and controllers intact.

`install.py` requires `--parent` (a new absolute path) and `--tag` (including `v`). It creates `control` and `managed` under that parent. It verifies and installs the controller and then bootstraps the named release again under the managed root. Allow space and bandwidth for both environments. On failure inspect the new directory and retry with a fresh path. This is a maintainer test route until a verified public release is available.

## Release workflow contract for the integrator

1. Use `.github/workflows/release.yml` **in `arionkrstic/PolymerMCP`**, on GitHub-hosted
   runners triggered directly by a protected, immutable tag push `refs/tags/vX.Y.Z`. The
   supported SemVer subset is three decimal components with optional `-alpha.N`, `-beta.N`
   or `-rc.N`; each number is 1–9 digits with no leading zero except `0`. No build suffix.
   Match the GitHub `prerelease` flag to the suffix. Match package/CLI versions (PEP 440
   spelling such as `1.2.0rc1` is accepted for the wheel and CLI). Publish a non-draft
   release only when all target artifacts and attestations are ready. The updater pages
   `/repos/arionkrstic/PolymerMCP/releases` (100/page, must finish within 20 pages).
2. On each platform, `python -m polymermcp.release` validates the application wheel and
   sdist and prepares `polymermcp-cp312-P.{zip,json,txt}`. P is `win-amd64`, `macos-arm64`
   or `linux-x86_64`. The ZIP holds only the application wheel and `dependencies.json`: each
   runtime wheel's exact PyPI URL, length and SHA-256 from `uv.lock`. The text file lists
   the same package pins and hashes. No third-party binaries are redistributed. CI installs
   the actual candidate from the matching local wheels. Clients fetch those wheels from
   `files.pythonhosted.org`, verify them, then use pip offline without dependency resolution.
3. Write a UTF-8 JSON object (at most 16 KiB) with **exactly** these fields. Example
   placeholders for size and SHA-256 must be replaced with values over the final ZIP bytes:

   ```json
   {
     "schema": 1,
     "version": "1.2.0",
     "platform": "win-amd64",
     "python": ">=3.12,<3.13",
     "size": 12345,
     "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
   }
   ```

4. Grant the attesting job `id-token: write`, `attestations: write` and `contents: read`;
   give the publishing job `contents: write`. Pin actions to reviewed commits. Generate
   GitHub artifact build provenance (SLSA v1) with **both exact files** as subjects, e.g.
   `actions/attest-build-provenance` with `subject-path` covering both. Upload these same
   unmodified bytes as named GitHub release assets. Do not sign from a branch, a different
   workflow identity or a self-hosted runner. Only pinned PyPI wheel URLs are accepted for dependencies.
5. Before rollout, validate the production gh version and both published subjects using
   the verifier policy below (substitute `<file>` and `<tag>`, including `v`):

   ```text
   gh attestation verify <file> --repo arionkrstic/PolymerMCP --bundle provenance.json
     --source-ref refs/tags/<tag>
     --cert-identity https://github.com/arionkrstic/PolymerMCP/.github/workflows/release.yml@refs/tags/<tag>
     --cert-oidc-issuer https://token.actions.githubusercontent.com
     --predicate-type https://slsa.dev/provenance/v1 --deny-self-hosted-runners
   ```

The updater authenticates the manifest before trusting its fields, checks the bundle length
and SHA-256, then authenticates the bundle before opening it. No installation or candidate
execution precedes these checks. Missing tooling, timeout or verification failure is fatal.
`tests/test_updater.py` replaces transport and attestation verification **only in tests**
with exact synthetic bytes keyed by tag and filename. The offline `benchmarks/upgrade.py` rehearsal uses release-format bundles and dependency lists, a local wheel cache and simulated proof. It checks that missing proof and altered downloads leave the launcher and installed version unchanged. The two-version test runs real local
venvs and small fixture CLIs, not real releases, GitHub authorization or production signing.

## Check the public upgrade path

After both releases are published, maintainers can run the **Public upgrade and rollback** workflow on `main`. It uses an empty GitHub CLI configuration and a temporary install outside the source tree. On each OS it verifies the preview installer against its pinned commit, runs the offline demo, checks and installs 0.1.0, then rolls back. It checks the launcher bytes, MCP initialization and both demo analyses at each version. This test uses public downloads, unlike the offline upgrade fixtures in ordinary CI.
