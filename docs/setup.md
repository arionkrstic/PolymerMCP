# Local installation and recovery

Use [the quickstart](../README.md) from a writable parent folder. The same commands work in PowerShell and POSIX shells. Keep data **outside** the checkout. `uv sync --locked --no-dev --python 3.12` selects a dedicated `.venv` and checks the shared lock. No global Python packages are changed. Use `uv run --no-sync polymermcp` from the checkout, or use the full executable path from [the Hermes examples](server.md) in another working directory.

### Common problems

- **No compatible wheel:** use native 64-bit CPython 3.12 and the committed `uv.lock`. Check that the architecture matches the operating system. Do not improvise a different solver to replay an old result.
- **Cannot connect:** close the old server. Check `doctor --mcp`, the absolute executable path and project location, then start a new connection. The project must already exist. Never pipe banners or diagnostics into the protocol stream.
- **Import fails:** check the [field definitions](data.md), row numbers, mole fractions and monomer order. If measurements imply negative residual monomer, revisit conversion basis and analytical uncertainty. Do not clip the data.
- **Fit stalled:** check the job and stop competing workers. Use `worker --project DIR` to pick up queued work after a disconnect or expired lease. Preserve failed attempts. Back up the project before any manual intervention.

### Source updates

No release is required for the source install. Stop clients, finish jobs, back up projects and retain the old revision and lock for replay. Check the remote is `https://github.com/arionkrstic/PolymerMCP.git` and you are on `main`. Run `git status --porcelain`. **Stop on any output** or if the branch is not the expected revision. Fetch `origin main`, inspect the changes and compare the commit against the reviewed CI run. Only fast-forward: `git merge --ff-only FETCH_HEAD`. Stop on divergence. Sync again with the locked quickstart command and repeat the doctor check. Reconnect clients. For pip/uv environments not managed by this checkout, install in a separate new environment; never update system Python in place. Managed-release commands apply only to [managed installations](updater.md).

### Remove a source installation

Stop all processes and detach the server in the client. Check the project and backups are outside the checkout. From the checkout root, remove only its disposable virtual environment: `rm -r -- .venv` in a POSIX shell or `Remove-Item -Recurse -LiteralPath .venv` in PowerShell. Keep the source and lock for reproducibility or archive the clean checkout separately. This does not remove shared uv caches or delete projects.
