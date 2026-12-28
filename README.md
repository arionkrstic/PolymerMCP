# PolymerMCP

Estimate two reactivity ratios from binary copolymerization runs, predict composition at a chosen conversion and rank the next measurements from a grid you approve.

[Install PolymerMCP 0.1.0](docs/updater.md#install-polymermcp) or use the locked source setup below. The examples are synthetic. No data leaves the computer during analysis, and no experiment is run.

## Try a complete analysis

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run these commands in PowerShell on Windows or a terminal on macOS or Linux. Setup needs internet access; the demo does not.

```sh
git clone https://github.com/arionkrstic/PolymerMCP.git
cd PolymerMCP
uv sync --locked --no-dev --python 3.12
uv run --no-sync polymermcp doctor --mcp
uv run --no-sync polymermcp demo --offline --project ../polymer-example --out ../polymer-report
```

The demo fits [15 synthetic observations](examples/synthetic.csv), predicts a held-out run and ranks eight choices. It adds an independently calculated observation, refits and replays the original analysis. Expect **r₁ ≈ 2 and r₂ ≈ 0.5**. Open `../polymer-report/report.html` to inspect the fit and residuals. Choose fresh folders for another demo. To try it without keeping any files, omit both `--project` and `--out`.

### Try a single calculation

What initial feed would give a polymer containing 40 mol% M1 at 60% conversion? For a closed binary batch with assumed ratios of 2 and 0.5, try:

```sh
uv run --no-sync polymermcp target --target 0.4 --X 0.6 --r1 2 --r2 0.5 --human
```

The model gives **31.09 mol% M1 in the initial feed**. At 60% conversion, the remaining feed contains 17.73 mol% M1 and newly formed polymer contains 30.12 mol% M1. The 40 mol% target applies to all the polymer formed so far.

[Lab calculators](docs/calculators.md) also check material balance, estimate short sequences, summarize molar mass distributions and interpolate measured conversion curves. See [why the choice of starting feed matters](docs/feed-basis.md) in a published dataset.

### Revisit a fit

List saved tables and fits, newest first. Replace `FIRST` with the original fit's job ID and `SECOND` with the refit's job ID.

```sh
uv run --no-sync polymermcp history --project ../polymer-example
uv run --no-sync polymermcp compare FIRST SECOND --project ../polymer-example
```

Comparison replays both fits and checks that they used compatible settings and related data. A change in a ratio alone doesn't establish an improvement. Add `--json` for full precision or `--human` for a short summary when redirecting output.

To check stored records and files, run `uv run --no-sync polymermcp audit --project ../polymer-example`.

## Analyze your runs

Start with `uv run --no-sync polymermcp template iupac_v1 --out runs.csv`. Replace the synthetic rows with your own observations. For molecular weights, thermal analysis or campaigns, use `sec_v1`, `dsc_v1` or `campaign_v1` instead.

Check the [CSV fields and units](docs/data.md) first. The model assumes a closed batch, constant terminal-model ratios, matched conditions and a fixed monomer order. Fit cumulative M1 mole fraction, not an instantaneous measurement. Do not treat an inconclusive fit as a recipe.

```sh
uv run --no-sync polymermcp init --project ../study
uv run --no-sync polymermcp ingest examples/synthetic.csv --dry-run --standard
uv run --no-sync polymermcp ingest examples/synthetic.csv --project ../study --standard --evidence synthetic
```

Replace `TABLE` with the imported table ID and `JOB` with the job ID from `fit`. The holdout check leaves all of group `g3` out of training, then compares its prediction error with using the initial feed alone.

```sh
uv run --no-sync polymermcp describe TABLE --project ../study
uv run --no-sync polymermcp fit TABLE --project ../study --weighting inverse_variance --bootstrap 200 --seed 1
uv run --no-sync polymermcp holdout TABLE --group g3 --project ../study --weighting inverse_variance --bootstrap 200 --seed 1
uv run --no-sync polymermcp crosscheck TABLE --project ../study --weighting inverse_variance --bootstrap 200 --seed 1
uv run --no-sync polymermcp predict JOB --project ../study --f0 0.2 --X 0.2
uv run --no-sync polymermcp suggest JOB --project ../study --grid examples/grid.json
uv run --no-sync polymermcp export JOB --project ../study --out study-report
uv run --no-sync polymermcp replay JOB --project ../study
```

`crosscheck` leaves out each initial feed in turn, keeping replicates and aliquots together. Compare the model and feed-only mean absolute errors on the same rows. Check the number of rows scored and any inconclusive folds before interpreting the difference. Add `--measurement-error independent_normal` only if independent Gaussian errors and standard `dF` are justified. A bootstrap interval for the mean alone does not measure prediction coverage.

`f1` is residual feed, `F1` is instantaneous incorporation and `F1_cumulative` is the average incorporated so far. A high gain identifies an informative measurement under the assumed model and precision. You decide whether to make it. See [how to add the observation and refit](docs/data.md#record-a-new-observation).

### Python

In the synced environment, no project is needed for the numerical functions:

```python
from polymermcp.kinetics import drift, instant

assert abs(instant(0.4, 2, 0.5) - 4 / 7) < 1e-10
print(drift(0.2, 2, 0.5, [0.2, 0.5]))
```

### Connect or maintain a project

- [Compare results with PolyKin or the IUPAC method, try BayBE or build a short chain with RadonPy](docs/engines.md) in the source preview.
- [Connect Hermes or another MCP client](docs/server.md) to one explicit project. No API key is needed by the server.
- [Back up and restore](docs/data.md#back-up-and-restore), [update safely](docs/updater.md) or [troubleshoot installation](docs/setup.md). Store research outside the checkout.
- [Numerical evidence and limits](docs/validation.md), [kinetics](docs/kinetics.md), [uncertainty](docs/inference.md), [identity](docs/identity.md) and [experimental design](docs/design.md).
- [Local screening](docs/screen.md) and [job protocols](docs/jobs.md) are Python interfaces. There is no validated property model, live simulation service or instrument integration.
- [Architecture](docs/architecture.md), [contributing](CONTRIBUTING.md), [roadmap](CHANGELOG.md) and [license](LICENSE).
