# Working with observations

Use plain UTF-8 CSV up to 4 MiB. These are header templates; keep the exact spelling and case. Use a period as the decimal separator. For IDs, use 1–96 ASCII letters, digits, underscores or hyphens. Preserve the original files. Inspect the preview with `ingest FILE --format PROFILE --dry-run` before import. The parser checks the entire file and reports offending lines. Import requires `--evidence measured`, `--evidence synthetic` or `--evidence simulated`. These are operator declarations. Keep evidence classes separate. No simulated or synthetic row is a lab result.

### Copolymerization (`iupac_v1`)

```csv
run_id,group,m1_id,m2_id,conditions,f0,X,F,dF
```

See [a complete file](../examples/synthetic.csv) and [its independent generator](../examples/generate.py). `run_id` identifies a batch; give aliquots the same run ID at distinct conversions. A repeated combination of `run_id` and `X` is ambiguous and rejected. Give independent batches distinct IDs. `group` is the independent resampling unit. Keep related runs together. Ordered monomer IDs and conditions must match across a fit. Conditions are an operator-defined label; check temperature, solvent, initiation, reaction history and methods before pooling.

Use fractions, never percentages. `f0` is initial M1 mole fraction. `X` is total molar conversion below one. `F` is cumulative polymer M1 mole fraction. `dF` is uncertainty on F in the same units. Leave unavailable uncertainty blank. Only use `--standard` for known standard uncertainties; inverse-variance weighting and information scoring need positive values. The example assumes 0.01. Ratios do not predict conversion against time, molecular mass or synthesis success.

### Size exclusion chromatography (`sec_v1`)

```csv
sample_id,Mn,Mw,units,method,calibration,standard
```

Provide `g/mol`, `kg/mol`, `Da` or `kDa`. The importer normalizes to g/mol and computes dispersity as Mw/Mn. Require Mw ≥ Mn > 0. Use `conventional` or `absolute` calibration. Record the standard or explicitly state why it does not apply.

### Differential scanning calorimetry (`dsc_v1`)

```csv
sample_id,Tg,units,cycle,rate,criterion,history
```

Supply `K` or `degC`, a positive cycle number and heating rate in K/min. Temperatures are stored in K. Keep `midpoint` and `onset` separate. Include prior conditioning and thermal history.

### Endpoint campaigns (`campaign_v1`)

```csv
candidate_id,run_id,status,group,factors,responses,units,reason,detection_limit
```

Use a unique `run_id` for each experiment, including when appending rows. Replicates can share the candidate ID but need distinct run IDs. Statuses are `pending`, `completed`, `failed` or `censored`. Record an actual response for completed runs, the failure reason for failures and a detection limit for censored runs. Factors, responses and units are preserved as text. This import does not interpret instrument traces or train a model.

## Record a new observation

Review `suggest` results against the approved grid. Add only the actual result, including its uncertainty and independent run and group, to a copy of the full CSV. Keep all previous rows unchanged and in order. Import the expanded file with `ingest FILE --previous TABLE --project DIR --evidence measured --standard` for measured data with standard uncertainties. Use the original evidence class and uncertainty convention. Fit the **new** table ID. The prior fit and its original inputs remain available. The offline demo exercises this with synthetic data only.

## Back up and restore

Stop workers and close the server. From a synced checkout with the example project:

```sh
uv run --no-sync polymermcp backup ../study-backup --project ../study
uv run --no-sync polymermcp restore ../study-backup --project ../restored
uv run --no-sync polymermcp replay JOB --project ../restored
```

Use new destinations. Treat backups as private, including the raw CSV. Only restore trusted snapshots. A replay needs the recorded solver implementation and numerical dependencies. If they differ, use a separate checkout at the historical revision and its locked environment. Preserve both copies when reconciling observations after a software change.
