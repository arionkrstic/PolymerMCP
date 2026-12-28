# Local Tg screening

The screen abstains if a point estimate is nonfinite or at or below absolute zero. It never clips estimates to force a physical answer. Coverage uses the same inclusive, outward-rounded bounds shown to the user and excludes abstentions. Inspect the abstention count alongside coverage.

For an authorized, locally converted [PolyOmics](https://huggingface.co/datasets/yhayashi1986/PolyOmics) subset, `polymermcp.polyomics.read_subset(raw, revision=revision, sha256=digest)` checks UTF-8 JSON bytes against an independent file digest and fixed revision. Preserve the dataset attribution and individual source manifests. Each source must be simulated. The [interchange definition](../src/polymermcp/polyomics.py) separates ordered composition records from single-repeat training rows. This is not a reader for arbitrary upstream files. Tests use synthetic records only. No dataset is downloaded or redistributed.

```python
from polymermcp import screen

model = screen.train(rows, seed=1)       # list[dict] -> screen.Model
report = model.report                    # JSON-compatible dict, not a saved model
results = screen.predict(model, queries) # list[dict] -> list[dict], in input order
```

This adapter accepts local JSON values only. It reads no files, downloads nothing and
loads no model artifacts. Pass the live fit, not a path, pickle, registry ID or report.
`poly_screen` is not exposed over MCP. Call the Python functions directly. One model covers one `conditions_id`, one evidence kind
and one endpoint: glass transition temperature **in kelvin**. No unit conversions.

## Run from the checkout

Save the training and query arrays below as separate UTF-8 files (up to 4 MiB each). Run `uv run --no-sync polymermcp screen training.json queries.json --json`. The response lists software versions, input digests, validation results and predictions in query order. To include the random forest, install the optional dependencies with `uv sync --locked --group ml` first. An abstention means there is no supported estimate for that query.

## Training JSON and evidence

`rows` is an array. This synthetic example shows one complete one-record source;
training requires at least four independent components across the array.

```json
[
  {
    "record_id": "r01", "material_id": "m01", "conditions_id": "sim1",
    "repeat_smiles": "*CCO*", "mn_g_mol": 12000, "dispersity": 1.5, "tg_K": 310,
    "family_id": "f01", "related_families": ["parent01"], "group_id": "batch01",
    "source": {
      "id": "s01", "revision": "v1", "kind": "simulated", "evidence_id": "generator_v1",
      "sha256": "94da1d0152a1c1976b0b5966223c0ffa217646b75fd3504ef394c319bae75846"
    }
  }
]
```

- Use stable IDs (1–96 ASCII letters, digits, `_` or `-`), unique `record_id` values
  and consistent, globally scoped grouping labels. Only `related_families` (default
  `[]`) and `group_id` (default `null`) are optional. No extra fields, numeric strings,
  booleans as numbers, missing measurements or nonfinite values. Input limits:
  `0 < tg_K <= 5000`, `1 <= mn_g_mol <= 1e9` (number-average molar mass in g/mol),
  `1 <= dispersity <= 100` (Mw/Mn).
- `kind` must be `authorized` or `simulated`. Keep the actual permission/license or
  simulation recipe, seed and revision locally under `evidence_id`. Use one source ID
  per underlying origin, **not** per aliquot or row; repeat its identical manifest.
  Resolve aliases and link related studies/batches before splitting. Evidence references
  are attestations, not automatic verification of rights, provenance or independence.
- Pin each approved subset at intake. `screen.source_sha256(subset)` removes `source`
  from each row of **one** source, sorts by `record_id`, then hashes the UTF-8 bytes of
  Python `json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)`
  with SHA-256. Pin the lowercase hex digest and immutable revision with the evidence.
  Keep integer vs float representations, optional fields and list order unchanged.
  `train` checks the supplied rows against each manifest. Compare the manifests to your
  trusted intake record separately: the checksum is not a signature. Don't regenerate
  expected pins from untrusted input or commit local data or reports.

## Prediction JSON and domain

```json
[{"material_id":"candidate1","conditions_id":"sim1","repeat_smiles":"*CCO*","mn_g_mol":12000,"dispersity":1.5}]
```

Supply 1–200 queries with exactly these five fields. An `ok` row has `material_id`,
`status`, `estimate`, `lower90`, `upper90` and `unit: "K"`. An abstention has only
`material_id`, `status: "abstain"` and `reason`: `invalid_descriptor`, `condition_mismatch`,
`outside_training_domain` or `insufficient_calibration`. Invalid batch, material ID,
model or training data raises `domain.Problem` rather than dropping records.

Use a single connected, sanitized RDKit repeat SMILES (3–512 printable non-space ASCII
characters) with carbon and exactly two terminal, single-bonded `*` attachment sites.
Other supported elements: N, O, S, F, Cl, Br, Si, P. No charges, radicals, atom maps
or isotope labels. Descriptors use the dummy-terminated graph, not a capped molecule:
exact repeat mass (Da), heavy atoms, TPSA (Å²), rotatable bonds, rings, aromatic atoms
per heavy atom and fraction sp³ carbon, plus Mn and dispersity. All elements must have
appeared in training and every descriptor must lie within its training min/max.
This box can admit novel combinations. The model does not infer sequence, processing,
blend composition or equivalence under a shift of the repeat boundary. Encode related
structures explicitly and keep protocol and sample preparation matched. This is a
screening estimate, not an experimental measurement or a physical feasibility check.

## Evaluation and replay

1. Connect rows by shared source ID, material ID, canonical repeat, non-null group ID
   or overlapping sets of `family_id` and `related_families`. Take transitive closure.
   Sort components by SHA-256 of `seed:smallest_record_id` (lexical ID, unsigned 32-bit
   decimal seed). For `G` components allocate `max(1, G//8)` each to test then tune,
   `G//4` to calibrate and the rest to train. Never split a component to fill a fold.
2. Fit means and population standard deviations (constant scale set to 1), bounds,
   element support and baselines on train only. Select lowest tune MAE, breaking ties
   in order: median, ridge (unpenalized intercept, penalty 1), then sklearn random
   forest if installed (100 trees, `random_state=seed`, `n_jobs=1`, otherwise defaults).
   No refit. `baselines` reports diagnostic tune/test MAE and RMSE in K on **all**
   rows, even those outside the deployment domain.
3. For each calibration component with supported rows take their maximum absolute
   error. With `n` such scores, use the 1-based `ceil(0.9 * (n+1))` order statistic
   as the symmetric interval radius in K. Below nine eligible groups (thus fewer than
   36 total groups always fail), abstain. The nominal 90% split-conformal target is
   marginal over exchangeable eligible groups, not a conditional guarantee for each
   polymer, a promise under shift or an assertion of measured 90% coverage.
4. Only then evaluate test. `test` reports issued count `n`, `abstained`, row-level
   `mae_K`, `rmse_K`, empirical `coverage90` (fraction) and `mean_width_K` on issued
   predictions; undefined metrics are `null`. Do not tune using the test report.

For replay, retain the exact inputs, code revision and report (sources, versions,
seed, split record IDs, group counts, training feature statistics, selected baseline,
calibration and metrics). Match the dependency set including optional sklearn, and
limit BLAS/OpenMP to one thread. Versions or hardware can change numerical results.
With this checkout's `src` on `PYTHONPATH`, `python benchmarks/screen.py` times
validation and descriptor extraction for 1,000 distinct synthetic repeats, excluding
startup and input generation. It is a local timing, not a performance guarantee.
