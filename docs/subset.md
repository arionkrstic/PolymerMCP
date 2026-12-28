# Check a local PolyOmics subset before screening

Use this offline check on an authorized, locally prepared [PolyOmics](https://huggingface.co/datasets/yhayashi1986/PolyOmics) subset. It reads the [local interchange](../src/polymermcp/polyomics.py), not an upstream file format. It does not fetch, convert, train on or redistribute data.

```python
from polymermcp.engine_polyomics import example, run

report = run(example())
assert report["synthetic_fixture"] and report["evidence"] == "simulated"
assert report["independent_groups"] == 4 and report["screen_ready"]
print(report["tg_range_K"])  # {'min': 300, 'max': 330}
```

The example builds four **invented** rows and their pins locally. `synthetic_fixture` identifies only that exact demo digest. A false flag does not authenticate other inputs. `evidence` reports the required source declaration, `simulated`, not experimental results or evidence that a simulation was run.

## Supply your own input

Call `run` with exactly three fields:

- `subset_text`: the original UTF-8 JSON array decoded as a string. Preserve whitespace, line endings, row order and number spelling. No paths or URLs. Direct Python intake accepts 1–10,000 records and at most 4 MiB of UTF-8; the general engine input limit is 1 MiB for the entire escaped JSON envelope.
- `sha256`: independently retained lowercase SHA-256 hex of those **exact bytes**, including all manifests. Do not compute the expected digest from an untrusted submission.
- `revision`: the independently recorded immutable revision shared by all sources, 1–96 ASCII letters, digits, `_` or `-`. Moving names such as `main`, `master`, `HEAD` and `latest` are rejected. A local check cannot prove a label is immutable.

Use unique record IDs. Repeat one identical manifest per source: `id`, `kind: "simulated"`, `revision`, `evidence_id` and `sha256`. The **inner** digest is `screen.source_sha256` over that source's rows only, excluding manifests. See [source pinning and grouping](screen.md). Retain attribution, permissions, simulation recipes and trusted pins separately. Hashes verify content, not rights or scientific validity. Invalid rows or pins fail the whole request with `domain.Problem`.

## Interpret the report

Use only one record form per subset. Both require `record_id`, `material_id`, `conditions_id`, `source` and `tg_K` (glass transition, **0 < Tg ≤ 5000 K**). `tg_range_K` gives the observed input extrema, not a prediction interval.

- **Single-repeat rows** also require the [screen fields](screen.md): repeat SMILES, family, number-average molar mass in g/mol and dimensionless dispersity. One condition is required. `screen_compatible` means the format and repeat domain passed. `independent_groups` connects rows transitively by source, material, canonical repeat, family (including related families) or non-null group ID. `screen_ready` additionally requires at least four components. Resolve aliases and related studies yourself; the count cannot prove independence or adequate calibration coverage.
- **Catalog rows** instead supply [architecture, ordered units and stereo](identity.md). `composition` counts explicit rows by architecture; shares are incorporated mole fractions, never feed ratios or percentages. Single-repeat screen rows do not supply explicit compositions. Catalog records, even homopolymers, have `independent_groups: null` and both screen flags false. With multiple conditions the range spans all records and should not be interpreted as a matched comparison.

`distinct_structures` counts canonical repeats for screen rows and registered declarations (including unit order, fractions, architecture and stereo) for catalog rows. `distinct_repeat_units` counts normalized units across those declarations. `duplicate_rows` counts observations after the first per structure, **not** necessarily duplicate measurements. No records are removed. Warnings appear once per issue: `repeated_structures`, `insufficient_groups`, `catalog_only` or `mixed_catalog_conditions`. The report contains counts and intake pins, not a training set or a model.
