# Audit a local Tg screen

`polymermcp.screen_audit.evaluate(rows, *, seed=1)` returns a retrospective audit, not
predictions for new materials. It accepts a list of 1–1,000 [pinned screening
rows](screen.md#training-json-and-evidence), at most 64 related families per row and an
unsigned 32-bit integer seed. Supply glass transition temperatures in K, number-average
molar mass in g/mol and dimensionless dispersity. Use one `conditions_id` and one source
kind (`authorized` or `simulated`). Don't pool simulations with measurements. The audit
reads no files and doesn't change the rows.

## Try a synthetic check

This Python session uses invented source and family IDs to exercise the split. The
homologues aren't evidence of independent studies or of predictive accuracy. Generate
pins here **only** because these are newly created test inputs. For actual data, check
manifests against trusted intake records instead.

```pycon
>>> from polymermcp import screen
>>> from polymermcp.screen_audit import evaluate
>>> rows = []
>>> for i in range(40):
...     row = dict(record_id=f"r{i:02}", material_id=f"m{i}", family_id=f"f{i}",
...                conditions_id="sim", repeat_smiles="*N" + "C" * (i + 1) + "*",
...                mn_g_mol=10000, dispersity=1.5, tg_K=300)
...     row["source"] = dict(id=f"s{i}", kind="simulated", revision="v1",
...                          evidence_id="recipe", sha256=screen.source_sha256([row]))
...     rows.append(row)
>>> audit = evaluate(rows, seed=1)
>>> audit["test"]["total"], audit["test"]["n"], audit["test"]["abstentions"]
(5, 4, {'outside_training_domain': 1})

```

## What is held out?

The audit calls `screen.train` once. The screen learns preprocessing, domain bounds
and fits on train, selects on tune and sets the interval radius on calibration groups.
The audit checks that the **actual** four folds are nonempty and contain every record
exactly once. No canonical repeat, material ID, source ID, non-null group ID or family
(including related families) may cross folds, even through a chain of links. Fewer than
four independent components, duplicate record IDs, bad pins or mixed evidence raise
`domain.Problem`. Fewer than nine eligible calibration components yield abstentions,
not uncalibrated estimates. See [split and calibration rules](screen.md#evaluation-and-replay).

`split_independent` covers declared links and normalized repeats only. Resolve aliases,
shared batches and repeat-boundary shifts before splitting. Keep the source manifests,
versions, seed and splits private with the inputs. Fix the seed and analysis plan before
looking at test errors; choosing models or seeds using this report spends the holdout.

## Read the denominators

Only test queries go to `screen.predict`. `test`, `by_source` and `by_family` (primary
family only) use the same row-level accounting. Replicates count as rows, not as new
independent components.

- `total` includes all held-out rows in the summary. `n` counts issued intervals;
  `abstained` and `abstentions` give the excluded count and its breakdown by reason.
- `mae_K` and `median_mae_K` compare the issued estimate and the fixed `train_median_K`
  against the **same** `n` observations in kelvin. `median_all_mae_K` uses `total`,
  including abstentions, to show how the comparison changes with the denominator.
- `coverage90` is `covered90 / n`, counting both displayed endpoints as inclusive.
  `mean_width_K` averages upper minus lower over those `n` intervals. When `n` is zero,
  issued-row averages and coverage are `null`, not zero.

The nominal 90% calibration target assumes exchangeable eligible groups. Observed
row coverage doesn't guarantee coverage within families, for new sources or under shift.
Small subgroups and heavy abstention can make the reported errors misleading.
