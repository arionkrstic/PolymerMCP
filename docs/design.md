# Design for review

`polymermcp.design` has two independent APIs. Neither runs experiments. All examples
and benchmark values below are synthetic.

## Information for an ordered binary pair

`information(rows: list[dict], r1: float, r2: float, grid: list[dict], draws=None) -> list[dict]`
ranks **one additional observation at a time**, against the same baseline, not a joint
batch. Each row must validate as a domain `Observation` and include a positive `dF`.
The grid must be nonempty. Use mole fractions (`0 <= f0 <= 1`, `0 < X < 1`),
nonnegative ratios, and standard deviations, not variances, for `dF`.

```python
from polymermcp.design import information

ranked = information(
    [
        dict(run_id="a", group="g1", f0=0.2, X=0.2, F=0.2, dF=0.01),
        dict(run_id="b", group="g2", f0=0.8, X=0.2, F=0.8, dF=0.02),
    ],
    1.0, 1.0,
    [dict(f0=f, X=0.4, dF=0.01) for f in (0.3, 0.5, 0.7)],
    draws=[[0.9, 1.1], [1.1, 0.9]],
)
```

Each JSON result has the candidate's `f0`, `X`, `dF` plus:

- `prediction`: cumulative M1 fraction at the nominal ratios via `kinetics.cumulative_many`.
- `uncertainty`: local standard uncertainty of the **mean prediction**, not of a new
  noisy measurement. With gradient row `g`, this is `sqrt(g I^-1 g.T)`.
- `logdet_gain`: natural log determinant difference for adding the candidate.
  With independent Gaussian errors of known SD, `J[i] = g[i]/dF[i]`, `I = J.T @ J`
  for existing observations. The determinant lemma gives
  `log1p((uncertainty / candidate.dF)**2)`. No residual rescaling, refitting,
  group correlation, or uncertainty in feed or conversion is modeled. Do not treat
  correlated aliquots as independent evidence without checking this assumption.
- `rank_before`, `rank_after`, `singular`: numerical identifiability. The baseline
  is singular if fewer than two singular values of J exceed `1e-8` times the largest.
  Then uncertainty and gain are null (no artificial prior). Rank recovery comes first,
  then length of the candidate's weighted gradient projected into the null space;
  for non-recovering ties use total length. A new direction must exceed `1e-8` times
  the larger of the baseline scale and candidate length. Empty rows give rank zero.
- `robustness`: null without draws. Otherwise supply a nonempty list or NumPy matrix
  of fitted `[r1,r2]` pairs. Recompute baseline and candidate gradients at every draw.
  Report `draw_count`, `singular_draws`, `min_rank_after`, `prediction_sd` (population SD),
  `min_logdet_gain` and `mean_logdet_gain`. Rank by worst gain then mean gain.
  If any draw is singular, both gain summaries are null; use worst then mean updated
  rank instead. Nominal rank and score break ties, then input order. Without draws,
  use nominal rank and score alone. Larger scores are better.

Gradients use centered differences with step `cbrt(machine epsilon) * max(1, ratio)`,
second-order forward differences near zero, and SVD rather than inverting the Fisher
matrix. These are local approximations, especially near exhaustion. Invalid data,
kinetic singularities, exhaustion or numerical failures raise `domain.Problem` for
the call; no failed point or draw is silently removed. This path does not use torch.

## Finite campaign

```python
from polymermcp.design import Campaign

c = Campaign(
    "demo",
    [{"id": str(i), "values": {"x": i / 10}, "cost": 2} for i in range(1, 10)],
    parameters={"x": {"lower": 0, "upper": 1, "decimals": 1, "unit": "fraction"}},
    objective="response", direction="maximize", unit="score", cost_unit="credits",
    seed=17, feasible=lambda values: values["x"] <= 0.9,
)
proposal = c.ask()                         # review only; no state transition
v = c.reserve(proposal)                    # after review; no execution
# Synthetic illustration of entering a result supplied by a human:
v = c.tell(proposal["candidate_id"], 0.42, unit="score", reviewer="reviewer_1", version=v)
state = c.snapshot()
```

- `Campaign(campaign_id, candidates, *, parameters, objective, direction, unit,
  cost_unit, seed, feasible=None)` requires a nonempty numeric table, unique IDs,
  a nonnegative integer seed and explicit `minimize` or `maximize`. Use a unique
  campaign ID per instance. Decimal round-half-even (0–12 places) precedes checks
  for inclusive bounds, the optional fixed feasibility predicate and duplicate
  settings. Any violation rejects the table. Units are labels, not conversions;
  cost is nonnegative metadata per candidate, not a budget or acquisition weight.
- `ask(preset="maximin") -> dict` returns a detached, versioned, review-only proposal
  with the rounded values, units, objective, direction, cost, seed and preset.
  It is stable for that preset and version. Pending and completed IDs are excluded.
  No remaining candidates raises `Problem` with code `exhausted`.
- `reserve(proposal) -> int` requires an unmodified current proposal. It moves that
  candidate to pending. `tell(candidate_id, value, *, unit, reviewer, version) -> int`
  accepts a finite human-entered value only once for a pending ID and matching unit.
  Reviewer is an identifier, not authentication. Each success increments the global
  campaign version from zero and invalidates **all** prior proposals. On `stale`,
  review the new state rather than patching a proposal's version.
- `snapshot() -> dict` returns detached campaign ID, version, pending and completed
  records. Record `version` refers to proposal time; completed records also have
  `completed_version`. A lock serializes operations on **one shared in-memory instance**.
  This is not durable storage or cross-process coordination.

`presets() -> dict` reports built-ins and optional BayBE distribution discovery.
The built-ins use a local seeded permutation of sorted IDs for initialization and ties.

| Preset | Selection |
| --- | --- |
| random | Next free ID in the permutation; sampling without replacement. |
| maximin | Maximize minimum Euclidean distance to pending and completed settings, normalized by parameter ranges. |
| optimizer | Maximin until three completed results, then Gaussian process upper confidence bound (standardized signed response, RBF length 0.25, diagonal noise 1e-6, mean + 2 SD). |
| baybe | Optional lazy BayBE discrete BoTorch recommender over the free table; needs two completed results. Uses signed responses to maximize. |

BayBE is not bundled. Distribution presence is not validation of compatibility,
reproducibility or a particular search space. The BayBE adapter seeds Python, NumPy and CPU Torch from the campaign seed and revision, then restores their generator states. Run in a dedicated process: unrelated threads using global generators aren't isolated. Pin dependency versions when comparing replays. Missing/unsupported backends and unknown presets raise
`unavailable`; no substitution or nearest-point rounding of backend output.

## Synthetic replay

With this checkout's `src` on `PYTHONPATH` and BLAS threads limited to one, run
`python benchmarks/design.py`. A complete 11 × 11 table of two smooth synthetic
peaks is evaluated offline by lookup. Only one selected response is revealed per
step. Random, maximin and the **built-in** optimizer share seeds 0–29, initial IDs
and 20 equal-cost evaluations per seed. The script prints mean and median final
simple regret (table maximum minus best observed value) and exact optimum hits.
`run()` returns per-seed IDs and regret trajectories. This checks replay behavior
on one constructed surface, not performance on physical systems or BayBE.

## Optional BayBE comparison

Keep the optional stack in a separate CPU environment. From the root with `src` on `PYTHONPATH`, use `python benchmarks/baybe_replay.py --quick` for a three-step smoke check or omit `--quick` for 30 paired seeds and 20 observations per arm. The first two observations count toward the budget and use maximin in all arms. The BayBE arm calls the discrete BoTorch recommender on the remaining approved points only. A failure stops the run; it never falls back to another algorithm. The JSON includes versions, per-step IDs and simple regret.

On the 121-point synthetic grid, all 30 paired seeds (0–29) completed with 20 distinct approved settings per arm and no feasibility failures. Final regret is the score missed relative to the known maximum. Lower is better. SD is the sample standard deviation across seeds, not a confidence interval.

| Strategy after initialization | Mean regret | SD | Median regret | Found maximum |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.244 | 0.155 | 0.182 | 5/30 |
| Maximin | 0.200 | 0.112 | 0.178 | 4/30 |
| BayBE | 0.129 | 0.166 | 0.000 | 18/30 |

BayBE missed the optimum in 12 runs and had the largest spread. Maximin hit the optimum less often than random despite lower average regret. This comparison describes a single constructed response surface. It cannot tell you which strategy will work best for a polymer system.

Windows benchmark environment: CPython 3.12, BayBE 0.16.0 (Apache-2.0), BoTorch 0.19.0, Torch 2.16.0+cpu, pandas 3.1.2, NumPy 2.5.5 and SciPy 1.18.1. These optional packages are installed separately, outside the release lock. See [BayBE](https://github.com/emdgroup/baybe) for its terms and installation prerequisites.

## Persisting decisions

`polymermcp.journal.CampaignJournal` records proposals, pending decisions and human responses in SQLite. Use `snapshot()` before a change and supply the expected revision and a unique request ID. Keep the revision returned by `pending()` with the experiment. Pass that value as `reservation_revision` to `record()` or `release()`, even if the journal has since advanced. After a candidate is released and approved again, the new reservation requires its own revision. A late result must keep the original revision so the journal can reject it. Review `events()` for the history. For a separate ratio-estimation example, `uv run --locked python examples/ask_tell.py` refits after an independently calculated synthetic observation and replays both fits.
