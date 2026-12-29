# Review approved feeds for a composition target

`rank_feeds` compares only the initial feeds you supply. The target is the **cumulative** M1 mole fraction in polymer at a fixed total molar conversion, not the instantaneous incorporation or the residual feed. A review is not an instruction to run a batch.

```python
from polymermcp.target_window import rank_feeds

# Synthetic paired draws, deliberately too few to select a feed.
result = rank_feeds(
    feeds=[0.25, 0.5, 0.75], conversion=0.625, target=0.6, tolerance=0.01,
    draws=[[2, 0.5], [0.5, 2], [2, 0.5]],
)
first = result["ranked"][0]
assert first["f0"] == 0.5 and first["in_tolerance"] == 2
assert result["review_feed"] is None
print(first["fraction_in_tolerance"], result["abstentions"])
```

At `f0=0.5` the three predictions are 0.6, 0.4 and 0.6 to numerical precision. Two of three are within the window. **This fraction is not a calibrated probability of success.** The small sample still gives a comparison, not a selection.

## Inputs and assumptions

- Use one ordered monomer pair in a closed binary batch under the terminal model. Pass the accepted `[r1, r2]` rows from `fit["draws"]` together, in that order. Ratios are finite, dimensionless and nonnegative. Repetitions retain their weight; do not mix marginal draws or repeat one fit to manufacture evidence.
- Supply finite fractions strictly between 0 and 1 for every initial M1 feed, conversion, target and absolute tolerance. A tolerance of 0.01 means one mole percentage point. A hit is `abs(F1_cumulative - target) <= tolerance`, without rounding or clipping.
- Use lists of 1–1,000 feeds and 0–5,000 draws, at most 100,000 feed–draw combinations before removing duplicates. Exact duplicate feeds appear once. No interpolation, extrapolation to new feeds or continuous inverse is performed. Check that the approved grid and conversion are within the fit's applicable range; the draws alone cannot establish this.
- Predictions condition on exact feed and conversion. They omit measurement noise, process variability and model discrepancy. Neither the original bootstrap rejection rate nor independent experimental support can be inferred here.

## Reading the review

`ranked` keeps every alternative. Complete feeds come first, by decreasing hit count then increasing mean absolute deviation. Initial feed breaks display ties only. For incomplete feeds, fewer failures come first. Counts and failure codes remain visible; the composition range and mean and maximum absolute deviations use valid draws only, or are null without any. A failed prediction makes `fraction_in_tolerance` null. `fraction_bounds` counts all failures as misses at one extreme and hits at the other; these are not confidence limits. With no draws, both are null.

`review_feed` is null on abstention. Review requires at least 100 draws, at least two distinct pairs, a complete leading feed with at least half the draws in tolerance, and a predicted composition range wider than 1e-12. Equal hit counts with mean deviations within 1e-12 of the best complete feed are treated as a tie.

For the review decision only, a deviation within `BALANCE_TOL` (absolute `1e-12`) of the tolerance could be a hit or a miss. Count deviations strictly below `tolerance - BALANCE_TOL` as certain hits and those at or below `tolerance + BALANCE_TOL` as possible hits. If the leader can reach half but is not certain to, the result includes `ambiguous_support`. Compare its certain hits with the possible hits of **every complete competitor**. A competitor that could overtake it or tie without a clear mean-deviation advantage for the leader prevents review (`ambiguous_winner`, or `tied_feeds` for a literal tie).

A zero ratio can make a feed stop propagating. Exchanging labels can round a complement to the other side of that cutoff. For review only, treat conversion within `4 * ulp(1.0)` (about `8.9e-16` absolute) of [model exhaustion](kinetics.md#adaptive-inversion) as uncertain. This includes alternation at `2 min(f0, 1-f0)` and one-sided exhaustion, for example `1-(1-f0)²` at `(2, 0)`.

`ambiguous_exhaustion` means the leader could lose completeness or an incomplete rival could become complete and challenge it. All of that rival's failures must be exhaustion contacts. For this comparison only, bound the missing deviations optimistically: alternation gives 0.5; at one-sided exhaustion the polymer contains the entire limiting inventory, allowing one guard width each for inventory and conversion before dividing by conversion. A rival that still loses does not block review. The absolute guard can be conservative at trace conversions; it is not an error bound for the solver.

These decision thresholds do not measure scientific accuracy or calibration. They do not change the displayed ranking, literal hits, fractions or failure bounds. Inspect `abstentions`, the distinct draw count and the other feeds even when the status is `review`.
