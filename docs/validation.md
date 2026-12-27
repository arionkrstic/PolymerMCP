# Validation evidence

These are software checks, analytical references and synthetic benchmarks only. No prospective or measured batch, device, equilibrium density or polymer property has been validated. Replicate these checks from the locked [development environment](../CONTRIBUTING.md). Use one thread for BLAS, OpenMP and MKL when comparing timings. Times are individual observations, not throughput guarantees.

### Composition and inference

- The [demo](../src/polymermcp/demo.py) fits five initial feeds with three conversion levels each. Its noiseless reference uses an analytic balance rather than the numerical solver. The fit recovered (2, 0.5) to within 0.1% in both components. At held-out initial feed 0.2 and conversion 0.2 the fit predicted cumulative 0.313708499, instantaneous 0.292893219 and remaining feed 0.171572875. The independent cumulative result was 0.313708499. These are distinct fractions.
- `uv run --locked python benchmarks/inference.py`: synthetic noise seed 17, ten independent groups, 30 observations, 200/200 grouped resamples accepted with seed 1. Estimated ratios 2.00198 and 0.50577; marginal percentile intervals (95%) [1.89288, 2.10998] and [0.47889, 0.53173]. Training RMSE 0.00438 mole fraction; weighted SSE 35.96052. Elapsed 1.23 s on a Windows x86-64 Ryzen 5 5600X. Percentiles describe synthetic group resampling, not joint coverage, model error or uncertainty on an experimental outcome.
- [Independent numerical comparison](inference.md): the IUPAC-style lagged calculation missed both targets at step 0.001. At step 0.00001 it differed by 0.00000713 maximum cumulative fraction and 0.00235% in weighted objective. This is a separate balance computation, not certification by IUPAC. The comparison with PolyKin-style integration also depended on tolerances. Keep the failing default-step comparisons visible.
- `uv run --locked python benchmarks/information.py`: 100 synthetic observations, 57 candidates, no resampled draws. At assumed standard uncertainty 0.01 the top point was f0=0.15 and X=0.1, log-determinant increase 0.06185, 0.00241 s on the same CPU. This is a local design criterion, not evidence that the run will succeed.

### Endpoint and descriptor benchmarks

`uv run --locked python benchmarks/design.py` compares 30 paired seeds (0–29), 20 observations each, on the same complete synthetic table. Lower final regret is better. Entries are means and sample standard deviations across seeds.

| Method | Final regret | Optimum reached |
| --- | ---: | ---: |
| Random | 0.22266 ± 0.16566 | 7/30 |
| Maximin | 0.18675 ± 0.09608 | 4/30 |
| Built-in Gaussian process | 0.01172 ± 0.06419 | 29/30 |

Maximin reached the optimum less often than random. The built-in optimizer missed once. BayBE and BoTorch were not evaluated here. `uv run --locked python benchmarks/screen.py` produced 1,000 nine-feature vectors in 0.369 s on the Windows CPU. This does not validate a Tg predictor. No external measurements, databases or checkpoints are distributed.

### Platform evidence

[Native run for efd5b2c](https://github.com/arionkrstic/PolymerMCP/actions/runs/52170174577) tested the installed distribution outside the repository, the offline demo and stdio. Windows ran 512 tests. macOS arm64 ran 504, skipping eight Windows-only cases. `uv run --locked python benchmarks/native.py` samples combined resident memory; short peaks may be missed and shared pages counted more than once. The macOS runner identified itself as Apple M1 (Virtual), 7,516,192,768 bytes RAM. The demo sampled 84,885,504 bytes peak in 0.879 s. This is **not** an M5 MacBook Air measurement. The local Windows machine reported 34,281,189,376 bytes RAM; one demo sampled 92,123,136 bytes peak in 7.157 s. Timings include environment-specific startup costs.

For a full offline upgrade trial, prepare a new wheel directory outside the checkout first:

```sh
uv run --locked python benchmarks/wheelhouse.py ../pm-wheels
uv run --locked python benchmarks/upgrade.py --wheels ../pm-wheels
```

On Windows x86-64, two local fixture builds went from 0.0.1 to 0.0.2 and back to 0.0.1 with the same launcher and three successful replays. These are different builds of the same source with a test transport and a stand-in verifier. They exercise installation, activation and rollback, not a scientific method change or publisher identity.

The installed-distribution check and offline fixture upgrades do not demonstrate GitHub attestations or a live two-release upgrade. See [release requirements](updater.md).
