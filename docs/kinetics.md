# Binary terminal kinetics

`polymermcp.kinetics` uses **moles**, not mass or percentages. Normalize the initial
charge to one mole. M1 is the first monomer in the ordered pair; exchanging the pair
also exchanges `r1` and `r2`. The dimensionless reactivity ratios are self/cross
propagation rate ratios for each chain end. They are constant throughout a closed batch.
There is no time, rate, uncertainty or parameter-estimation model here.

## API

- `instant(f1, r1, r2) -> float`: instantaneous M1 fraction entering polymer at the
  **current** feed fraction `f1`. For `f = f1`, `q = 1-f`, Mayo–Lewis gives
  `F1 = (r1*f*f + f*q) / (r1*f*f + 2*f*q + r2*q*q)`.
- `drift(f0, r1, r2, X: list[float]) -> list[dict[str, float]]`: start at M1 fraction
  `f0`. Return one point per total molar conversion, preserving order and duplicates.
  Keys are `X`, `f1` (remaining feed), `F1` (instantaneous), `F1_cumulative` (all
  polymer formed up to `X`, the `F` in observations). The M1 balance is
  `f0 = (1-X)*f1 + X*F1_cumulative`; M2 follows by difference.
- `cumulative_many(f0_array, X_array, r1, r2) -> numpy.ndarray`: equal-length,
  nonempty 1-D vectors, paired elementwise, common scalar ratios. Returns a 1-D
  float64 vector in observation order. This uses the same vectorized solve as `drift`
  without building point dictionaries or computing final instantaneous values.

```python
from polymermcp.kinetics import cumulative_many, drift, instant

instant(0.5, 1, 0.5)                         # 4/7
drift(0.3, 2, 0.5, [0.4])[0]["F1_cumulative"]  # approximately 5/12
cumulative_many([0.3, 0.5], [0.4, 0.4], 2, 0.5)
```

Inputs must be finite, with feed in `[0,1]`, ratios nonnegative and `0 < X < 1`.
At zero conversion there is no accumulated polymer; at one there is no residual feed.
The service schema limits `X` to 1–200 entries; the numerical functions require a
nonempty vector but do not impose the service size cap.

An invalid point fails the entire call with `domain.Problem`. Codes are `invalid_input`,
`singular` (a pure feed whose self-propagation ratio is zero), `exhausted` (at or past
a nonpropagating endpoint), and `numerical_failure` (convergence or balance failure).
A propagating pure feed stays pure. With both ratios zero, each monomer supplies half
the product until `X = 2*min(f0, 1-f0)`. Equal nonunit ratios do **not** generally
prevent drift; equimolar feed then has zero drift, as does any feed for `r1=r2=1`.

## Adaptive inversion

Instead of stepping through user conversions or subtracting nearly equal inventories,
the solver integrates the terminal equations analytically in an auxiliary variable
`w` and adaptively solves for the `w` of each observation. This variable is not time.
Orient each nonstationary mixture so the preferentially consumed component comes
first. Write `p, q` for the oriented initial fractions and `r, s` for the corresponding
ratios. Put `A=(r-1)*p`, `B=(1-s)*q`, `H=A+B>0`. For remaining amounts
`m1=p*y*exp(-v)` and `m2=q*exp(-v)`, use

```text
y(0)=1,  v(0)=0
-dy/dw = y*(A*y+B)       dv/dw = p*y+s*q
```

Then `(-dm1/dw)/(-dm2/dw)` is the Mayo–Lewis incorporation ratio. With
`u=(1-exp(-abs(B)*w))/abs(B)` (limit `w` at `B=0`), `e=exp(-max(B,0)*w)` and
`d=e+H*u`, the solution is

```text
y = e/d                 1-y = H*u/d
J = integral(y dw, 0..w) = (log(d) - min(B,0)*w)/A   (limit u at A=0)
v = p*J + s*q*w
```

For `s=0`, exhaustion occurs at `X = 1-q*exp(-v_end)` where
`v_end = log1p((r-1)*p/q)/(r-1)` (limit `p/q` at `r=1`). The solver checks this
before inversion. Otherwise a propagating residual component can continue reacting.

Newton steps target `-log1p(-X) = v-log(q+p*y)`. The right-hand side starts at zero,
is increasing and concave, with derivative `(r*m*m+2*m*q+s*q*q)/(m+q)` for `m=p*y`.
The initial tangent gives a lower bound. Converged elements stop advancing.
`expm1`, `log1p` and separate component consumptions preserve small differences;
when `X` is at most machine epsilon times the smaller inventory, the initial
instantaneous limit suffices. No fractions are clipped or observations dropped.

`SOLVER_INFO` records `method=SOLVER` (`terminal-integrated-newton`), `rtol=RTOL`
(`2e-14` relative residual in log conversion), `max_iter=MAX_ITER` (`80` iterations)
and `balance_tol=BALANCE_TOL` (`1e-12` absolute M1 balance). These are numerical
checks, not experimental accuracy guarantees. Float64 cannot always distinguish
nearly exhausted feeds from pure feeds, or resolve the depletion scale for extreme
ratios. A balance or iteration failure raises rather than returning a partial curve.
The tests use synthetic inputs, including the independent analytic `examples/synthetic.csv`
for `r1=2, r2=1/2`, and a separate integration of the remaining-mole ODE.
