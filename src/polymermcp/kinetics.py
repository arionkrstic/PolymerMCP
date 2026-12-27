"""Terminal copolymerization in an ordered, closed binary batch (mole basis)."""

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .domain import Problem

SOLVER = "terminal-integrated-newton"
RTOL = 2e-14
MAX_ITER = 80
BALANCE_TOL = 1e-12
SOLVER_INFO = {
    "method": SOLVER,
    "rtol": RTOL,
    "max_iter": MAX_ITER,
    "balance_tol": BALANCE_TOL,
}

_Vector = NDArray[np.float64]


def _number(value: float, field: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            v = float(value)
            if np.isfinite(v) and v >= 0 and (field in ("r1", "r2") or v <= 1):
                return v
        except OverflowError:
            pass
    raise Problem("invalid_input", f"Invalid fraction or reactivity ratio: {field}", [field])


def _vector(values: ArrayLike, field: str) -> _Vector:
    try:
        # A mixed Python list would silently coerce bools to 0 or 1.
        if isinstance(values, (list, tuple)) and any(
            isinstance(v, (bool, np.bool_)) for v in values
        ):
            raise ValueError
        a = np.asarray(values)
        if a.ndim == 1 and a.size and a.dtype.kind in "iuf":
            a = a.astype(float, copy=False)
            valid = (a > 0) & (a < 1) if field == "X" else (a >= 0) & (a <= 1)
            if valid.all():
                return a
    except (ValueError, TypeError, OverflowError):
        pass
    raise Problem(
        "invalid_input", f"Expected a nonempty vector of valid {field} fractions", [field]
    )


def _check_pure(f, r1: float, r2: float, field: str) -> None:
    if (r1 == 0 and np.any(f == 1)) or (r2 == 0 and np.any(f == 0)):
        raise Problem("singular", "Pure feed cannot self-propagate", [field, "r1", "r2"])


def _instant(f, r1: float, r2: float):
    q = 1 - f
    a = f * (r1 * f + q)
    b = q * (r2 * q + f)
    return a / (a + b)


def instant(f1: float, r1: float, r2: float) -> float:
    """Mayo–Lewis instantaneous M1 fraction at the current feed fraction f1."""
    f = _number(f1, "f1")
    r, s = _number(r1, "r1"), _number(r2, "r2")
    _check_pure(f, r, s, "f1")
    return float(_instant(f, r, s))


def _check_exhaustion(p: _Vector, q: _Vector, r: _Vector, s: _Vector, x: _Vector) -> None:
    # In the oriented system M1 depletes first. At y=0 only M2 remains;
    # if s=0 its remaining amount q*exp(-v_end) cannot react further.
    mask = s == 0
    if not mask.any():
        return
    a = r[mask] - 1
    ratio = p[mask] / q[mask]
    v_end = np.divide(np.log1p(a * ratio), a, out=ratio.copy(), where=a != 0)
    end = p[mask] - q[mask] * np.expm1(-v_end)
    if (x[mask] >= end).any():
        raise Problem("exhausted", "Requested conversion reaches a nonpropagating feed", ["X"])


def _integrate(
    p: _Vector, q: _Vector, r: _Vector, s: _Vector, x: _Vector, swap: NDArray[np.bool_]
) -> tuple[_Vector, _Vector]:
    """Invert the exact batch integral adaptively; see docs/kinetics.md for the clock w."""
    a, b = (r - 1) * p, (1 - s) * q
    h = a + b
    _check_exhaustion(p, q, r, s, x)
    target = -np.log1p(-x)
    w = target / (p * (r * p + q) + q * (s * q + p))
    decay = abs(b)
    positive = np.maximum(b, 0)
    negative = np.minimum(b, 0)
    c = a + negative
    for _ in range(MAX_ITER):
        # y = relative M1/M2 depletion, loss = 1-y. Compute both directly:
        # one may be tiny. Factor growing exponentials out of the solution.
        u = np.divide(-np.expm1(-decay * w), decay, out=w.copy(), where=decay != 0)
        e = np.exp(-positive * w)
        den = e + h * u
        y = e / den
        loss = h * u / den
        # J = integral of y dw. Use den directly near cancellation in 1+c*u.
        log_den = np.log1p(c * u, out=np.log(den), where=c * u >= -0.5)
        j = np.divide(log_den - negative * w, a, out=u.copy(), where=a != 0)
        v = p * j + s * q * w
        m = p * y
        total = q + m
        log_total = np.log1p(-p * loss, out=np.log(total), where=p * loss < 0.5)
        error = target - (v - log_total)
        done = abs(error) <= RTOL * target
        if done.all():
            # Normalize actual consumptions, not a subtraction of nearly equal feeds.
            depleted = -np.expm1(-v)
            used1 = p * (depleted + np.exp(-v) * loss)
            used2 = q * depleted
            feed = np.where(swap, q, m) / total
            cumulative = np.where(swap, used2, used1) / (used1 + used2)
            return feed, cumulative
        # d[-log(1-X)]/dw is positive and decreases as y falls. The tangent
        # from below therefore gives a lower bound for the next clock value.
        slope = (m * (r * m + q) + q * (s * q + m)) / total
        w += np.divide(error, slope, out=np.zeros_like(w), where=~done)
    raise Problem("numerical_failure", "Batch inversion did not converge", ["f0", "X", "r1", "r2"])


def _solve(f: _Vector, x: _Vector, r1: float, r2: float) -> tuple[_Vector, _Vector]:
    r, s = _number(r1, "r1"), _number(r2, "r2")
    _check_pure(f, r, s, "f0")
    # Orient each observation so M1 is preferentially consumed. Pure feeds
    # and azeotropes have zero drift, including equal ratios at equimolar feed.
    bias = (r - 1) * f + (1 - s) * (1 - f)
    moving = (f > 0) & (f < 1) & (bias != 0)
    feed, cumulative = f.copy(), f.copy()
    # If even complete selectivity cannot change either inventory by one
    # relative machine epsilon, use the instantaneous limit (also for subnormals).
    tiny = moving & (x <= np.finfo(float).eps * np.minimum(f, 1 - f))
    if tiny.any():
        cumulative[tiny] = _instant(f[tiny], r, s)
        moving &= ~tiny
    if r == s == 0:
        half = x / 2
        if (half >= np.minimum(f, 1 - f)).any():
            raise Problem("exhausted", "Alternating pair exhausted", ["X"])
        feed = (f - half) / (1 - x)
        cumulative.fill(0.5)
    elif moving.any():
        swap = bias[moving] < 0
        initial = f[moving]
        p = np.where(swap, 1 - initial, initial)
        q = np.where(swap, initial, 1 - initial)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            feed[moving], cumulative[moving] = _integrate(
                p, q, np.where(swap, s, r), np.where(swap, r, s), x[moving], swap
            )
    residual = (1 - x) * feed + x * cumulative - f
    if not (
        (feed >= 0)
        & (feed <= 1)
        & (cumulative >= 0)
        & (cumulative <= 1)
        & (abs(residual) <= BALANCE_TOL)
    ).all():
        raise Problem("numerical_failure", "Invalid batch balance", ["f0", "X", "r1", "r2"])
    return feed, cumulative


def cumulative_many(f0_array: ArrayLike, X_array: ArrayLike, r1: float, r2: float) -> _Vector:
    """Predict paired cumulative compositions for fitting (equal-length 1-D inputs)."""
    f, x = _vector(f0_array, "f0"), _vector(X_array, "X")
    if f.shape != x.shape:
        raise Problem("invalid_input", "Expected one conversion per feed", ["f0", "X"])
    return _solve(f, x, r1, r2)[1]


def drift(f0: float, r1: float, r2: float, X: list[float]) -> list[dict[str, float]]:
    """Return feed, instantaneous and cumulative M1 fractions in input conversion order."""
    f = _number(f0, "f0")
    x = _vector(X, "X")
    feed, cumulative = _solve(np.full_like(x, f), x, r1, r2)
    _check_pure(feed, r1, r2, "X")
    instantaneous = _instant(feed, float(r1), float(r2))
    return [
        {"X": float(t), "f1": float(y), "F1": float(z), "F1_cumulative": float(c)}
        for t, y, z, c in zip(x, feed, instantaneous, cumulative, strict=True)
    ]
