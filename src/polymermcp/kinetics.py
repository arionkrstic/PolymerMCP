"""Terminal copolymerization in an ordered, closed binary batch (mole basis)."""

import math
from decimal import Decimal, localcontext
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
_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny
_EXHAUSTION_GUARD = 4 * math.ulp(1.0)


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


def _instant(f, r1, r2, *, q=None, swap=None):
    if q is None:
        q = 1 - f
    a = f * (r1 * f + q)
    b = q * (r2 * q + f)
    return (a if swap is None else np.where(swap, b, a)) / (a + b)


def instant(f1: float, r1: float, r2: float) -> float:
    """Mayo–Lewis instantaneous M1 fraction at the current feed fraction f1."""
    f = _number(f1, "f1")
    r, s = _number(r1, "r1"), _number(r2, "r2")
    _check_pure(f, r, s, "f1")
    return float(_instant(f, r, s))


def _near_exhaustion(f: float, x: float, r1: float, r2: float) -> bool:
    """Roundoff screen for decisions at interior points, never a solver cutoff."""
    if r1 and r2:
        return False
    if r1 == r2 == 0:
        end = 2 * min(f, 1 - f)
    else:
        # Orient by the zero ratio. There is no finite exhaustion of p
        # unless it depletes preferentially (q + (r-1)*p > 0).
        p, q, r = (f, 1 - f, r1) if r2 == 0 else (1 - f, f, r2)
        k = r - 1
        if k < 0 and (1 - r) * (q - p) + r * q <= 0:
            return False
        # Same endpoint as _check_exhaustion, without a solve or Decimal
        # refinement. Near zero drift the log argument can round to zero.
        ratio = p / q
        if k == 0:
            v_end = ratio
        elif k * ratio <= -1:
            v_end = math.inf
        elif math.isinf(k * ratio):
            v_end = (math.log(k) + math.log(p) - math.log(q)) / k
        else:
            v_end = math.log1p(k * ratio) / k
        end = p - q * math.expm1(-v_end)
    return abs(x - end) <= _EXHAUSTION_GUARD


def _check_exhaustion(p: _Vector, q: _Vector, r: _Vector, s: _Vector, x: _Vector) -> None:
    # In the oriented system M1 depletes first. At y=0 only M2 remains;
    # if s=0 its remaining amount q*exp(-v_end) cannot react further.
    mask = s == 0
    if not mask.any():
        return
    p, q, r, x = p[mask], q[mask], r[mask], x[mask]
    a = r - 1
    ratio = p / q
    v_end = np.divide(np.log1p(a * ratio), a, out=ratio.copy(), where=a != 0)
    end = p - q * np.expm1(-v_end)
    # An ulp of roundoff in the log/exp round trip can admit the endpoint
    # or reject its predecessor. Only resolve ambiguous comparisons at higher precision.
    for i in np.flatnonzero(abs(x - end) <= 8 * _EPS * end):
        with localcontext() as ctx:
            u, v = Decimal(float(p[i])), Decimal(float(q[i]))
            ctx.prec = 60 + max(0, -u.adjusted())
            if u <= v:
                v = 1 - u
            else:
                u = 1 - v
            k = Decimal(float(r[i])) - 1
            limit = (1 + k * u / v).ln() / k if k else u / v
            end[i] = float(1 - v * (-limit).exp())
    if (x >= end).any():
        raise Problem("exhausted", "Requested conversion reaches a nonpropagating feed", ["X"])


def _integrate(
    p: _Vector,
    q: _Vector,
    r: _Vector,
    s: _Vector,
    x: _Vector,
    swap: NDArray[np.bool_],
    h: _Vector,
) -> tuple[_Vector, _Vector]:
    """Invert the exact batch integral adaptively; see docs/kinetics.md for the clock w."""
    a, b = (r - 1) * p, (1 - s) * q
    _check_exhaustion(p, q, r, s, x)
    target = -np.log1p(-x)
    w = target / (p * (r * p + q) + q * (s * q + p))
    decay = abs(b)
    positive = np.maximum(b, 0)
    negative = np.minimum(b, 0)
    c = a + negative
    tolerance = RTOL * target
    # Near X=p both residual M1 and consumed M2 can be tiny. Cancel the
    # common log(q) analytically, or a small log-conversion error can leave
    # the instantaneous composition on the wrong side of a sharp transition.
    transition = (r * RTOL > BALANCE_TOL) & (abs(x - p) < 0.5 * np.minimum(p, q))
    shifted = transition.any()
    if shifted:
        delta = np.where(swap & (q < 0.5), q - (1 - x), x - p)
        offset = np.log1p(delta[transition] / (1 - x[transition]))
    for _ in range(MAX_ITER):
        # y = relative M1/M2 depletion, loss = 1-y. Compute both directly:
        # one may be tiny. Factor growing exponentials out of the solution.
        # At tiny arguments u=w to working precision, even if decay*w underflows.
        z = decay * w
        u = np.divide(-np.expm1(-z), decay, out=w.copy(), where=z > _EPS)
        e = np.exp(-positive * w)
        den = e + h * u
        y = e / den
        loss = h * u / den
        # J = integral of y dw. Use den directly near cancellation in 1+c*u.
        cu = c * u
        log_den = np.log1p(cu, out=np.log(den), where=cu >= -0.5)
        j = np.divide(log_den - negative * w, a, out=u.copy(), where=a != 0)
        v = p * j + s * q * w
        m = p * y
        total = q + m
        lost = p * loss
        log_total = np.log1p(-lost, out=np.log(total), where=lost < 0.5)
        error = target - (v - log_total)
        if shifted:
            log_ratio = np.log1p(m[transition] / q[transition])
            error[transition] = offset + log_ratio - v[transition]
            tolerance[transition] = RTOL * (abs(offset) + v[transition])
        done = abs(error) <= tolerance
        if done.all():
            # Normalize before multiplying by trace inventories: X*F may underflow
            # even when F itself is representable.
            depleted = -np.expm1(-v)
            used1 = p * ((depleted + np.exp(-v) * loss) / x)
            used2 = q * (depleted / x)
            cumulative = np.where(swap, used2, used1) / (used1 + used2)
            return m, cumulative
        # d[-log(1-X)]/dw is positive and decreases as y falls. The tangent
        # from below therefore gives a lower bound for the next clock value.
        slope = (m * (r * m + q) + q * (s * q + m)) / total
        w += np.divide(error, slope, out=np.zeros_like(w), where=~done)
    raise Problem("numerical_failure", "Batch inversion did not converge", ["f0", "X", "r1", "r2"])


def _solve(
    f: _Vector, x: _Vector, r1: float, r2: float, instantaneous: _Vector | None = None
) -> tuple[_Vector, _Vector]:
    r, s = _number(r1, "r1"), _number(r2, "r2")
    _check_pure(f, r, s, "f0")
    # Orient each observation so M1 is preferentially consumed. Pure feeds
    # and azeotropes have zero drift, including equal ratios at equimolar feed.
    if r < 1 and s < 1:
        # Separate departure from equimolar feed and unequal self-propagation.
        # Subtracting two nearly equal cross terms can erase the entire drift.
        bias = (1 - max(r, s)) * (1 - 2 * f) + (r - s) * (1 - f if r >= s else f)
    else:
        bias = (r - 1) * f + (1 - s) * (1 - f)
    moving = (f > 0) & (f < 1) & (bias != 0)
    feed, cumulative = f.copy(), f.copy()
    # Use the initial limit when neither *relative* depletion exceeds epsilon.
    # Testing X against inventory alone misses traces whose X*F underflows.
    small = moving & (x <= _EPS)
    if small.any():
        u, v = f[small], 1 - f[small]
        a, b = r * u + v, s * v + u
        tiny = small.copy()
        tiny[small] = x[small] <= _EPS * ((u * a + v * b) / np.maximum(a, b))
        cumulative[tiny] = _instant(f[tiny], r, s)
        moving &= ~tiny
    if instantaneous is not None:
        instantaneous[:] = cumulative
    if r == s == 0:
        # Halving a subnormal X can round it to the remaining inventory.
        if (x >= 2 * np.minimum(f, 1 - f)).any():
            raise Problem("exhausted", "Alternating pair exhausted", ["X"])
        feed = (2 * f - x) / (2 * (1 - x))
        cumulative.fill(0.5)
        if instantaneous is not None:
            instantaneous.fill(0.5)
    elif moving.any():
        swap = bias[moving] < 0
        initial = f[moving]
        other = 1 - initial
        p = np.where(swap, other, initial)
        q = np.where(swap, initial, other)
        first, second = np.where(swap, s, r), np.where(swap, r, s)
        target = x[moving]
        # A subnormal X outside the initial limit implies a vanishing preferred
        # inventory and q=1 to working precision. Change units together so that
        # p*r and the relative consumptions survive, even for the smallest X.
        subnormal = target < _TINY
        rescale = subnormal.any()
        if rescale:
            scale = 2.0**512
            p[subnormal] *= scale
            target[subnormal] *= scale
            first[subnormal] /= scale
            second[subnormal] *= scale
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            m, cumulative[moving] = _integrate(p, q, first, second, target, swap, abs(bias[moving]))
        total = m + q
        if instantaneous is not None:
            # Never reconstruct a residual trace by subtracting a rounded feed from one.
            instantaneous[moving] = _instant(m / total, first, second, q=q / total, swap=swap)
        if rescale:
            m[subnormal] /= scale
        feed[moving] = np.where(swap, q, m) / total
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
    instantaneous = np.empty_like(x)
    feed, cumulative = _solve(np.full_like(x, f), x, r1, r2, instantaneous)
    return [
        {"X": float(t), "f1": float(y), "F1": float(z), "F1_cumulative": float(c)}
        for t, y, z, c in zip(x, feed, instantaneous, cumulative, strict=True)
    ]
