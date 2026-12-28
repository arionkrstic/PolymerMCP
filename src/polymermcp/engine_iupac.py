"""Fixed-ratio comparison against the pinned IUPAC V15 Numint recurrence.

Reference excerpt (data only, never executed upstream):
- License: CC0-1.0
- Source: IUPAC Polymer Division Reactivity-Ratios V15, lines 61-94
- URL: https://raw.githubusercontent.com/IUPAC-Polymer-Division/Reactivity-Ratios/03f7e02c372c4e5c57ceb4b43d429eff7c813586/IUPAC%20f0XF%20method%20in%20PythonV15.py
- SHA256: e354fea4df0b21c60185f21800d297265b91e6d7487d246cc2801de51b18ae5f

Changes from upstream Numint:
- Pure local function with no GUI, global state, or ratio fitting; takes fixed r1, r2.
- Sorts rows by (f0, X, original_index) for sequential integration and restores input order.
- Reuses computed cumulative fraction on duplicate (f0, X) instead of leaving F1tot unset.
- Uses bounded while i_val < imaxi with exact millisecond step counts instead of i_val != imaxi.
- Validates strict inputs, cumulative balance, mixed feed, and finite physical intermediates.
- Computes uniform or inverse-variance SSE safely via (delta / dF) ** 2 and math.fsum.
- Evaluates both the original 0.001 step and a refined 0.00001 step.

Verified native solver and callers in this checkout:
- src/polymermcp/kinetics.py (drift, SOLVER_INFO, BALANCE_TOL)
- src/polymermcp/service.py (call for poly_drift and poly_predict)
- src/polymermcp/target.py (_drift_point)

Evidence scope: numerical comparison at fixed ratios only, not parameter
fitting, experimental validation, or endorsement of upstream software.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

from . import kinetics
from .domain import Problem

_REFERENCE_NAME = "IUPAC Polymer Division Reactivity-Ratios V15 Numint"
_REFERENCE_LICENSE = "CC0-1.0"
_REFERENCE_URL = (
    "https://raw.githubusercontent.com/IUPAC-Polymer-Division/Reactivity-Ratios/"
    "03f7e02c372c4e5c57ceb4b43d429eff7c813586/IUPAC%20f0XF%20method%20in%20PythonV15.py"
)
_REFERENCE_SHA256 = "e354fea4df0b21c60185f21800d297265b91e6d7487d246cc2801de51b18ae5f"
_REFERENCE_LINES = "61-94"
_CHANGES = (
    "Pure local function without GUI, globals, or parameter fitting; accepts fixed r1, r2.",
    "Sorts rows by (f0, X, original_index) for sequential integration and restores input order.",
    "Reuses computed cumulative fraction on duplicate (f0, X) instead of leaving F1tot unset.",
    "Uses bounded while i_val < imaxi with exact millisecond step counts instead of i_val != imaxi.",
    "Validates strict inputs, cumulative balance, mixed feed, and finite physical intermediates.",
    "Computes uniform or inverse-variance SSE safely via (delta / dF) ** 2 and math.fsum.",
    "Evaluates both the original 0.001 step and a refined 0.00001 step.",
)

_PAYLOAD_KEYS = {"r1", "r2", "weighting", "rows"}
_ROW_REQUIRED_KEYS = {"f0", "X", "F"}
_ROW_ALLOWED_KEYS = {"f0", "X", "F", "dF"}
_WEIGHTINGS = ("uniform", "inverse_variance")
_MIN_RATIO = 0.01
_MAX_RATIO = 100.0
_MIN_ROWS = 1
_MAX_ROWS = 40
_MIN_X = 0.001
_MAX_X = 0.95
_MIN_MILLI = 1
_MAX_MILLI = 950
_BALANCE_TOL = 1e-12
_FRACTION_TOL = 1e-4
_SSE_ABS_FLOOR = 1e-8
_SSE_REL_TOL = 1e-3
_STEPS = (("0.001", 0.001, 1), ("0.00001", 0.00001, 100))


@dataclass(frozen=True)
class _Row:
    f0: float
    x: float
    milli: int
    f_obs: float
    df: float | None


def _strict_number(value: object, field: str) -> float:
    if type(value) is not int and type(value) is not float:
        raise Problem("invalid_input", f"{field} must be a finite int or float", [field])
    try:
        number = float(cast(int | float, value))
    except OverflowError:
        raise Problem(
            "invalid_input", f"{field} is outside the finite float range", [field]
        ) from None
    if not math.isfinite(number):
        raise Problem("invalid_input", f"{field} must be finite", [field])
    return number


def _exact_milli(value: object, field: str) -> tuple[float, int]:
    x = _strict_number(value, field)
    if not _MIN_X <= x <= _MAX_X:
        raise Problem(
            "invalid_input",
            f"{field} must be between {_MIN_X} and {_MAX_X}",
            [field],
        )
    scaled = Fraction(str(x)) * 1000
    if scaled.denominator != 1 or not _MIN_MILLI <= scaled.numerator <= _MAX_MILLI:
        raise Problem(
            "invalid_input",
            f"{field} must be an exact multiple of 0.001 without rounding",
            [field],
        )
    return x, scaled.numerator


def _validate(payload: dict) -> tuple[float, float, str, list[_Row]]:
    if type(payload) is not dict or not all(type(k) is str for k in payload):
        raise Problem("invalid_input", "Payload must be a strict dict", ["payload"])
    if set(payload) != _PAYLOAD_KEYS:
        raise Problem(
            "invalid_input",
            "Payload must contain exact keys r1, r2, weighting, rows",
            ["payload"],
        )

    r1 = _strict_number(payload["r1"], "r1")
    r2 = _strict_number(payload["r2"], "r2")
    if not _MIN_RATIO <= r1 <= _MAX_RATIO:
        raise Problem("invalid_input", f"r1 must be in [{_MIN_RATIO}, {_MAX_RATIO}]", ["r1"])
    if not _MIN_RATIO <= r2 <= _MAX_RATIO:
        raise Problem("invalid_input", f"r2 must be in [{_MIN_RATIO}, {_MAX_RATIO}]", ["r2"])

    weighting = payload["weighting"]
    if type(weighting) is not str or weighting not in _WEIGHTINGS:
        raise Problem(
            "invalid_input",
            "weighting must be 'uniform' or 'inverse_variance'",
            ["weighting"],
        )

    raw_rows = payload["rows"]
    if type(raw_rows) is not list or not _MIN_ROWS <= len(raw_rows) <= _MAX_ROWS:
        raise Problem(
            "invalid_input",
            f"rows must be a list of {_MIN_ROWS} to {_MAX_ROWS} observations",
            ["rows"],
        )

    rows: list[_Row] = []
    for index, raw in enumerate(raw_rows):
        prefix = f"rows[{index}]"
        if type(raw) is not dict or not all(type(k) is str for k in raw):
            raise Problem("invalid_input", f"{prefix} must be a strict dict", [prefix])
        keys = set(raw)
        if not _ROW_REQUIRED_KEYS <= keys <= _ROW_ALLOWED_KEYS:
            raise Problem(
                "invalid_input",
                f"{prefix} must contain keys f0, X, F and optional dF",
                [prefix],
            )

        f0 = _strict_number(raw["f0"], f"{prefix}.f0")
        if not 0.0 < f0 < 1.0:
            raise Problem(
                "invalid_input",
                f"{prefix}.f0 must be strictly mixed in (0, 1)",
                [f"{prefix}.f0"],
            )

        x, milli = _exact_milli(raw["X"], f"{prefix}.X")

        f_obs = _strict_number(raw["F"], f"{prefix}.F")
        if not 0.0 <= f_obs <= 1.0:
            raise Problem(
                "invalid_input",
                f"{prefix}.F must be in [0, 1]",
                [f"{prefix}.F"],
            )

        residual = f0 - x * f_obs
        if not (-_BALANCE_TOL <= residual <= 1.0 - x + _BALANCE_TOL):
            raise Problem(
                "invalid_input",
                f"{prefix} violates cumulative molar balance",
                [f"{prefix}.f0", f"{prefix}.X", f"{prefix}.F"],
            )

        df_raw = raw.get("dF")
        df: float | None
        if df_raw is None:
            if weighting == "inverse_variance":
                raise Problem(
                    "invalid_input",
                    f"{prefix}.dF standard uncertainty is required for inverse_variance",
                    [f"{prefix}.dF", "dF"],
                )
            df = None
        else:
            df = _strict_number(df_raw, f"{prefix}.dF")
            if df <= 0.0:
                raise Problem(
                    "invalid_input",
                    f"{prefix}.dF must be positive",
                    [f"{prefix}.dF", "dF"],
                )

        rows.append(_Row(f0=f0, x=x, milli=milli, f_obs=f_obs, df=df))

    return r1, r2, weighting, rows


def _instant(f: float, r1: float, r2: float) -> float:
    f2 = 1.0 - f
    num = r1 * f * f + f * f2
    den = r1 * f * f + 2.0 * f * f2 + r2 * f2 * f2
    if not (math.isfinite(num) and math.isfinite(den) and den > 0.0 and num >= 0.0):
        raise Problem(
            "numerical_failure",
            "Invalid Mayo-Lewis intermediate in V15 recurrence",
            ["f0", "X", "r1", "r2"],
        )
    value = num / den
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise Problem(
            "numerical_failure",
            "Mayo-Lewis composition left physical bounds [0, 1]",
            ["f0", "X", "r1", "r2"],
        )
    return value


def _numint(rows: list[_Row], r1: float, r2: float, step_size: float, scale: int) -> list[float]:
    ordered = sorted(
        ((row.f0, row.milli, idx) for idx, row in enumerate(rows)),
        key=lambda item: (item[0], item[1], item[2]),
    )
    predicted: list[float | None] = [None] * len(rows)
    f10_old: float | None = None
    convs = 0.0
    f1_tot_est = 0.0
    f1_av_est = 0.0
    imaxi = 0
    last_f1_tot: float | None = None

    for f0, milli, orig_idx in ordered:
        target_imaxi = milli * scale
        if f10_old != f0:
            f10_old = f0
            convs = 0.0
            f1_tot_est = _instant(f0, r1, r2)
            f1_av_est = 0.0
            i_val = 0
            imaxi = target_imaxi
            last_f1_tot = None
        else:
            i_val = imaxi
            imaxi = target_imaxi

        if i_val > imaxi:
            raise Problem(
                "numerical_failure",
                "V15 conversion order invariant violated",
                ["f0", "X"],
            )
        if i_val == imaxi:
            if last_f1_tot is None:
                raise Problem(
                    "numerical_failure",
                    "Missing cumulative value for duplicate (f0, X)",
                    ["f0", "X"],
                )
            predicted[orig_idx] = last_f1_tot
            continue

        while i_val < imaxi:
            i_val += 1
            convs += step_size
            if not (math.isfinite(convs) and 0.0 < convs < 1.0):
                raise Problem(
                    "numerical_failure",
                    "V15 integration conversion left open unit interval",
                    ["X"],
                )
            remaining = 1.0 - convs
            if not (math.isfinite(remaining) and remaining > 0.0):
                raise Problem(
                    "numerical_failure",
                    "V15 remaining conversion is not positive",
                    ["X"],
                )
            fnew = (f0 - (f1_tot_est / i_val) * convs) / remaining
            if not (math.isfinite(fnew) and 0.0 <= fnew <= 1.0):
                raise Problem(
                    "numerical_failure",
                    "V15 lagged feed update left physical bounds [0, 1]",
                    ["f0", "X", "r1", "r2"],
                )
            f1_tot_est += f1_av_est
            if not (math.isfinite(f1_tot_est) and f1_tot_est >= 0.0):
                raise Problem(
                    "numerical_failure",
                    "V15 cumulative accumulator overflowed or became invalid",
                    ["f0", "X", "r1", "r2"],
                )
            f1_av_est = _instant(fnew, r1, r2)

        f1_tot = f1_tot_est / imaxi
        if not (math.isfinite(f1_tot) and 0.0 <= f1_tot <= 1.0):
            raise Problem(
                "numerical_failure",
                "V15 cumulative composition left physical bounds [0, 1]",
                ["f0", "X", "r1", "r2"],
            )
        last_f1_tot = f1_tot
        predicted[orig_idx] = f1_tot

    result: list[float] = []
    for value in predicted:
        if value is None:
            raise Problem("numerical_failure", "Incomplete V15 result vector", ["rows"])
        result.append(value)
    return result


def _native_cumulative(rows: list[_Row], r1: float, r2: float) -> list[float]:
    groups: dict[float, list[int]] = {}
    for idx, row in enumerate(rows):
        groups.setdefault(row.f0, []).append(idx)

    predicted: list[float | None] = [None] * len(rows)
    for f0, indices in groups.items():
        xs = [rows[idx].x for idx in indices]
        points = kinetics.drift(f0, r1, r2, xs)
        if not isinstance(points, list) or len(points) != len(indices):
            raise Problem(
                "numerical_failure",
                "Unexpected kinetics.drift output length",
                ["f0", "X", "r1", "r2"],
            )
        for idx, point in zip(indices, points, strict=True):
            if not isinstance(point, dict):
                raise Problem(
                    "numerical_failure",
                    "Unexpected kinetics.drift point structure",
                    ["f0", "X", "r1", "r2"],
                )
            values: dict[str, float] = {}
            for key in ("f1", "F1", "F1_cumulative"):
                raw = point.get(key)
                if type(raw) is not int and type(raw) is not float:
                    raise Problem(
                        "numerical_failure",
                        f"Invalid {key} from kinetics.drift",
                        ["f0", "X", "r1", "r2"],
                    )
                try:
                    value = float(cast(int | float, raw))
                except OverflowError:
                    raise Problem(
                        "numerical_failure",
                        f"Out-of-range {key} from kinetics.drift",
                        ["f0", "X", "r1", "r2"],
                    ) from None
                if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                    raise Problem(
                        "numerical_failure",
                        f"Out-of-range {key} from kinetics.drift",
                        ["f0", "X", "r1", "r2"],
                    )
                values[key] = value
            x = rows[idx].x
            if (
                abs((1.0 - x) * values["f1"] + x * values["F1_cumulative"] - f0)
                > kinetics.BALANCE_TOL
            ):
                raise Problem(
                    "numerical_failure",
                    "Native batch mass balance check failed",
                    ["f0", "X", "r1", "r2"],
                )
            predicted[idx] = values["F1_cumulative"]

    result: list[float] = []
    for item in predicted:
        if item is None:
            raise Problem("numerical_failure", "Incomplete native result vector", ["rows"])
        result.append(item)
    return result


def _sse(rows: list[_Row], predicted: list[float], weighting: str) -> float:
    terms: list[float] = []
    for row, pred in zip(rows, predicted, strict=True):
        delta = pred - row.f_obs
        if not math.isfinite(delta):
            raise Problem("numerical_failure", "Non-finite residual", ["F"])
        if weighting == "inverse_variance":
            if row.df is None:
                raise Problem(
                    "invalid_input",
                    "dF standard uncertainty is required for inverse_variance",
                    ["dF"],
                )
            try:
                scaled = delta / row.df
                term = scaled * scaled
            except OverflowError:
                raise Problem("numerical_failure", "Weighted residual overflowed", ["dF"]) from None
        else:
            term = delta * delta
        if not (math.isfinite(term) and term >= 0.0):
            raise Problem(
                "numerical_failure",
                "SSE term overflowed or is non-finite",
                ["dF"] if weighting == "inverse_variance" else ["F"],
            )
        terms.append(term)
    try:
        total = math.fsum(terms)
    except (OverflowError, ValueError):
        raise Problem("numerical_failure", "SSE overflowed", ["F", "dF"]) from None
    if not (math.isfinite(total) and total >= 0.0):
        raise Problem("numerical_failure", "SSE overflowed or is non-finite", ["F", "dF"])
    return total


def example() -> dict:
    """Return a fresh synthetic input comparing r1=2.0, r2=0.5 against IUPAC V15."""
    rows: list[dict] = []
    idx = 0
    for f0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        q = 1.0 - f0
        for x in (0.1, 0.4, 0.7):
            z = 2.0 * (1.0 - x) / (q + math.sqrt(q * q + 4.0 * f0 * (1.0 - x)))
            f_analytic = f0 * (1.0 - z * z) / x
            offset = (idx % 5 - 2) * 0.003
            df = 0.005 * (1 + idx % 3)
            rows.append({"f0": f0, "X": x, "F": f_analytic + offset, "dF": df})
            idx += 1
    return {
        "r1": 2.0,
        "r2": 0.5,
        "weighting": "inverse_variance",
        "rows": rows,
    }


def run(payload: dict) -> dict:
    """Compare native kinetics.drift against pinned IUPAC V15 Numint at fixed ratios."""
    r1, r2, weighting, rows = _validate(payload)
    native_pred = _native_cumulative(rows, r1, r2)
    native_sse = _sse(rows, native_pred, weighting)

    comparisons: dict[str, dict] = {}
    for label, step_size, scale in _STEPS:
        ref_pred = _numint(rows, r1, r2, step_size, scale)
        ref_sse = _sse(rows, ref_pred, weighting)
        sse_diff = native_sse - ref_sse
        sse_abs_diff = abs(sse_diff)
        sse_tol = max(_SSE_ABS_FLOOR, _SSE_REL_TOL * abs(ref_sse))
        if not (math.isfinite(sse_diff) and math.isfinite(sse_tol)):
            raise Problem("numerical_failure", "Non-finite SSE comparison", ["F", "dF"])
        if ref_sse != 0.0:
            sse_rel_diff: float | None = sse_abs_diff / abs(ref_sse)
        elif native_sse == 0.0:
            sse_rel_diff = 0.0
        else:
            sse_rel_diff = None

        row_results: list[dict] = []
        max_abs_diff = 0.0
        for idx, (row, native_f, ref_f) in enumerate(zip(rows, native_pred, ref_pred, strict=True)):
            diff = native_f - ref_f
            abs_diff = abs(diff)
            max_abs_diff = max(max_abs_diff, abs_diff)
            row_results.append(
                {
                    "index": idx,
                    "f0": row.f0,
                    "X": row.x,
                    "F": row.f_obs,
                    "dF": row.df,
                    "native_F": native_f,
                    "reference_F": ref_f,
                    "fraction_diff": diff,
                    "abs_fraction_diff": abs_diff,
                    "agrees_fraction": abs_diff <= _FRACTION_TOL,
                }
            )

        comparisons[label] = {
            "step": step_size,
            "reference_sse": ref_sse,
            "native_sse": native_sse,
            "sse_diff": sse_diff,
            "sse_abs_diff": sse_abs_diff,
            "sse_rel_diff": sse_rel_diff,
            "sse_tolerance": sse_tol,
            "max_abs_fraction_diff": max_abs_diff,
            "agrees_fraction": max_abs_diff <= _FRACTION_TOL,
            "agrees_sse": sse_abs_diff <= sse_tol,
            "rows": row_results,
        }

    return {
        "reference": {
            "name": _REFERENCE_NAME,
            "license": _REFERENCE_LICENSE,
            "url": _REFERENCE_URL,
            "sha256": _REFERENCE_SHA256,
            "lines": _REFERENCE_LINES,
            "changes": list(_CHANGES),
        },
        "evidence": "numerical_comparison",
        "note": (
            "Numerical comparison at fixed ratios only; not fitting, "
            "experimental validation, or endorsement of upstream software."
        ),
        "native_solver": dict(kinetics.SOLVER_INFO),
        "r1": r1,
        "r2": r2,
        "weighting": weighting,
        "tolerances": {
            "fraction_abs": _FRACTION_TOL,
            "sse_abs_floor": _SSE_ABS_FLOOR,
            "sse_rel": _SSE_REL_TOL,
        },
        "rows": [
            {
                "f0": row.f0,
                "X": row.x,
                "F": row.f_obs,
                "dF": row.df,
                "native_F": native_f,
            }
            for row, native_f in zip(rows, native_pred, strict=True)
        ],
        "native_sse": native_sse,
        "comparisons": comparisons,
    }
