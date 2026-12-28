"""Fixed-ratio, closed-batch comparisons and optional local Fisher ranking."""

import math

from . import design, engine_iupac, engines, kinetics
from .domain import Problem

_MAX_FEEDS = 8
_MAX_GRID = 24
_FIELDS = ("f1", "F1", "F1_cumulative")
_STEPS = ("0.001", "0.00001")


def example() -> dict:
    """Analytic 2:1 relative consumption with synthetic offsets and standard uncertainties."""
    return {
        **engine_iupac.example(),
        "include_polykin": False,
        "grid": [{"f0": f, "X": 0.3, "dF": 0.01} for f in (0.2, 0.5, 0.8)],
    }


def _rank(payload: dict, rows: list[engine_iupac._Row], r1: float, r2: float) -> list[dict]:
    if "grid" not in payload:
        return []
    grid = payload["grid"]
    if type(grid) is not list or not 1 <= len(grid) <= _MAX_GRID:
        raise Problem("invalid_input", f"Supply 1 to {_MAX_GRID} approved candidates", ["grid"])
    for i, point in enumerate(grid):
        field = f"grid[{i}]"
        if (
            type(point) is not dict
            or not all(type(k) is str for k in point)
            or set(point) != {"f0", "X", "dF"}
        ):
            raise Problem("invalid_input", "Expected exactly f0, X and dF", [field])
        for key in ("f0", "X", "dF"):
            engine_iupac._strict_number(point[key], f"{field}.{key}")

    observations = []
    for i, row in enumerate(rows):
        if row.df is None:
            raise Problem("invalid_input", "Ranking requires standard dF", [f"rows[{i}].dF"])
        # Observation IDs are local labels only; information assumes independent errors.
        observations.append({"run_id": f"row_{i}", "group": "input", **payload["rows"][i]})
    ranked = design.information(observations, r1, r2, grid)
    for point in ranked:
        for key in ("prediction", "uncertainty", "logdet_gain"):
            if point[key] is not None and not math.isfinite(point[key]):
                raise Problem("numerical_failure", "Nonfinite Fisher result", ["grid", "dF"])
    return ranked


def _drift(
    groups: dict[float, set[float]], r1: float, r2: float, include_polykin: bool
) -> tuple[dict[tuple[float, float], dict], dict]:
    """Compute each feed/conversion once per drift call, independent of replicate count."""
    points: dict[tuple[float, float], dict] = {}
    polykin: dict = {"status": "not_requested"}
    maxima = dict.fromkeys(_FIELDS, 0.0)
    for f0, conversions in groups.items():
        xs = sorted(conversions)
        native = kinetics.drift(f0, r1, r2, xs)
        if [p["X"] for p in native] != xs or not all(
            0 <= p[k] <= 1 for p in native for k in _FIELDS
        ):
            raise Problem("numerical_failure", "Invalid native drift", ["f0", "X"])
        for point in native:
            points[f0, point["X"]] = {
                "native": {key: point[key] for key in _FIELDS},
                "polykin": None,
                "polykin_abs_error": None,
            }
        if not include_polykin:
            continue
        # Registry checks the exact distribution pin before loading the optional adapter.
        result = engines.run("polykin", {"f0": f0, "r1": r1, "r2": r2, "X": xs})
        if result["engine_version"] != "0.8.0":
            raise Problem("version_mismatch", "Expected polykin==0.8.0", ["engine"])
        if result["f0"] != f0 or [p["X"] for p in result["points"]] != xs:
            raise Problem("invalid_result", "Misaligned PolyKin drift", ["f0", "X"])
        if polykin["status"] == "not_requested":
            polykin = {
                "status": "compared",
                "engine_version": result["engine_version"],
                "method": result["method"],
                "atol": result["atol"],
                "rtol": result["rtol"],
                "tolerance": result["tolerance"],
                "max_abs_error": maxima,
                "agrees": True,
            }
        for pair in result["points"]:
            entry = points[f0, pair["X"]]
            other = pair["polykin"]
            errors = {k: abs(entry["native"][k] - other[k]) for k in _FIELDS}
            entry.update(polykin=other, polykin_abs_error=errors)
            for key, error in errors.items():
                maxima[key] = max(maxima[key], error)
        polykin["agrees"] = (
            polykin["agrees"] and result["agrees"] and max(maxima.values()) <= result["tolerance"]
        )
    return points, polykin


def _comparisons(
    iupac: dict, polykin: dict, rows: list[dict], observations: list[engine_iupac._Row]
) -> dict:
    # Keep the original V15 verdicts, even when only the refined step passes.
    limits = iupac["tolerances"]
    comparisons = {}
    for step in _STEPS:
        check = iupac["comparisons"][step]
        comparisons[f"iupac_{step}"] = {
            **{key: value for key, value in check.items() if key != "rows"},
            "fraction_tolerance": limits["fraction_abs"],
        }
    if polykin["status"] == "compared":
        # PolyKin checks all three drift fields but has no measured objective of its own.
        predicted = [row["predictions"]["polykin"] for row in rows]
        sse = engine_iupac._sse(observations, predicted, iupac["weighting"])
        diff = iupac["native_sse"] - sse
        threshold = max(limits["sse_abs_floor"], limits["sse_rel"] * sse)
        maximum = polykin["max_abs_error"]["F1_cumulative"]
        comparisons["polykin"] = {
            "native_sse": iupac["native_sse"],
            "reference_sse": sse,
            "sse_diff": diff,
            "sse_abs_diff": abs(diff),
            "sse_tolerance": threshold,
            "agrees_sse": abs(diff) <= threshold,
            "max_abs_fraction_diff": maximum,
            "fraction_tolerance": polykin["tolerance"],
            "agrees_fraction": maximum <= polykin["tolerance"],
        }
    for name, summary in comparisons.items():
        errors = [abs(row["native_minus_reference"][name]) for row in rows]
        summary["worst_fraction_index"] = errors.index(max(errors))
    return comparisons


def run(payload: dict) -> dict:
    """Compare cumulative M1 predictions, never averaging engines or substituting one."""
    if type(payload) is not dict or not all(type(k) is str for k in payload):
        raise Problem("invalid_input", "Expected a strict object", ["payload"])
    include = payload.get("include_polykin")
    if type(include) is not bool:
        raise Problem("invalid_input", "Explicit boolean opt-in required", ["include_polykin"])
    core = {k: v for k, v in payload.items() if k not in ("include_polykin", "grid")}
    # Share the exact adapter schema, including its no-rounding and balance rules.
    r1, r2, weighting, observations = engine_iupac._validate(core)
    groups: dict[float, set[float]] = {}
    for obs in observations:
        groups.setdefault(obs.f0, set()).add(obs.x)
    if len(groups) > _MAX_FEEDS:
        raise Problem("invalid_input", f"At most {_MAX_FEEDS} distinct feeds", ["rows"])
    recommendations = _rank(payload, observations, r1, r2)

    # One adapter run evaluates BOTH recurrences, preserving original observation order.
    iupac = engines.run("iupac", core)
    checks = iupac["comparisons"]
    drift, polykin = _drift(groups, r1, r2, include)
    rows: list[dict] = []
    for i, obs in enumerate(observations):
        point = drift[obs.f0, obs.x]
        native = point["native"]["F1_cumulative"]
        if not math.isclose(native, iupac["rows"][i]["native_F"], rel_tol=0, abs_tol=1e-12):
            raise Problem("numerical_failure", "Inconsistent native prediction", [f"rows[{i}]"])
        references = {f"iupac_{s}": checks[s]["rows"][i]["reference_F"] for s in _STEPS}
        if include:
            references["polykin"] = point["polykin"]["F1_cumulative"]
        predictions = {"native": native, **references}
        rows.append(
            {
                "index": i,
                "f0": obs.f0,
                "X": obs.x,
                "F": obs.f_obs,
                "dF": obs.df,
                **point,
                "predictions": predictions,
                "residuals": {k: v - obs.f_obs for k, v in predictions.items()},
                "native_minus_reference": {k: native - v for k, v in references.items()},
                "numerical_spread": max(predictions.values()) - min(predictions.values()),
            }
        )

    largest = {}
    for name in rows[0]["predictions"]:
        errors = [abs(row["residuals"][name]) for row in rows]
        maximum = max(errors)
        largest[name] = {"index": errors.index(maximum), "value": maximum}

    comparisons = _comparisons(iupac, polykin, rows, observations)
    worst_spread = max(rows, key=lambda row: row["numerical_spread"])
    return {
        "engine": "consensus",
        "evidence": "numerical_comparison",
        "units": "Molar fractions and total molar conversion; ratios dimensionless; dF is SD.",
        "r1": r1,
        "r2": r2,
        "weighting": weighting,
        "native_solver": iupac["native_solver"],
        "iupac_reference": iupac["reference"],
        "polykin": polykin,
        "rows": rows,
        "largest_abs_residual": largest,
        "largest_numerical_spread": {
            "index": worst_spread["index"],
            "value": worst_spread["numerical_spread"],
        },
        "native_sse": iupac["native_sse"],
        "tolerances": iupac["tolerances"],
        "comparisons": comparisons,
        "all_agree": (
            all(c["agrees_fraction"] and c["agrees_sse"] for c in comparisons.values())
            and (not include or polykin["agrees"])
        ),
        "recommendations": recommendations,
        "limitations": [
            "Closed binary terminal model at fixed ratios; no fit or experimental validation.",
            "Residuals are prediction minus supplied F; engine differences are numerical only.",
            "Local Fisher ranks assume independent standard dF, exact feed and conversion.",
            "One candidate at a time for human review; no experiment selected or scheduled.",
        ],
    }
