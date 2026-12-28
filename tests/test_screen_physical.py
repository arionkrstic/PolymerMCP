"""Synthetic Tg checks against a balanced ridge design and exact binary rationals."""

import math
import sys
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from test_review_screen import query, sample, train

from polymermcp import screen


def test_ridge_abstains_at_missing_corner_including_holdouts(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    rows = []
    for i in range(40):
        base = sample(i)
        for suffix, mn, dispersity, tg in (
            ("", 10000, 2, 200),
            ("a", 20000, 1, 200),
            ("b", 20000, 2, 800),
        ):
            rows.append(
                dict(
                    base,
                    record_id=base["record_id"] + suffix,
                    mn_g_mol=mn,
                    dispersity=dispersity,
                    tg_K=tg,
                )
            )
    # Preserve each minimum ID: r04 is supported test, r08 supported calibration.
    for i in (4, 8):
        rows.append(dict(sample(i), record_id=f"r{i:02}c", dispersity=1, tg_K=200))
    model = train(rows)
    report = model.report
    assert report["selected"] == "ridge"
    # The two standardized columns have correlation -1/2 over 60 training rows.
    # Ridge shrinks their joint effect by 30/31: the missing corner is 400 - 800*30/31 K.
    prediction = screen.predict(model, [query(rows[-2])])[0]
    assert prediction["status"] == "abstain" and prediction["reason"]
    assert set(prediction) == {"material_id", "status", "reason"}
    assert report["calibration"]["radius_K"] == pytest.approx(400 / 31, abs=1e-10)
    test = report["test"]
    assert (test["n"], test["abstained"]) == (12, 4)  # r00 unsupported, r04c impossible
    assert test["mae_K"] == pytest.approx(800 / 93, abs=1e-10)


@pytest.mark.parametrize("value", [0.0, math.nan, math.inf, -math.inf])
def test_invalid_kelvin_never_issued(value):
    model = train([sample(i) for i in range(40)])
    invalid = replace(model, _point=lambda x: np.full(len(x), value))
    prediction = screen.predict(invalid, [query(sample(4))])[0]
    assert prediction["status"] == "abstain"
    assert set(prediction) == {"material_id", "status", "reason"}


@pytest.mark.parametrize(
    "center, calibration, observed, coverage",
    [(500, 200.1, 200.1, 1), (500, 200.1, 200.09, 0.75), (300, 199.6, 300, 1), (500, 500, 500, 1)],
)
def test_outward_intervals_and_actual_coverage(center, calibration, observed, coverage):
    rows = [dict(sample(i), tg_K=center) for i in range(40)]
    rows[8]["tg_K"] = calibration
    rows[4]["tg_K"] = observed
    model = train(rows)
    prediction = screen.predict(model, [query(rows[4])])[0]
    assert prediction["estimate"] == center
    lower, upper = prediction["lower90"], prediction["upper90"]
    radius = abs(Fraction(center) - Fraction(calibration))
    assert lower <= center - radius and upper >= center + radius
    if not radius:
        assert lower == center == upper
    test = model.report["test"]
    assert (test["n"], test["abstained"]) == (4, 1)
    assert test["coverage90"] == coverage
    assert test["mean_width_K"] == upper - lower
