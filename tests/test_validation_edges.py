"""Synthetic checks independent of the numerical drift solver."""

import pytest

from polymermcp.domain import Problem
from polymermcp.validation import validate_holdout


def aliquot(run, f, z, group=None):
    # For (r1, r2) = (3, 1/3), d log M1 = 3 d log M2. Residual inventories
    # are therefore f*z**3 and (1-f)*z when M2 retains fraction z.
    x = f * (1 - z**3) + (1 - f) * (1 - z)
    return {"run_id": run, "group": group or run, "f0": f, "X": x, "F": f * (1 - z**3) / x}


@pytest.fixture
def train():
    return [aliquot(g, f, 0.75) for g, f in zip("abcd", (0.125, 0.375, 0.625, 0.875))]


def test_known_ratios_and_unequal_held_runs(train):
    held = [aliquot("u", 0.5, z, "test") for z in (0.75, 0.5)] + [aliquot("v", 0.25, 0.5, "test")]
    expected = [row["F"] for row in held]
    held[0]["F"] += 0.03
    report = validate_holdout(train + held, groups=["test"], bootstrap=0, seed=0)
    assert [report["fit"][k] for k in ("r1", "r2")] == pytest.approx([3, 1 / 3], abs=1e-7)
    assert [p["predicted"] for p in report["points"]] == pytest.approx(expected, abs=1e-8)
    assert report["metrics"]["mae"] == pytest.approx(0.01, abs=1e-8)
    assert report["metrics"]["bias"] == pytest.approx(-0.01, abs=1e-8)


def test_pure_controls_are_not_evidence_for_ratios(train):
    controls = [aliquot("zero", 0, 0.5), aliquot("one", 1, 0.5)]
    report = validate_holdout(train + controls, groups=["zero", "one"], bootstrap=0)
    assert report["metrics"]["mae"] == report["metrics"]["baseline_mae"] == 0
    assert any("pure feed" in note.lower() for note in report["limitations"])

    # Neither controls nor held groups count toward the three mixed training groups.
    with pytest.raises(Problem, match="weak_identification") as err:
        validate_holdout(train + controls, groups=["a", "b"], bootstrap=0)
    assert err.value.detail["code"] == "inconclusive"


def test_alternating_fit_cannot_score_beyond_exhaustion(train):
    # (0, 0) consumes equal amounts. At f0=1/4 the model cannot reach X=5/8,
    # even though the held observation itself satisfies material balance.
    alternating = [dict(row, X=0.125, F=0.5) for row in train]
    held = {"run_id": "e", "group": "e", "f0": 0.25, "X": 0.625, "F": 0.375}
    with pytest.raises(Problem) as err:
        validate_holdout(alternating + [held], groups=["e"], bootstrap=0)
    assert err.value.detail["code"] == "exhausted"


@pytest.mark.parametrize("delta", [-5e-13, 5e-13])
def test_nearby_feed_in_another_run_cannot_cross_split(train, delta):
    with pytest.raises(Problem, match="overlap"):
        validate_holdout(train + [aliquot("test", 0.375 + delta, 0.5)], groups=["test"])


@pytest.mark.parametrize(
    "n, draws, code",
    [(5, 5001, "invalid_input"), (101, 5000, "invalid_input"), (100, 5000, "cancelled")],
)
def test_bootstrap_budget_counts_held_predictions_before_fit(train, n, draws, code):
    held = [aliquot(str(i), 0.5, 0.5, "test") for i in range(n - len(train))]
    with pytest.raises(Problem) as err:
        validate_holdout(train + held, groups=["test"], bootstrap=draws, cancelled=lambda: True)
    assert err.value.detail["code"] == code
