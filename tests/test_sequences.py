import json
import math
import sys

import numpy as np
import pytest

from polymermcp.domain import Problem
from polymermcp.sequences import sequence_stats


def test_ideal_asymmetric_analytic():
    # r1*r2 = 1: rows are [F1, 1-F1] = [4/7, 3/7], so the chain is Bernoulli(4/7).
    result = sequence_stats(0.4, 2.0, 0.5)
    assert list(result) == ["F1", "transition", "dyads", "triads", "mean_run"]
    assert result["F1"] == pytest.approx(4 / 7, abs=1e-15)
    assert result["transition"] == pytest.approx(
        np.array([[4 / 7, 3 / 7], [4 / 7, 3 / 7]]), abs=1e-15
    )
    assert list(result["dyads"]) == ["11", "12", "21", "22"]
    assert result["dyads"] == pytest.approx(
        {"11": 16 / 49, "12": 12 / 49, "21": 12 / 49, "22": 9 / 49}, abs=1e-15
    )
    assert list(result["triads"]) == [
        "111",
        "112",
        "121",
        "122",
        "211",
        "212",
        "221",
        "222",
    ]
    assert result["triads"] == pytest.approx(
        {
            "111": 64 / 343,
            "112": 48 / 343,
            "121": 48 / 343,
            "122": 36 / 343,
            "211": 48 / 343,
            "212": 36 / 343,
            "221": 36 / 343,
            "222": 27 / 343,
        },
        abs=1e-15,
    )
    assert result["mean_run"] == pytest.approx([7 / 3, 7 / 4], abs=1e-15)


def test_alternating_zero_ratios():
    result = sequence_stats(0.3, 0.0, 0.0)
    assert result["F1"] == 0.5
    assert result["transition"] == [[0.0, 1.0], [1.0, 0.0]]
    assert result["dyads"] == {"11": 0.0, "12": 0.5, "21": 0.5, "22": 0.0}
    assert result["triads"] == {
        "111": 0.0,
        "112": 0.0,
        "121": 0.5,
        "122": 0.0,
        "211": 0.0,
        "212": 0.5,
        "221": 0.0,
        "222": 0.0,
    }
    assert result["mean_run"] == [1.0, 1.0]


def test_one_zero_ratio_analytic():
    result = sequence_stats(1 / 3, 0.0, 1.0)
    assert result["F1"] == pytest.approx(1 / 4, abs=1e-15)
    assert result["transition"] == pytest.approx(np.array([[0.0, 1.0], [1 / 3, 2 / 3]]), abs=1e-15)
    assert result["dyads"] == pytest.approx(
        {"11": 0.0, "12": 1 / 4, "21": 1 / 4, "22": 1 / 2}, abs=1e-15
    )
    assert result["triads"] == pytest.approx(
        {
            "111": 0.0,
            "112": 0.0,
            "121": 1 / 12,
            "122": 1 / 6,
            "211": 0.0,
            "212": 1 / 4,
            "221": 1 / 6,
            "222": 1 / 3,
        },
        abs=1e-15,
    )
    assert result["mean_run"] == pytest.approx([1.0, 3.0], abs=1e-15)


@pytest.mark.parametrize(
    "f1,r1,r2",
    [(0.37, 2.3, 0.7), (0.25, 0.0, 2.0), (0.8, 5.0, 0.0), (0.4, 2.0, 0.5)],
)
def test_label_exchange(f1, r1, r2):
    original = sequence_stats(f1, r1, r2)
    swapped = sequence_stats(1.0 - f1, r2, r1)
    assert swapped["F1"] == pytest.approx(1.0 - original["F1"], abs=1e-14)
    transition = original["transition"]
    assert swapped["transition"] == pytest.approx(
        np.array(transition)[::-1, ::-1],
        abs=1e-15,
    )
    for left, right in (("11", "22"), ("12", "21")):
        assert swapped["dyads"][left] == pytest.approx(original["dyads"][right], abs=1e-15)
        assert swapped["dyads"][right] == pytest.approx(original["dyads"][left], abs=1e-15)
    for key in original["triads"]:
        complement = key.translate(str.maketrans("12", "21"))
        assert swapped["triads"][key] == pytest.approx(original["triads"][complement], abs=1e-15)
    assert swapped["mean_run"] == pytest.approx(
        [original["mean_run"][1], original["mean_run"][0]], abs=1e-14
    )


@pytest.mark.parametrize(
    "f1,r1,r2",
    [(0.23, 1.7, 0.4), (0.5, 0.2, 3.1), (0.6, 0.0, 1.0), (0.3, 0.0, 0.0)],
)
def test_sums_and_marginals(f1, r1, r2):
    result = sequence_stats(f1, r1, r2)
    F1 = result["F1"]
    transition = result["transition"]
    assert len(transition) == 2 and all(len(row) == 2 for row in transition)
    for row in transition:
        assert all(0.0 <= value <= 1.0 for value in row)
        assert sum(row) == pytest.approx(1.0, abs=1e-14)

    dyads = result["dyads"]
    triads = result["triads"]
    assert list(dyads) == ["11", "12", "21", "22"]
    assert list(triads) == ["111", "112", "121", "122", "211", "212", "221", "222"]
    assert all(0.0 <= value <= 1.0 for value in dyads.values())
    assert all(0.0 <= value <= 1.0 for value in triads.values())
    assert sum(dyads.values()) == pytest.approx(1.0, abs=1e-14)
    assert sum(triads.values()) == pytest.approx(1.0, abs=1e-14)

    assert dyads["11"] + dyads["12"] == pytest.approx(F1, abs=1e-14)
    assert dyads["21"] + dyads["22"] == pytest.approx(1.0 - F1, abs=1e-14)
    assert dyads["11"] + dyads["21"] == pytest.approx(F1, abs=1e-14)
    assert dyads["12"] + dyads["22"] == pytest.approx(1.0 - F1, abs=1e-14)
    assert dyads["12"] == pytest.approx(dyads["21"], abs=1e-14)

    for first in ("1", "2"):
        for second in ("1", "2"):
            key = first + second
            assert triads[key + "1"] + triads[key + "2"] == pytest.approx(dyads[key], abs=1e-14)
            assert triads["1" + key] + triads["2" + key] == pytest.approx(dyads[key], abs=1e-14)

    assert result["mean_run"] == pytest.approx(
        [1.0 / transition[0][1], 1.0 / transition[1][0]], abs=1e-13
    )
    assert result["mean_run"] == pytest.approx(
        [F1 / dyads["12"], (1.0 - F1) / dyads["21"]], abs=1e-13
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def _leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def test_plain_json_fresh_results_and_no_mutation():
    first = sequence_stats(0.4, 2.0, 0.5)
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert all(type(value) is float and math.isfinite(value) for value in _leaves(first))
    first["dyads"]["11"] = 0.0
    first["triads"]["111"] = 0.0
    first["mean_run"][0] = 0.0
    second = sequence_stats(0.4, 2.0, 0.5)
    assert second["dyads"]["11"] != 0.0
    assert second["triads"]["111"] != 0.0
    assert second["mean_run"][0] != 0.0


@pytest.mark.parametrize(
    "f1",
    [0.0, 1.0, -0.1, 1.1, True, False, "0.5", None, math.nan, math.inf, -math.inf, 10**400],
)
def test_invalid_feed(f1):
    with pytest.raises(Problem) as error:
        sequence_stats(f1, 1.0, 1.0)
    assert error.value.detail["code"] == "invalid_input"


@pytest.mark.parametrize(
    "ratio",
    [-0.1, -1e-12, True, False, "1", None, math.nan, math.inf, -math.inf, 10**400],
)
@pytest.mark.parametrize("index", [1, 2])
def test_invalid_ratio(index, ratio):
    args = [0.5, 1.0, 1.0]
    args[index] = ratio
    with pytest.raises(Problem) as error:
        sequence_stats(*args)
    assert error.value.detail["code"] == "invalid_input"


def test_unrepresentable_outputs_raise_problem():
    with pytest.raises(Problem) as error:
        sequence_stats(0.99, 1e308, 0.5)
    assert error.value.detail["code"] == "numerical_failure"
    with pytest.raises(Problem) as error:
        sequence_stats(1e-320, 1.0, 1.0)
    assert error.value.detail["code"] == "numerical_failure"


@pytest.mark.parametrize("r1,r2", [(1e-200, 1), (1, 1e-200), (1e-200, 0)])
def test_positive_triad_must_not_underflow_to_structural_zero(r1, r2):
    with pytest.raises(Problem) as error:
        sequence_stats(0.5, r1, r2)
    assert error.value.detail["code"] == "numerical_failure"


def test_valid_call_after_refusal():
    for args in [(0.0, 1.0, 1.0), (0.5, math.nan, 1.0), (0.5, 1.0, True)]:
        with pytest.raises(Problem):
            sequence_stats(*args)
    result = sequence_stats(0.4, 2.0, 0.5)
    assert result["F1"] == pytest.approx(4 / 7, abs=1e-15)


def test_extreme_finite_inputs_stay_finite_or_refuse():
    result = sequence_stats(0.5, 1e30, 1.0)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert all(math.isfinite(value) for value in _leaves(result))
    with pytest.raises(Problem):
        sequence_stats(0.75, sys.float_info.max, 1.0)
