"""Mass-weighted moments from already integrated discrete SEC bin masses."""

import json
import math

import pytest

from polymermcp.distribution_moments import mass_moments
from polymermcp.domain import Problem

KEYS = ("Mn", "Mw", "Mz", "dispersity")


def test_hand_example_equal_mass_bins():
    result = mass_moments([100.0, 200.0], [1.0, 1.0])
    assert list(result) == list(KEYS)
    assert set(result) == set(KEYS)
    assert result["Mn"] == pytest.approx(400 / 3)
    assert result["Mw"] == pytest.approx(150.0)
    assert result["Mz"] == pytest.approx(500 / 3)
    assert result["dispersity"] == pytest.approx(1.125)
    assert all(type(value) is float and math.isfinite(value) for value in result.values())
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_monodisperse_bins():
    single = mass_moments([12345.0], [2.5])
    for key in KEYS:
        expected = 1.0 if key == "dispersity" else 12345.0
        assert single[key] == pytest.approx(expected)
    result = mass_moments([500.0, 500.0, 500.0], [1.0, 2.0, 3.0])
    for key in KEYS:
        expected = 1.0 if key == "dispersity" else 500.0
        assert result[key] == pytest.approx(expected)


def test_single_mass_has_exact_unit_dispersity():
    # A reciprocal followed by another reciprocal can round Mn above Mw.
    for bins, masses in [([103], [1]), ([103, 103, 700], [3, 7, 0])]:
        assert mass_moments(bins, masses) == {
            "Mn": 103.0,
            "Mw": 103.0,
            "Mz": 103.0,
            "dispersity": 1.0,
        }


def test_reject_loss_of_precision_in_subnormal_squared_term():
    with pytest.raises(Problem):
        mass_moments([1.6e-162], [1])


def test_arbitrary_mass_scaling():
    molar_mass = [1000.0, 5000.0, 20000.0]
    reference = mass_moments(molar_mass, [1.0, 2.0, 3.0])
    for factor in (1e-12, 7.5, 1e12):
        scaled = mass_moments(molar_mass, [factor * value for value in (1.0, 2.0, 3.0)])
        for key in KEYS:
            assert scaled[key] == pytest.approx(reference[key], rel=1e-12)


def test_zero_mass_bins_have_zero_weight():
    assert mass_moments([100.0, 200.0, 400.0], [1.0, 0.0, 3.0]) == mass_moments(
        [100.0, 400.0], [1.0, 3.0]
    )


def test_bin_widths_are_not_integrated_twice():
    # Mass entries are already integrated bin masses, so unequal spacing between
    # molar masses does not add extra weights.
    result = mass_moments([100.0, 200.0, 1000.0], [1.0, 1.0, 1.0])
    assert result["Mn"] == pytest.approx(187.5)
    assert result["Mw"] == pytest.approx(1300 / 3)
    assert result["Mz"] == pytest.approx(1050000 / 1300)
    assert result["dispersity"] == pytest.approx((1300 / 3) / 187.5)


def test_bin_order_does_not_change_result():
    molar_mass = [100.0, 250.0, 1000.0]
    mass = [0.5, 2.0, 0.25]
    reference = mass_moments(molar_mass, mass)
    for order in ([2, 0, 1], [1, 2, 0], [2, 1, 0]):
        result = mass_moments(
            [molar_mass[index] for index in order],
            [mass[index] for index in order],
        )
        assert result == reference


@pytest.mark.parametrize(
    "molar_mass, mass",
    [
        ([], []),
        ([100.0], []),
        ([100.0, 200.0], [1.0]),
        ([100.0] * 10001, [1.0] * 10001),
        ((100.0,), (1.0,)),
        ("100", [1.0]),
        ([100.0], "1"),
        (None, [1.0]),
        ([True], [1.0]),
        ([100.0], [False]),
        (["100"], [1.0]),
        ([100.0], ["1"]),
        ([100.0, None], [1.0, 1.0]),
        ([0.0], [1.0]),
        ([-100.0], [1.0]),
        ([100.0], [-1.0]),
        ([float("nan")], [1.0]),
        ([float("inf")], [1.0]),
        ([100.0], [float("nan")]),
        ([100.0], [float("inf")]),
        ([100.0], [-float("inf")]),
        ([100.0, 200.0], [0.0, 0.0]),
        ([10**400], [1.0]),
        ([100.0], [10**400]),
        ([1e308], [1.0]),
        ([100.0, 200.0], [1e308, 1e308]),
        ([5e-324], [1.0]),
        ([1e-320, 1e308], [1.0, 1.0]),
        ([1.0, 1.0], [5e-324, 1e308]),
    ],
)
def test_invalid_or_unsafe_inputs_raise_problem(molar_mass, mass):
    with pytest.raises(Problem):
        mass_moments(molar_mass, mass)


def test_maximum_bin_count_is_supported():
    result = mass_moments([750.0] * 10000, [1.0] * 10000)
    assert result["Mn"] == pytest.approx(750.0)
    assert result["Mw"] == pytest.approx(750.0)
    assert result["Mz"] == pytest.approx(750.0)
    assert result["dispersity"] == pytest.approx(1.0)


def test_large_safe_monodisperse_bins_are_supported():
    result = mass_moments([1e150], [1e150])
    assert result["Mn"] == pytest.approx(1e150)
    assert result["Mw"] == pytest.approx(1e150)
    assert result["Mz"] == pytest.approx(1e150)
    assert result["dispersity"] == pytest.approx(1.0)


def _same_values(left, right):
    return len(left) == len(right) and all(
        type(a) is type(b)
        and (
            a == b
            or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        )
        for a, b in zip(left, right, strict=True)
    )


def test_invalid_and_huge_inputs_do_not_mutate_data():
    molar_mass = [100.0, 200.0]
    mass = [1.0, 1.0]
    expected = mass_moments(molar_mass, mass)
    cases = [
        ([100.0, 200.0], [1.0, -1.0]),
        ([float("nan"), 200.0], [1.0, 1.0]),
        ([10**400, 200.0], [1.0, 1.0]),
        ([1e308, 200.0], [1.0, 1.0]),
        ([100.0, 200.0], [1e308, 1e308]),
        ([100.0, 200.0], [10**400, 1.0]),
    ]
    for bad_molar_mass, bad_mass in cases:
        original_molar_mass = bad_molar_mass.copy()
        original_mass = bad_mass.copy()
        with pytest.raises(Problem):
            mass_moments(bad_molar_mass, bad_mass)
        assert _same_values(bad_molar_mass, original_molar_mass)
        assert _same_values(bad_mass, original_mass)
        assert mass_moments([100, 200], [1, 1]) == expected


def test_valid_calls_after_refusals_preserve_native_integer_inputs():
    molar_mass: list[float] = [100, 200]
    mass: list[float] = [1, 1]
    expected = mass_moments(molar_mass, mass)
    with pytest.raises(Problem):
        mass_moments([100, 200], [1, -1])
    result = mass_moments(molar_mass, mass)
    assert result == expected
    assert molar_mass == [100, 200]
    assert mass == [1, 1]
    assert all(type(value) is int for value in molar_mass + mass)
