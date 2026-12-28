"""Independent arithmetic oracles for synthetic binary compositions."""

import json
from copy import deepcopy
from math import sqrt

import pytest

from polymermcp.composition_basis import convert
from polymermcp.domain import Problem


def measurement(**changes):
    return {
        "version": "composition_basis_v1",
        "source_id": "demo_1",
        "evidence": "synthetic",
        "pair": {"m1_id": "A", "m2_id": "B"},
        "role": "feed",
        "basis": "mass",
        "fractions": [0.5, 0.5],
        "mass_kind": "monomer",
        "molar_mass_unit": "g/mol",
        "molar_masses": [50, 150],
        **changes,
    }


def reference(**changes):
    return {
        "pair": {"m1_id": "A", "m2_id": "B"},
        "basis": "mole",
        "conversion": 0.25,
        "feed_fractions": [0.25, 0.75],
        **changes,
    }


def reject(payload, field, code="invalid_input"):
    with pytest.raises(Problem) as exc:
        convert(payload)
    detail = exc.value.detail
    assert detail["code"] == code
    assert detail["fields"] == [field]
    assert detail["message"] and not detail["retryable"]
    json.dumps(detail, allow_nan=False)


def test_documented_example_and_independent_record():
    payload = measurement()
    snapshot = deepcopy(payload)
    result = convert(payload)
    # A 300 g sample contains 150/50 = 3 mol A and 150/150 = 1 mol B.
    assert result["mole_fractions"] == [0.75, 0.25]
    assert result["mass_fractions"] == [0.5, 0.5]
    assert result["version"] == payload["version"]
    assert result["basis"] == "mole" and result["role"] == "feed"
    assert result["pair"] == payload["pair"]
    assert result["balance"] is None and result["uncertainty"] is None
    assert "incorporated" not in result
    assert result["provenance"]["source_id"] == "demo_1"
    assert result["provenance"]["evidence"] == "synthetic"
    assert result["provenance"]["input_basis"] == "mass"
    assert payload == snapshot
    payload["fractions"][0] = 0
    payload["pair"]["m1_id"] = "changed"
    assert result["original"] == snapshot
    assert result["pair"] == snapshot["pair"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_mole_to_mass_round_trip_with_repeat_unit_masses():
    # One mole of A units and three of B: 50 g A in 500 g of units.
    data = measurement(
        basis="mole", role="incorporated", mass_kind="repeat_unit", fractions=[0.25, 0.75]
    )
    result = convert(data)
    assert result["mass_fractions"] == pytest.approx([0.1, 0.9], abs=1e-15)
    back = convert({**data, "basis": "mass", "fractions": result["mass_fractions"]})
    assert back["mole_fractions"] == pytest.approx(data["fractions"], abs=1e-15)
    assert back["role"] == "incorporated"


@pytest.mark.parametrize("basis", ["mole", "mass"])
def test_exchange_preserves_trace_and_uncertainty(basis):
    data = measurement(
        basis=basis, role="residual", fractions=[1, 1e-20], standard_uncertainties=[0, 1e-22]
    )
    forward = convert(data)
    data["pair"] = {"m1_id": "B", "m2_id": "A"}
    for key in ("fractions", "molar_masses", "standard_uncertainties"):
        data[key].reverse()
    reverse = convert(data)
    expected = 1e-20 / 3 if basis == "mass" else 1e-20
    assert forward["mole_fractions"][1] == pytest.approx(expected, rel=1e-14, abs=0)
    for key in ("mole_fractions", "mass_fractions"):
        assert reverse[key] == forward[key][::-1]
    assert reverse["uncertainty"] == forward["uncertainty"]
    assert reverse["pair"] == data["pair"]


def test_jacobian_uses_both_independent_readings_before_closure():
    # x_A = 3a/(3a+b). At a=b=1/2 its derivatives are +3/8 and -3/8.
    result = convert(measurement(standard_uncertainties=[0.03, 0.04]))
    uncertainty = result["uncertainty"]
    assert uncertainty["mole_standard"] == pytest.approx([0.01875] * 2, abs=1e-15)
    assert uncertainty["mass_standard"] == pytest.approx([0.025] * 2, abs=1e-15)
    assert "uncorrelated" in uncertainty["assumption"]
    # Mole inputs also close: derivatives at (0.2, 0.8) are +0.8 and -0.2.
    result = convert(
        measurement(basis="mole", fractions=[0.2, 0.8], standard_uncertainties=[0.01, 0.02])
    )
    expected = sqrt(0.008**2 + 0.004**2)
    assert result["uncertainty"]["mole_standard"] == pytest.approx([expected] * 2, abs=1e-15)
    # w_A = a/(a+3b); its gradient here is (60/169, -15/169).
    mass_sd = sqrt(0.6**2 + 0.3**2) / 169
    assert result["uncertainty"]["mass_standard"] == pytest.approx([mass_sd] * 2, abs=1e-15)


def test_exact_depletion_and_small_rounding_error():
    result = convert(measurement(fractions=[1, 0], standard_uncertainties=[0, 0]))
    assert result["mole_fractions"] == [1, 0]
    assert result["uncertainty"]["mole_standard"] == [0, 0]
    rounded = measurement(fractions=[0.5, 0.5 + 1e-13])
    result = convert(rounded)
    assert result["original"] == rounded
    assert sum(result["mass_fractions"]) == pytest.approx(1, abs=1e-15)


@pytest.mark.parametrize(
    "role,kind,share", [("incorporated", "repeat_unit", 0.25), ("residual", "monomer", 0.75)]
)
def test_balance_checks_measured_role_after_conversion(role, kind, share):
    # Equal masses imply 75 mol% A; feed supplies exactly the A needed by this pool.
    feed_a = share * 0.75
    data = measurement(
        role=role, mass_kind=kind, balance=reference(feed_fractions=[feed_a, 1 - feed_a])
    )
    checked = convert(data)["balance"]
    assert checked["compatible"] and checked["basis"] == "mole"
    assert checked["component_moles_per_feed_mole"] == [feed_a, share * 0.25]
    # A mass-based check would incorrectly accept this A inventory.
    data["balance"]["feed_fractions"] = [feed_a - 0.01, 1 - feed_a + 0.01]
    reject(data, "balance.feed_fractions", "impossible_inventory")
    # Also check the second component, even when it is only a trace.
    data["fractions"] = [1, 1e-20]
    data["balance"]["feed_fractions"] = [1, 0]
    reject(data, "balance.feed_fractions", "impossible_inventory")


@pytest.mark.parametrize(
    "changes,field",
    [
        ({"version": "v2"}, "version"),
        ({"basis": "wt%"}, "basis"),
        ({"role": "instantaneous"}, "role"),
        ({"evidence": "predicted"}, "evidence"),
        ({"source_id": "../file"}, "source_id"),
        ({"pair": None}, "pair"),
        ({"pair": {"m1_id": "A", "m2_id": "A"}}, "pair"),
        ({"pair": {"m1_id": "A", "m2_id": "../B"}}, "pair.m2_id"),
        ({"molar_mass_unit": "kg/mol"}, "molar_mass_unit"),
        ({"mass_kind": "repeat_unit"}, "mass_kind"),
        ({"role": "incorporated"}, "mass_kind"),
        ({"role": "residual", "mass_kind": "repeat_unit"}, "mass_kind"),
        ({"balance": reference()}, "balance"),
        ({"conversion": 0.5}, "conversion"),
        ({"path": "input.csv"}, "path"),
    ],
)
def test_reject_ambiguous_or_incompatible_data(changes, field):
    reject(measurement(**changes), field)


@pytest.mark.parametrize("field", list(measurement()))
def test_no_implicit_defaults(field):
    data = measurement()
    del data[field]
    reject(data, field)


@pytest.mark.parametrize(
    "key,value",
    [
        ("fractions", [50, 50]),
        ("fractions", [0.5, 0.500001]),
        ("fractions", [0, 0]),
        ("fractions", [-1e-14, 1]),
        ("fractions", [1, 5e-324]),  # Nonzero B would underflow on the mole basis.
        ("fractions", [True, 0]),
        ("fractions", ["0.4", 0.6]),
        ("fractions", [float("nan"), 1]),
        ("fractions", [1]),
        ("fractions", [0.2, 0.4, 0.4]),
        ("fractions", (0.5, 0.5)),
        ("molar_masses", [0, 1]),
        ("molar_masses", [1, -1]),
        ("molar_masses", [1e-7, 10]),
        ("molar_masses", [1, 1e10]),
        ("molar_masses", [True, 10]),
        ("molar_masses", [100, 10**400]),
        ("molar_masses", [float("inf"), 1]),
        ("standard_uncertainties", [0.1]),
        ("standard_uncertainties", [0.1, -0.1]),
        ("standard_uncertainties", [0, 1.1]),
        ("standard_uncertainties", [0, float("nan")]),
    ],
)
def test_strict_numeric_pairs(key, value):
    reject(measurement(**{key: value}), key)


@pytest.mark.parametrize(
    "changes,field",
    [
        ({"basis": "mass"}, "balance.basis"),
        ({"conversion": True}, "balance.conversion"),
        ({"conversion": 0}, "balance.conversion"),
        ({"conversion": 1}, "balance.conversion"),
        ({"conversion": 25}, "balance.conversion"),
        ({"feed_fractions": [0.3, 0.9]}, "balance.feed_fractions"),
        ({"pair": {"m1_id": "B", "m2_id": "A"}}, "balance.pair"),
    ],
)
def test_balance_requires_matching_order_and_total_mole_conversion(changes, field):
    reject(measurement(role="residual", balance=reference(**changes)), field)


def test_missing_balance_basis_or_non_object():
    ref = reference()
    del ref["basis"]
    reject(measurement(role="residual", balance=ref), "balance.basis")
    reject(measurement(role="residual", balance=None), "balance")
    reject([], "payload")
