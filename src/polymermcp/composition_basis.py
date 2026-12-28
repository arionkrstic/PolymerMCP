"""Offline basis changes for one measured binary composition, never a role change."""

from copy import deepcopy
from fractions import Fraction
from math import hypot

from pydantic import TypeAdapter, ValidationError

from .domain import Identifier, Problem

_VERSION = "composition_basis_v1"
_IDENTIFIER: TypeAdapter[str] = TypeAdapter(Identifier)
_REQUIRED = (
    "version",
    "source_id",
    "evidence",
    "pair",
    "role",
    "basis",
    "fractions",
    "mass_kind",
    "molar_mass_unit",
    "molar_masses",
)
_TOLERANCE = Fraction(1, 10**12)
type _Values = tuple[Fraction, Fraction]


def _invalid(field: str, message: str) -> Problem:
    return Problem("invalid_input", message, [field])


def _record(
    value: object, field: str, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> dict:
    if not isinstance(value, dict):
        raise _invalid(field or "payload", "Expected a JSON object")
    prefix = field + "." if field else ""
    for key in required:
        if key not in value:
            raise _invalid(prefix + key, "Required field is missing")
    for key in value:
        if key not in required and key not in optional:
            if isinstance(key, str) and len(key) <= 96 and key.isidentifier():
                raise _invalid(prefix + key, "Unexpected field")
            raise _invalid(field or "payload", "Unexpected field")
    return value


def _identifier(value: object, field: str) -> str:
    try:
        return _IDENTIFIER.validate_python(value, strict=True)
    except ValidationError:
        raise _invalid(field, "Use 1–96 ASCII letters, digits, underscores or hyphens") from None


def _pair(value: object, field: str) -> dict[str, str]:
    pair = _record(value, field, ("m1_id", "m2_id"))
    first = _identifier(pair["m1_id"], field + ".m1_id")
    second = _identifier(pair["m2_id"], field + ".m2_id")
    if first == second:
        raise _invalid(field, "Use two distinct IDs in feed order")
    return {"m1_id": first, "m2_id": second}


def _numbers(value: object, field: str, low: float = 0, high: float = 1) -> _Values:
    if not isinstance(value, list) or len(value) != 2:
        raise _invalid(field, "Supply two numbers in pair order")
    for number in value:
        if type(number) not in (int, float) or not low <= number <= high:
            raise _invalid(field, f"Expected finite numbers from {low} to {high}")
    # Keep decimal readings exact through closure, including the smaller component.
    return Fraction(str(value[0])), Fraction(str(value[1]))


def _fractions(value: object, field: str) -> _Values:
    a, b = _numbers(value, field)
    if abs(a + b - 1) > _TOLERANCE:
        raise _invalid(field, "Fractions must sum to one within 1e-12; do not use percentages")
    return a, b


def _float(value: Fraction, field: str) -> float:
    result = float(value)
    if value and not result:
        raise _invalid(field, "Nonzero result is below floating-point range")
    return result


def _transform(
    readings: _Values, weights: _Values, errors: _Values | None
) -> tuple[_Values, list[float] | None]:
    a, b = readings
    p, q = weights
    total = p * a + q * b
    composition = p * a / total, q * b / total
    if errors is None:
        return composition, None
    # The Jacobian rows are opposites: pq / total² times (b, -a) and (-b, a).
    scale = p * q / total**2
    first, second = scale * b * errors[0], scale * a * errors[1]
    sigma = hypot(float(first), float(second))
    if sigma == 0 and (first or second):
        raise _invalid("standard_uncertainties", "Uncertainty is below floating-point range")
    return composition, [sigma, sigma]


def _balance(value: object, pair: dict[str, str], role: str, mole: _Values) -> dict:
    if role == "feed":
        raise _invalid("balance", "Check a measured incorporated or residual pool against feed")
    ref = _record(value, "balance", ("pair", "basis", "conversion", "feed_fractions"))
    if _pair(ref["pair"], "balance.pair") != pair:
        raise _invalid("balance.pair", "Feed IDs and order must match the measurement")
    if ref["basis"] != "mole":
        raise _invalid("balance.basis", "Both feed and total conversion must be molar")
    conversion = ref["conversion"]
    if type(conversion) not in (int, float) or not 0 < conversion < 1:
        raise _invalid("balance.conversion", "Use total molar conversion strictly between 0 and 1")
    x = Fraction(str(conversion))
    share = x if role == "incorporated" else 1 - x
    feed = _fractions(ref["feed_fractions"], "balance.feed_fractions")
    total = feed[0] + feed[1]
    inventory = []
    for measured, initial in zip(mole, feed, strict=True):
        amount = share * measured
        # A relative tolerance never grants a trace inventory to an absent species.
        if amount > initial / total * (1 + _TOLERANCE):
            raise Problem(
                "impossible_inventory",
                "Measured pool requires more of a component than the feed supplies",
                ["balance.feed_fractions"],
            )
        inventory.append(_float(amount, "balance.conversion"))
    return {"basis": "mole", "compatible": True, "component_moles_per_feed_mole": inventory}


def convert(payload: dict) -> dict:
    """Return both bases for one binary measurement; see docs/fractions.md for v1."""
    data = _record(payload, "", _REQUIRED, ("standard_uncertainties", "balance"))
    if data["version"] != _VERSION:
        raise _invalid("version", f"Expected {_VERSION}")
    source = _identifier(data["source_id"], "source_id")
    if data["evidence"] not in ("synthetic", "measured"):
        raise _invalid("evidence", "Specify synthetic or measured evidence")
    pair = _pair(data["pair"], "pair")
    role = data["role"]
    if role not in ("feed", "incorporated", "residual"):
        raise _invalid("role", "Specify feed, incorporated or residual")
    basis = data["basis"]
    if basis not in ("mass", "mole"):
        raise _invalid("basis", "Specify mass or mole fractions")
    kind = "repeat_unit" if role == "incorporated" else "monomer"
    if data["mass_kind"] != kind:
        raise _invalid("mass_kind", f"Use {kind} masses for this role")
    if data["molar_mass_unit"] != "g/mol":
        raise _invalid("molar_mass_unit", "Supply molar masses in g/mol")
    masses = _numbers(data["molar_masses"], "molar_masses", 1e-6, 1e9)
    readings = _fractions(data["fractions"], "fractions")
    errors = None
    if "standard_uncertainties" in data:
        errors = _numbers(data["standard_uncertainties"], "standard_uncertainties")

    # Scaling both reciprocal masses by M1*M2 gives (M2, M1).
    identity = (Fraction(1), Fraction(1))
    mole_weights = (masses[1], masses[0]) if basis == "mass" else identity
    mole, mole_sd = _transform(readings, mole_weights, errors)
    mass, mass_sd = _transform(readings, masses if basis == "mole" else identity, errors)
    balance = _balance(data["balance"], pair, role, mole) if "balance" in data else None
    uncertainty = None
    if errors is not None:
        uncertainty = {
            "mole_standard": mole_sd,
            "mass_standard": mass_sd,
            "assumption": "First-order, uncorrelated readings before closure; fixed molar masses.",
        }
    return {
        "version": _VERSION,
        "original": deepcopy(data),
        "pair": pair,
        "role": role,
        "basis": "mole",
        "mole_fractions": [_float(v, "fractions") for v in mole],
        "mass_fractions": [_float(v, "fractions") for v in mass],
        "uncertainty": uncertainty,
        "balance": balance,
        "provenance": {
            "method": "binary_weighted_normalization_v1",
            "input_basis": basis,
            "source_id": source,
            "evidence": data["evidence"],
        },
    }
