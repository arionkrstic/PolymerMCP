"""Fast negative controls for the installed-package acceptance command."""

from pathlib import Path
from runpy import run_path

import pytest

acceptance = run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "acceptance.py"))
REFERENCE = {
    "instant": 4 / 7,
    "r1": 2.0,
    "r2": 0.5,
    "X": 0.2,
    "f1": 0.1715728752538099,
    "F1": 0.2928932188134525,
    "F1_cumulative": 0.3137084989847604,
}


@pytest.mark.parametrize("field", REFERENCE)
def test_surface_disagreement(field):
    compare = acceptance["compare"]
    compare("CLI", REFERENCE, REFERENCE)
    with pytest.raises(ValueError, match=f"MCP.*{field}"):
        compare("MCP", {**REFERENCE, field: REFERENCE[field] + 0.001}, REFERENCE)


def test_nonfinite_prediction():
    with pytest.raises(ValueError, match="CLI.*F1_cumulative"):
        acceptance["compare"]("CLI", {**REFERENCE, "F1_cumulative": float("nan")}, REFERENCE)


@pytest.mark.parametrize("change", [{"matched": False}, {"r2": 0.6}])
def test_bad_replay(change):
    replay = {"matched": True, "r1": 2.0, "r2": 0.5, **change}
    with pytest.raises(ValueError, match="replay"):
        acceptance["check_replay"](replay, REFERENCE)
