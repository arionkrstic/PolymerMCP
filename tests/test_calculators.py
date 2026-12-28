"""Exercise all calculator interfaces without creating or changing a project."""

from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from polymermcp.cli import dispatch, parser
from polymermcp.domain import Problem
from polymermcp.presentation import summarize
from polymermcp.server import schemas
from polymermcp.service import call

CASES = {
    "balance": (
        {"f0": 0.52, "X": 0.5, "f1": 0.3, "F": 0.7, "tolerance": 0.005},
        "minimum_gap",
        0.008,
        "outside",
    ),
    "target": ({"target": 0.4, "X": 0.6, "r1": 2, "r2": 0.5}, "f0", 0.310910766658396, "initial"),
    "sequences": ({"f1": 0.5, "r1": 0, "r2": 0}, "F1", 0.5, "run"),
    "moments": ({"molar_mass": [100, 200], "mass": [1, 1]}, "Mw", 150, "g/mol"),
    "timecourse": (
        {"minutes": [1, 3], "conversion": [0.1, 0.3], "target": 0.2},
        "minutes",
        2,
        "interpolated",
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_calculator(name: str, tmp_path: Path):
    args, key, value, cue = CASES[name]
    flags = []
    for field, arg in args.items():
        flags.append("--" + field.replace("_", "-"))
        flags.extend(map(str, arg if isinstance(arg, list) else [arg]))
    opts = vars(parser().parse_args([name, *flags]))
    result = dispatch(tmp_path, opts.pop("command"), opts)
    tool = next(s for s in schemas() if s["name"] == "poly_" + name)
    Draft202012Validator(tool["inputSchema"]).validate(args)
    Draft202012Validator(tool["outputSchema"]).validate(result)
    assert result["result"][key] == pytest.approx(value)
    assert call(tmp_path, tool["name"], args)["result"] == result["result"]
    assert cue in (summarize(name, result) or "").lower()
    with pytest.raises(Problem):
        call(tmp_path, name, {**args, next(iter(args)): False})
    assert not list(tmp_path.iterdir())
