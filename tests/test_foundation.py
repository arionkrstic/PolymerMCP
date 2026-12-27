import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator


def test_contract():
    tools = json.loads(Path("schemas/starter.json").read_text())["tools"]
    assert len({t["name"] for t in tools}) == 12
    for t in tools:
        for field in ("inputSchema", "outputSchema"):
            Draft202012Validator.check_schema(t[field])


def test_physical_rows():
    from polymermcp.domain import Observation

    row = {"run_id": "a", "group": "g", "f0": 0.5, "X": 0.4, "F": 0.5, "dF": None}
    assert Observation(**row).F == 0.5
    for bad in [
        {"X": 1},
        {"f0": True},
        {"dF": 0},
        {"F": float("nan")},
        {"f0": 0.01, "F": 0.9},
        {"X": 0},
    ]:
        with pytest.raises(ValueError):
            Observation(**(row | bad))


def test_doctor():
    from polymermcp.domain import capabilities

    info = capabilities()
    assert info["scipy"]["version"]
    assert "available" in info["baybe"]
