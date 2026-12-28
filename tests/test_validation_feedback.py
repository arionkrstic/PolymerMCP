"""Check validation feedback at the registered MCP handler, before service dispatch."""

import asyncio
import json

import pytest
from mcp import types

from polymermcp.server import _server

FIT = {
    "request_id": "sample",
    "pair": {"m1_id": "A", "m2_id": "B"},
    "table_id": "table",
    "weighting": "uniform",
    "bootstrap": 10,
    "seed": 1,
}
STAGE = {
    "request_id": "sample",
    "csv": "sample,value\nDO_NOT_ECHO,1\n",
    "evidence": "synthetic",
    "standard": False,
}


def rejected(project, name, arguments):
    handler = _server(project).request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(
        params=types.CallToolRequestParams(name=name, arguments=arguments)
    )
    reply = asyncio.run(handler(request)).root
    assert reply.isError and reply.structuredContent is None
    assert "DO_NOT_ECHO" not in reply.model_dump_json()
    (block,) = reply.content
    error = json.loads(block.text)["error"]
    assert error["code"] == "validation" and error["retryable"] is False
    return error


@pytest.mark.parametrize("value", [0, 5001, "DO_NOT_ECHO"])
def test_bootstrap_range(tmp_path, value):
    error = rejected(tmp_path, "poly_fit", FIT | {"bootstrap": value})
    assert error["fields"] == ["bootstrap"]
    assert error["message"] == "Use an integer from 1 to 5000 (inclusive)"


def test_nested_conversion_excludes_endpoints(tmp_path):
    point = {"f0": 0.5, "X": 0.2, "dF": 0.01}
    args = {"job_id": "sample", "grid": [point, point | {"X": 1}]}
    error = rejected(tmp_path, "poly_information", args)
    assert error["fields"] == ["grid[1].X"]
    assert error["message"] == "Use a number greater than 0 and less than 1"


def test_missing_nested_field(tmp_path):
    error = rejected(tmp_path, "poly_fit", FIT | {"pair": {"m1_id": "DO_NOT_ECHO"}})
    assert error["fields"] == ["pair.m2_id"]
    assert "required" in error["message"].lower()


def test_unknown_fields_only_identify_known_parent(tmp_path):
    pair = FIT["pair"] | {"DO_NOT_ECHO_key": "DO_NOT_ECHO_value"}
    nested = rejected(tmp_path, "poly_fit", FIT | {"pair": pair})
    assert nested["fields"] == ["pair"]
    root = rejected(tmp_path, "poly_stage", STAGE | {"DO_NOT_ECHO_key": 1})
    assert root["fields"] == []
    assert root["message"] == nested["message"] == "Remove unrecognized fields"


def test_stage_shows_only_schema_choices(tmp_path):
    error = rejected(tmp_path, "poly_stage", STAGE | {"evidence": STAGE["csv"]})
    assert error["fields"] == ["evidence"]
    assert error["message"] == "Choose one of: measured, synthetic, simulated"
