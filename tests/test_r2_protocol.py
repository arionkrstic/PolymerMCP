"""Synthetic engine requests through the official MCP stdio transport."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

import polymermcp
from polymermcp import engines, server
from polymermcp.store import Project

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    "PYTHONPATH": str(ROOT / "src"),
    "PYTHONNOUSERSITE": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def test_engine_contract() -> None:
    assert Path(polymermcp.__file__).resolve().parent == ROOT / "src" / "polymermcp"
    tools = {tool["name"]: tool for tool in server.schemas()}
    for name in ("poly_engines", "poly_engine"):
        spec = tools[name]
        assert spec["annotations"]["readOnlyHint"] is True
        for key in ("inputSchema", "outputSchema"):
            Draft202012Validator.check_schema(spec[key])
    validator = Draft202012Validator(tools["poly_engine"]["inputSchema"])
    payload = engines.example("iupac")
    args = {"name": "iupac", "payload": payload}
    validator.validate(args)
    assert not validator.is_valid(args | {"name": "polykin"})
    assert not validator.is_valid(args | {"payload": payload | {"path": "input.json"}})
    row = {"f0": 0.5, "X": 0.95, "F": 0.5}
    uniform = {"r1": 0.01, "r2": 100, "weighting": "uniform", "rows": [row] * 40}
    validator.validate(args | {"payload": uniform})
    for changes in (
        {"r1": 0},
        {"r2": 101},
        {"weighting": "inverse_variance"},
        {"rows": []},
        {"rows": [row] * 41},
        {"rows": [row | {"f0": 1}]},
        {"rows": [row | {"X": 0.951}]},
        {"rows": [row | {"F": True}]},
        {"rows": [row | {"dF": 0}]},
        {"rows": [row | {"path": "input.json"}]},
    ):
        assert not validator.is_valid(args | {"payload": uniform | changes}), changes


async def _success(client: ClientSession, name: str, args: dict) -> dict:
    reply = await client.call_tool(name, args)
    assert not reply.isError, reply.content
    assert isinstance(reply.content[0], types.TextContent)
    envelope = reply.structuredContent
    assert envelope and json.loads(reply.content[0].text) == envelope
    assert envelope["run_id"] and envelope["warnings"] == []
    json.dumps(envelope, allow_nan=False)
    return envelope["result"]


async def _error(client: ClientSession, name: str, args: dict, code: str, field: str) -> None:
    reply = await client.call_tool(name, args)
    assert reply.isError and reply.structuredContent is None
    assert isinstance(reply.content[0], types.TextContent)
    assert "DO_NOT_ECHO" not in reply.content[0].text
    detail = json.loads(reply.content[0].text)["error"]
    assert detail["code"] == code and field in detail["fields"], detail
    assert detail["message"] and detail["retryable"] is False


async def _exercise(project: Path, payload: dict, expected: dict | None) -> None:
    missing = expected is None
    if missing:
        args = [str(Path(__file__).resolve()), str(project)]
    else:
        args = ["-m", "polymermcp", "serve", "--project", str(project)]
    params = StdioServerParameters(command=sys.executable, args=["-B", *args], env=ENV, cwd=ROOT)
    async with (
        asyncio.timeout(90),
        stdio_client(params) as streams,
        ClientSession(*streams) as client,
    ):
        await client.initialize()
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        for name in ("poly_engines", "poly_engine"):
            hints = listed[name].annotations
            assert hints and hints.readOnlyHint and hints.openWorldHint is False
        catalog = await _success(client, "poly_engines", {})
        assert catalog["project_required"] is False
        assert set(catalog["engines"]) == {"iupac"}
        entry = catalog["engines"]["iupac"]
        assert entry["builtin"] and not entry["verified"]
        request = {"name": "iupac", "payload": payload}
        if missing:
            assert not entry["available"] and entry["status"] == "adapter_missing"
            await _error(client, "poly_engine", request, "unavailable", "engine")
            return

        assert entry["available"] and entry["status"] == "ready"
        await _error(client, "poly_engine", {"name": "iupac"}, "validation", "payload")
        for value in ("polykin", "baybe", "radonpy", "../DO_NOT_ECHO"):
            await _error(client, "poly_engine", request | {"name": value}, "validation", "name")
        row = {"f0": 0.5, "X": 0.2, "F": 0.5, "dF": 0.01}
        for rows, code, field in (
            ([row] * 41, "validation", "payload.rows"),
            ([row | {"path": "DO_NOT_ECHO"}], "validation", "payload.rows[0]"),
            ([{"f0": 0.5, "X": 0.2, "F": 0.5}], "validation", "payload.rows[0].dF"),
            ([row | {"dF": None}], "validation", "payload.rows[0].dF"),
            ([row | {"X": 0.2001}], "invalid_input", "rows[0].X"),
            ([row | {"f0": 0.01}], "invalid_input", "rows[0].F"),
        ):
            bad = request | {"payload": payload | {"rows": rows}}
            await _error(client, "poly_engine", bad, code, field)
        result = await _success(client, "poly_engine", request)
        assert result == expected
        assert result["evidence"] == "numerical_comparison"
        assert not result["comparisons"]["0.001"]["agrees_fraction"]
        assert result["comparisons"]["0.00001"]["agrees_fraction"]
        uniform = payload | {"weighting": "uniform", "rows": [{"f0": 0.5, "X": 0.2, "F": 0.5}]}
        actual = await _success(client, "poly_engine", request | {"payload": uniform})
        assert actual == engines.run("iupac", uniform)
        instant = await _success(client, "poly_instant", {"f1": 0.5, "r1": 1, "r2": 1})
        assert instant == {"F1": 0.5}


def test_stdio_engine_parity(tmp_path: Path) -> None:
    project = Project(tmp_path / "project", create=True)
    payload = engines.example("iupac")
    expected = engines.run("iupac", payload)
    cli = json.loads(
        subprocess.check_output(
            [sys.executable, "-B", "-m", "polymermcp", "engines", "iupac", "--demo", "--json"],
            cwd=ROOT,
            env=os.environ | ENV,
            timeout=90,
        )
    )
    assert cli["input"] == payload and cli["result"] == expected

    def snapshot() -> dict:
        return {p: p.read_bytes() for p in project.root.rglob("*") if p.is_file()}

    before = snapshot()
    asyncio.run(_exercise(project.root, payload, expected))
    assert snapshot() == before and project.is_empty()


def test_stdio_unavailable(tmp_path: Path) -> None:
    root = tmp_path / "unused"
    asyncio.run(_exercise(root, engines.example("iupac"), None))
    assert not root.exists()


if __name__ == "__main__":
    # Simulate a build without the adapter and unreadable optional distribution metadata.
    assert Path(server.__file__).resolve().parent == ROOT / "src" / "polymermcp"
    with (
        patch.dict(sys.modules, {"polymermcp.engine_iupac": None}),
        patch("importlib.metadata.version", side_effect=OSError("DO_NOT_ECHO")),
    ):
        server.serve(Path(sys.argv[1]))
