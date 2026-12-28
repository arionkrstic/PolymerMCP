"""Exercise the package registry and real SDK transport, not the future CLI/service."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl

from polymermcp import server
from polymermcp.domain import Problem

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "tests" / "synthetic-project"
STARTER = ["register", "ingest", "instant", "drift", "fit", "job", "cancel", "provenance"]
STAGE = {"request_id": "r1", "csv": "a,b\n1,2\n", "evidence": "synthetic", "standard": False}
POINT = {"f0": 0.4, "X": 0.3, "dF": 0.02}
EXTENSIONS = {
    "capabilities": {},
    "history": {},
    "describe": {"table_id": "t"},
    "stage": STAGE,
    "result": {"job_id": "j"},
    "lookup": {"evidence": "measured", "limit": 1},
    "append": {
        "previous": "t",
        "manifest_id": "m",
        "artifact_id": "a",
        "format": "iupac_v1",
        "request_id": "q",
    },
    "predict": {"job_id": "j", "f0": 0.5, "X": 0.4},
    "information": {"job_id": "j", "grid": [POINT]},
    "export": {"request_id": "r2", "job_id": "j"},
    "replay": {"job_id": "j"},
    "artifact": {"artifact_id": "a_1"},
}


def test_registry_matches_starter_and_is_independent_of_callers():
    snapshot = json.loads((ROOT / "schemas/starter.json").read_text(encoding="utf-8"))
    original = {tool["name"]: tool for tool in snapshot["tools"]}
    tools = server.schemas()
    registry = {tool["name"]: tool for tool in tools}
    assert len(tools) == len(registry) == 27
    assert registry.keys() == {
        "poly_" + key
        for key in [
            *STARTER,
            *EXTENSIONS,
            "balance",
            "target",
            "sequences",
            "moments",
            "timecourse",
            "engines",
            "engine",
        ]
    }
    for name in STARTER:
        key = "poly_" + name
        assert registry[key] == original[key]
    for tool in tools:
        for schema in ("inputSchema", "outputSchema"):
            Draft202012Validator.check_schema(tool[schema])
    tools[0]["inputSchema"]["properties"].clear()
    assert server.schemas()[0] == original["poly_register"]


def test_extensions_closed_inputs_and_stage_output():
    registry = {tool["name"]: tool for tool in server.schemas()}
    for name, args in EXTENSIONS.items():
        validator = Draft202012Validator(registry["poly_" + name]["inputSchema"])
        validator.validate(args)
        assert not validator.is_valid(args | {"path": "not-a-path"})
        for field in args:
            assert not validator.is_valid({k: v for k, v in args.items() if k != field})
    stage = registry["poly_stage"]
    for evidence in ("measured", "simulated", "synthetic"):
        Draft202012Validator(stage["inputSchema"]).validate(STAGE | {"evidence": evidence})
    output = Draft202012Validator(stage["outputSchema"])
    envelope: dict = {"run_id": "r", "warnings": [], "result": {"artifact_id": "a"}}
    assert not output.is_valid(envelope)
    envelope["result"].update(manifest_id="m", extra=True)
    output.validate(envelope)
    information = Draft202012Validator(registry["poly_information"]["inputSchema"])
    for grid in ([], [POINT] * 201, [POINT | {"X": 1}], [POINT | {"dF": 0}], [POINT | {"f0": -1}]):
        assert not information.is_valid({"job_id": "j", "grid": grid})


# This file doubles as the child process entry point. No project files are created.
def call(project: Path, name: str, args: dict) -> dict:
    assert project == PROJECT
    result: dict
    if name == "poly_instant":
        result = {"F1": args["f1"]}
    elif name == "poly_stage":
        result = {"artifact_id": "a_1", "manifest_id": "m", "evidence": args["evidence"]}
    elif name == "poly_artifact":
        result = {"text": resource(project, args["artifact_id"])}
    elif name == "poly_result" and args["job_id"] == "bad":
        raise Problem("pending", "Not ready", ["job_id"], retryable=True)
    elif name == "poly_result" and args["job_id"] == "broken":
        raise RuntimeError("DO_NOT_ECHO")
    elif name == "poly_job":
        result = {"wrong_shape": "DO_NOT_ECHO"}
    else:
        result = {"name": name, "args": args}
    return {"run_id": "run_1", "warnings": ["synthetic"], "result": result}


def resource(project: Path, artifact_id: str) -> str:
    assert project == PROJECT
    if artifact_id == "missing":
        raise Problem("not_found", "No such artifact")
    if artifact_id == "large":
        return "é" * (2 * 1024**2 + 1)
    if artifact_id == "broken":
        raise RuntimeError("DO_NOT_ECHO")
    return f"synthetic μ: {artifact_id}"


async def check_tools(client: ClientSession):
    listed = (await client.list_tools()).tools
    advertised = [tool.model_dump(by_alias=True, exclude_none=True) for tool in listed]
    assert advertised == server.schemas()
    for name, args in {**EXTENSIONS, "instant": {"f1": 0.2, "r1": 1, "r2": 1}}.items():
        reply = await client.call_tool("poly_" + name, args)
        assert not reply.isError, reply.content
        assert len(reply.content) == 1 and isinstance(reply.content[0], types.TextContent)
        envelope = reply.structuredContent
        assert envelope and json.loads(reply.content[0].text) == envelope
        assert envelope["run_id"] == "run_1" and envelope["warnings"] == ["synthetic"]
        result = envelope["result"]
        if name == "instant":
            assert result == {"F1": 0.2}
        elif name == "stage":
            assert result == {"artifact_id": "a_1", "manifest_id": "m", "evidence": "synthetic"}
        elif name == "artifact":
            assert result == {"text": "synthetic μ: a_1"}
        else:
            assert result == {"name": "poly_" + name, "args": args}


async def check_errors(client: ClientSession):
    cases: list[tuple[str, dict, str]] = [
        ("poly_install", {}, "unknown_tool"),
        ("poly_stage", STAGE | {"path": "DO_NOT_ECHO"}, "validation"),
        ("poly_stage", STAGE | {"standard": 0}, "validation"),
        ("poly_stage", STAGE | {"csv": "é" * (2 * 1024**2 + 1)}, "too_large"),
        ("poly_stage", STAGE | {"evidence": "predicted"}, "validation"),
        ("poly_artifact", {"artifact_id": "../a"}, "validation"),
        ("poly_artifact", {"artifact_id": "a\n"}, "validation"),
        ("poly_artifact", {"artifact_id": "large"}, "too_large"),
        ("poly_result", {"job_id": "bad"}, "pending"),
        ("poly_result", {"job_id": "broken"}, "internal"),
        ("poly_job", {"job_id": "bad_output"}, "internal"),
    ]
    for name, args, code in cases:
        reply = await client.call_tool(name, args)
        assert reply.isError and reply.structuredContent is None, (name, code)
        assert "DO_NOT_ECHO" not in str(reply)
        assert isinstance(reply.content[0], types.TextContent)
        error = json.loads(reply.content[0].text)["error"]
        assert error["code"] == code
        if code == "pending":
            assert error == Problem("pending", "Not ready", ["job_id"], True).detail


async def check_resources(client: ClientSession):
    assert not (await client.list_resources()).resources
    templates = (await client.list_resource_templates()).resourceTemplates
    prefix = "polymer://artifacts/"
    assert [t.uriTemplate for t in templates] == [prefix + "{artifact_id}"]
    for uri in [
        "file:///a",
        "polymer://other/a",
        prefix,
        prefix + "a/b",
        prefix + "a%2Fb",
        prefix + "a?x=1",
        prefix + "a#part",
        prefix + "a" * 97,
        prefix + "missing",
        prefix + "broken",
        prefix + "large",
    ]:
        with pytest.raises(McpError) as caught:
            await client.read_resource(AnyUrl(uri))
        error = caught.value.error
        assert "DO_NOT_ECHO" not in str(error)
        if uri == prefix + "missing":
            assert error.code == -32002 and error.data["code"] == "not_found"
        elif uri == prefix + "large":
            assert error.data["code"] == "too_large"
        elif uri == prefix + "broken":
            assert error.code == types.INTERNAL_ERROR
        else:
            assert error.code == types.INVALID_PARAMS
    reply = await client.read_resource(AnyUrl(prefix + "a_1"))
    assert len(reply.contents) == 1
    item = reply.contents[0]
    assert isinstance(item, types.TextResourceContents)
    assert item.text == "synthetic μ: a_1" and item.mimeType == "text/plain"


async def exercise_stdio():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", str(Path(__file__).resolve())],
        cwd=ROOT,
        env={
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONNOUSERSITE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "BLIS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
    )
    async with (
        asyncio.timeout(60),
        stdio_client(params) as streams,
        ClientSession(*streams) as client,
    ):
        await client.initialize()
        await check_tools(client)
        await check_errors(client)
        await check_resources(client)


def test_stdio():
    asyncio.run(exercise_stdio())


if __name__ == "__main__":
    assert Path(server.__file__).resolve() == ROOT / "src" / "polymermcp" / "server.py"
    assert server.schemas() and "polymermcp.service" not in sys.modules
    sys.modules["polymermcp.service"] = sys.modules[__name__]
    server.serve(PROJECT)
