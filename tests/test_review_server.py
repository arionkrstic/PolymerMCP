"""Exercise the source checkout's CLI and service with the official stdio client."""

import asyncio
import json
import sqlite3
import sys
from contextlib import asynccontextmanager, closing
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl

from polymermcp.ingestion import MAX_BYTES
from polymermcp.jobs import Queue
from polymermcp.store import Project

ROOT = Path(__file__).resolve().parents[1]
PAGE = {"evidence": "synthetic", "limit": 1}


@asynccontextmanager
async def connected(root):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "polymermcp", "serve", "--project", str(root)],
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
        yield client


def error(reply):
    assert reply.isError and reply.structuredContent is None
    (block,) = reply.content
    assert isinstance(block, types.TextContent)
    detail = json.loads(block.text)["error"]
    assert detail.keys() == {"code", "fields", "message", "retryable"}
    return detail["code"]


def result(reply):
    assert not reply.isError, reply.content
    (block,) = reply.content
    assert json.loads(block.text) == reply.structuredContent
    return reply.structuredContent["result"]


def test_argument_validation_before_dispatch(tmp_path):
    project = Project(tmp_path, create=True)
    stage = {"request_id": "r\n", "csv": "x\n", "evidence": "synthetic", "standard": False}
    drift = {"f10": 0.5, "r1": 1, "r2": 1, "X": [0.1]}

    async def run():
        async with connected(tmp_path) as client:
            assert error(await client.call_tool("poly_stage", stage)) == "validation"
            assert project.is_empty()
            for second in ("B\n", "A"):
                pair = {"m1_id": "A", "m2_id": second}
                reply = await client.call_tool("poly_drift", {**drift, "pair": pair})
                assert error(reply) == "validation"
            # Integer-valued JSON numbers pass the advertised integer schema.
            args = {**PAGE, "limit": 1.0, "offset": 0.0}
            assert result(await client.call_tool("poly_lookup", args)) == {
                "records": [],
                "next_offset": None,
            }
            args["limit"] = 1.5
            assert error(await client.call_tool("poly_lookup", args)) == "validation"

    asyncio.run(run())


def test_job_and_artifact_limits(tmp_path):
    project = Project(tmp_path, create=True)
    queue = Queue(tmp_path)
    table = project.put("table", {}, evidence="synthetic")

    def enqueue(seed):
        payload = {"table_id": table, "seed": seed}
        request = project.put("fit_request", payload, parents=[table], evidence="synthetic")
        return queue.submit("fit", dict(payload, request=request), request)

    job = enqueue(1)
    point = {"run_id": "sample", "predicted": 0.25, "residual": 0.0}
    fit = {
        "warnings": [],
        "draws": [],
        "diagnostics": {"bootstrap_requested": 0},
        "joint_uncertainty": {"percentiles_95": None},
    }
    assert queue.run_one(lambda *_: dict(fit, points=[point] * 90_000))
    small = enqueue(2)
    assert queue.run_one(lambda *_: dict(fit, points=[point]))
    queued = enqueue(3)
    exact = "é" * (MAX_BYTES // 2)
    artifact = project.stage(exact.encode())
    oversized = project.stage(exact.encode() + b"x")

    async def run():
        async with connected(tmp_path) as client:
            cancel = await client.call_tool("poly_cancel", {"job_id": queued, "request_id": "stop"})
            assert result(cancel)["state"] == "cancelled"
            assert error(await client.call_tool("poly_result", {"job_id": queued})) == "cancelled"
            uri = "polymer://artifacts/"
            with pytest.raises(McpError) as caught:
                await client.read_resource(AnyUrl(uri + oversized))
            assert caught.value.error.data["code"] == "too_large"
            resource = await client.read_resource(AnyUrl(uri + artifact))
            assert resource.contents[0].text == exact
            # The same bytes plus JSON framing exceed the tool envelope budget.
            reply = await client.call_tool("poly_artifact", {"artifact_id": artifact})
            assert error(reply) == "too_large"
            reply = await client.call_tool("poly_result", {"job_id": job})
            assert error(reply) == "too_large"
            assert queue.get(job)["state"] == "succeeded"
            reply = await client.call_tool("poly_result", {"job_id": small})
            assert result(reply)["points"] == [point]

    asyncio.run(run())


@pytest.mark.parametrize("resource", [False, True])
def test_request_cancellation_keeps_session_alive(tmp_path, resource):
    Project(tmp_path, create=True)

    async def run():
        async with connected(tmp_path) as client:
            # Hold the catalog writer lock until the server acknowledges cancellation.
            with closing(sqlite3.connect(tmp_path / "catalog.sqlite3")) as db:
                db.execute("BEGIN IMMEDIATE")
                request_id = client._request_id
                # Exercise both a late service error and a late success.
                request = (
                    client.read_resource(AnyUrl("polymer://artifacts/missing"))
                    if resource
                    else client.call_tool("poly_lookup", PAGE)
                )
                pending = asyncio.create_task(request)
                await asyncio.sleep(0)
                await client.send_ping()
                await client.send_notification(
                    types.ClientNotification(
                        types.CancelledNotification(
                            params=types.CancelledNotificationParams(requestId=request_id)
                        )
                    )
                )
                with pytest.raises(McpError, match="cancelled"):
                    await pending
            # Let the synchronous operation return after the lock is released.
            await asyncio.sleep(0.2)
            assert result(await client.call_tool("poly_lookup", PAGE))["records"] == []

    asyncio.run(run())
