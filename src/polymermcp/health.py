"""Candidate health check using an isolated project and the actual stdio protocol."""

import asyncio
import sys
import tempfile
from pathlib import Path

from .domain import Problem
from .store import Project


async def _probe(root: Path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    Project(root, create=True)
    server = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-B", "-m", "polymermcp", "serve", "--project", str(root)],
        cwd=root,
    )
    async with (
        asyncio.timeout(45),
        stdio_client(server) as (rd, wr),
        ClientSession(rd, wr) as client,
    ):
        await client.initialize()
        names = {t.name for t in (await client.list_tools()).tools}
        if not {"poly_fit", "poly_stage", "poly_result", "poly_replay"} <= names:
            raise ValueError("Core analysis tools are missing")
        response = await client.call_tool("poly_instant", {"r1": 2, "r2": 0.5, "f1": 0.4})
        if (
            response.isError
            or not response.structuredContent
            or not abs(response.structuredContent["result"]["F1"] - 4 / 7) < 1e-10
        ):
            raise ValueError("Incorrect reference composition")


def check_stdio() -> None:
    try:
        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(_probe(Path(folder)))
    except Exception as exc:
        raise Problem("mcp_failed", "Could not verify the installed stdio server") from exc
