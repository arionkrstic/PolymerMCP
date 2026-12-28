"""Only the installed client and stdio server participate in this flow."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl

from polymermcp.inference import fit
from polymermcp.ingestion import parse_csv
from polymermcp.kinetics import instant


def test_stdio(tmp_path):
    project = tmp_path / "MCP project é"
    exe = Path(sys.executable).parent / ("polymermcp.exe" if os.name == "nt" else "polymermcp")

    def cli(*args):
        return json.loads(
            subprocess.check_output(
                [str(exe), *args, "--project", str(project), "--json"], cwd=tmp_path, timeout=90
            )
        )

    cli("init")
    csv = Path("examples/synthetic.csv").read_text(encoding="utf8")
    expected = fit(
        parse_csv(csv.encode(), "iupac_v1", standard=True)["rows"], "inverse_variance", 3, 1
    )

    async def run():
        params = StdioServerParameters(
            command=str(exe), args=["serve", "--project", str(project)], cwd=tmp_path
        )
        async with (
            asyncio.timeout(60),
            stdio_client(params) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            tools = {t.name for t in (await client.list_tools()).tools}
            assert "poly_update" not in tools

            async def call(op, **args):
                r = await client.call_tool("poly_" + op, args)
                assert not r.isError, r.content
                assert json.loads(r.content[0].text) == r.structuredContent
                return r.structuredContent["result"]

            value = (await call("instant", f1=0.4, r1=2, r2=0.5))["F1"]
            assert value == instant(0.4, 2, 0.5) == pytest.approx(4 / 7)
            assert (
                cli("instant", "--f1", "0.4", "--r1", "2", "--r2", "0.5")["result"]["F1"] == value
            )
            check = await call("balance", f0=0.52, X=0.5, f1=0.3, F=0.7, tolerance=0.005)
            assert not check["compatible"] and check["minimum_gap"] == pytest.approx(0.008)
            target = await call("target", target=0.4, X=0.6, r1=1, r2=1)
            assert target["f0"] == pytest.approx(0.4)
            seq = await call("sequences", f1=0.5, r1=0, r2=0)
            assert seq["triads"]["121"] == pytest.approx(0.5)
            moments = await call("moments", molar_mass=[100, 200], mass=[1, 1])
            assert moments["Mw"] == pytest.approx(150)
            time = await call("timecourse", minutes=[1, 3], conversion=[0.1, 0.3], target=0.2)
            assert time["minutes"] == pytest.approx(2)
            raw = await call(
                "stage", request_id="stage", csv=csv, evidence="synthetic", standard=True
            )
            table = await call("ingest", request_id="table", format="iupac_v1", **raw)
            info = await call("describe", table_id=table["table_id"])
            assert info == cli("describe", table["table_id"])["result"]
            assert info["rows"] == 15 and info["standard"] is True
            params_fit = {
                "request_id": "fit",
                "table_id": table["table_id"],
                "pair": {"m1_id": "A", "m2_id": "B"},
                "weighting": "inverse_variance",
                "bootstrap": 3,
                "seed": 1,
            }
            job = (await call("fit", **params_fit))["job_id"]
            assert job == (await call("fit", **params_fit))["job_id"]
            for _ in range(200):
                state = await call("job", job_id=job)
                if state["state"] not in ("queued", "running"):
                    break
                await asyncio.sleep(0.2)
            assert state["state"] == "succeeded", state
            history = await call("history", limit=1)
            assert history["items"][0]["job_id"] == job
            result = await call("result", job_id=job)
            assert result == cli("result", job)["result"]
            for key in ("r1", "r2", "diagnostics", "points"):
                assert result[key] == expected[key]
            assert (
                await call("information", job_id=job, grid=[{"f0": 0.2, "X": 0.2, "dF": 0.01}])
            )["review_required"]
            assert (await call("predict", job_id=job, f0=0.2, X=0.2))[
                "F1_cumulative"
            ] == pytest.approx(0.313708499)
            assert not (await call("lookup", evidence="measured", limit=10))["records"]
            report = await call("export", request_id="report", job_id=job)
            aid = report["artifacts"]["manifest.json"]
            output = await client.read_resource(AnyUrl("polymer://artifacts/" + aid))
            manifest = json.loads(output.contents[0].text)
            assert manifest["data"]["fit"] == expected
            assert (await call("replay", job_id=job))["matched"]

    asyncio.run(run())
