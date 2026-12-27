"""Offline installed-package check: python benchmarks/acceptance.py --python VENV_PYTHON."""

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path

SCRIPT = Path(__file__).resolve()
EXAMPLES = SCRIPT.parents[1] / "examples"
CSV = EXAMPLES / "synthetic.csv"
OPTIONS = {"weighting": "inverse_variance", "bootstrap": 3, "seed": 1}


def compare(surface, actual, expected):
    for name, value in expected.items():
        observed = actual.get(name)
        if type(observed) not in (int, float) or not math.isclose(
            observed, value, rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(f"{surface} {name}: expected {value}, got {observed}")


def check_replay(replay, original):
    if replay.get("matched") is not True:
        raise ValueError("replay did not match the recorded fit")
    compare("replay", replay, {k: original[k] for k in ("r1", "r2")})


def measurements(surface, instant, fit, point):
    if fit["status"] != "ok":
        raise ValueError(f"{surface} fit: {fit['status']}")
    return {
        "instant": instant,
        "r1": fit["r1"],
        "r2": fit["r2"],
        **{k: point[k] for k in ("X", "f1", "F1", "F1_cumulative")},
    }


def reference(held_out):
    from polymermcp.inference import fit
    from polymermcp.ingestion import parse_csv
    from polymermcp.kinetics import drift, instant

    rows = parse_csv(CSV.read_bytes(), "iupac_v1", standard=True)["rows"]
    if len(rows) != 15 or any(row["f0"] == held_out["f0"] for row in rows):
        raise ValueError("Expected 15 synthetic observations and a held-out feed")
    fitted = fit(rows, **OPTIONS)
    point = drift(held_out["f0"], fitted["r1"], fitted["r2"], [held_out["X"]])[0]
    values = measurements("Python", instant(0.4, 2, 0.5), fitted, point)
    # Independent solution from examples/generate.py at f0 = X = 0.2.
    residual = 3 - 2 * math.sqrt(2)
    compare(
        "Python",
        values,
        {
            "instant": 4 / 7,
            "r1": 2,
            "r2": 0.5,
            "X": 0.2,
            "f1": residual,
            "F1": 1 - 1 / math.sqrt(2),
            "F1_cumulative": 1 - 4 * residual,
        },
    )
    return values


# All application processes use the selected interpreter, never a PATH entry point.
APP = [sys.executable, "-I", "-B", "-m", "polymermcp"]


def cli(*args):
    command = [*APP, *args, "--project", "project", "--json"]
    return json.loads(subprocess.check_output(command, timeout=60))


@asynccontextmanager
async def session():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=APP[0],
        args=[*APP[1:], "serve", "--project", "project"],
        cwd=Path.cwd(),
        env=dict(os.environ),
    )
    async with (
        asyncio.timeout(90),
        stdio_client(server) as (reader, writer),
        ClientSession(reader, writer) as client,
    ):
        await client.initialize()
        yield client


async def call(client, name, **args):
    response = await client.call_tool("poly_" + name, args)
    if response.isError or not response.structuredContent:
        raise ValueError(f"MCP {name} failed: {response.content}")
    if json.loads(response.content[0].text) != response.structuredContent:
        raise ValueError(f"MCP {name} text and structured results differ")
    return response.structuredContent["result"]


async def exercise(table, held_out, expected):
    from pydantic import AnyUrl

    async with session() as client:
        instant = await call(client, "instant", f1=0.4, r1=2, r2=0.5)
        state = await call(
            client,
            "fit",
            request_id="acceptance",
            table_id=table,
            pair={"m1_id": "A", "m2_id": "B"},
            **OPTIONS,
        )
        job = state["job_id"]
        while state["state"] in ("queued", "running"):
            await asyncio.sleep(0.2)
            state = await call(client, "job", job_id=job)
        if state["state"] != "succeeded":
            raise ValueError(f"MCP fit failed: {state}")
        result = await call(client, "result", job_id=job)
        if result["inputs"]["table_id"] != table or result["inputs"]["evidence"] != "synthetic":
            raise ValueError("MCP fit did not use the CLI's synthetic table")
        point = await call(client, "predict", job_id=job, **held_out)
        compare("MCP", measurements("MCP", instant["F1"], result, point), expected)
        report = await call(client, "export", request_id="report", job_id=job)

    # Fresh CLI processes must see the same analysis and content-addressed artifacts.
    if cli("result", job)["result"] != result:
        raise ValueError("CLI result differs from the original MCP job")
    check_replay(cli("replay", job)["result"], result)
    artifacts = report["artifacts"]
    if set(artifacts) != {"manifest.json", "points.csv", "report.html"}:
        raise ValueError("Incomplete MCP report")

    # Read the original IDs before a second export could recreate missing artifacts.
    saved = {}
    async with session() as client:
        check_replay(await call(client, "replay", job_id=job), result)
        if await call(client, "result", job_id=job) != result:
            raise ValueError("MCP result changed after restart and replay")
        for name, artifact in artifacts.items():
            resource = await client.read_resource(AnyUrl("polymer://artifacts/" + artifact))
            saved[name] = resource.contents[0].text.encode("utf8")

    data = json.loads(saved["manifest.json"])["data"]
    if data["job_id"] != job or {**data["fit"], "inputs": data["inputs"]} != result:
        raise ValueError("Report manifest does not describe the original MCP job")
    out = Path("report")
    if cli("export", job, "--out", out)["result"]["artifacts"] != artifacts:
        raise ValueError("CLI and MCP report artifact IDs differ")
    for name, content in saved.items():
        if content != (out / name).read_bytes():
            raise ValueError(f"CLI and MCP artifact bytes differ: {name}")
    return artifacts


def run():
    spec = find_spec("polymermcp")
    libraries = [Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")]
    if (
        not spec
        or not spec.origin
        or not any(Path(spec.origin).resolve().is_relative_to(lib) for lib in libraries)
    ):
        raise SystemExit("Target needs a non-editable installation of polymermcp")
    if Path.cwd().resolve().is_relative_to(SCRIPT.parents[1]):
        raise SystemExit("Choose a temporary directory outside the checkout")

    sample = json.loads((EXAMPLES / "grid.json").read_bytes())[0]
    held_out = {k: sample[k] for k in ("f0", "X")}
    expected = reference(held_out)
    cli("init")
    instant = cli("instant", "--f1", "0.4", "--r1", "2", "--r2", "0.5")["result"]
    table = cli("ingest", CSV, "--standard", "--evidence", "synthetic")["result"]["table_id"]
    flags = [arg for k, v in OPTIONS.items() for arg in ("--" + k, str(v))]
    fitted = cli("fit", table, *flags)["result"]
    point = cli("predict", fitted["job_id"], "--f0", str(sample["f0"]), "--X", str(sample["X"]))
    compare("CLI", measurements("CLI", instant["F1"], fitted, point["result"]), expected)
    artifacts = asyncio.run(exercise(table, held_out, expected))
    summary = {"synthetic": True, "parity": expected, "replayed": True, "artifacts": artifacts}
    print(json.dumps(summary, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    # Resolving symlinks would bypass a POSIX virtual environment.
    python = parser.parse_args().python.absolute()
    with tempfile.TemporaryDirectory(prefix="polymer-acceptance-") as work:
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "COMSPEC") if k in os.environ}
        local = ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA")
        env.update(dict.fromkeys(local, work))
        env.update(
            PATH=str(python.parent),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            BLIS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        )
        return subprocess.run(
            [python, "-I", "-B", SCRIPT, "--installed"], cwd=work, env=env, timeout=300, check=False
        ).returncode


if __name__ == "__main__":
    if sys.argv[1:] == ["--installed"]:
        run()
    else:
        raise SystemExit(main())
