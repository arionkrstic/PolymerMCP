"""Operator CLI. No implicit package changes, network lookups or instrument commands."""

import argparse
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from itertools import takewhile
from pathlib import Path
from uuid import uuid4

from . import __version__
from .domain import Problem, capabilities
from .ingestion import COLUMNS, MAX_BYTES, parse_csv
from .store import Project, restore


class _JsonParser(argparse.ArgumentParser):
    def error(self, message):
        raise Problem("invalid_input", message)


def parser(parser_class=argparse.ArgumentParser):
    p = parser_class(
        prog="polymermcp",
        description="Analyze a closed binary batch locally. Add --project DIR and --json to any command.",
        allow_abbrev=False,
    )
    p.add_argument("--version", action="version", version="PolymerMCP " + __version__)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, help):
        return sub.add_parser(name, help=help, allow_abbrev=False)

    c = command("template", "Start a CSV from a synthetic example")
    c.add_argument("profile", help="iupac_v1, sec_v1, dsc_v1 or campaign_v1")
    c.add_argument("--out", type=Path, help="Write a new CSV file instead of printing it")
    command("audit", "Check project records and files without changing them")
    c = command("screen", "Screen glass transition temperatures from local JSON data")
    c.add_argument("training", type=Path)
    c.add_argument("queries", type=Path)
    c.add_argument("--seed", type=int, default=1)
    command("doctor", "Check dependencies and a known composition").add_argument(
        "--mcp", action="store_true", help="Test an isolated stdio server with the official client"
    )
    command("init", "Create a project without replacing existing data")
    command("demo", "Run the synthetic workflow in a new project").add_argument(
        "--offline", action="store_true", required=True
    )
    command("register", "Register a JSON material description").add_argument("file", type=Path)
    for name in ("stage", "ingest"):
        c = command(
            name, "Stage CSV bytes" if name == "stage" else "Validate and import CSV observations"
        )
        c.add_argument("file", type=Path)
        c.add_argument("--evidence", choices=["measured", "synthetic", "simulated"])
        c.add_argument("--standard", action="store_true", help="dF is a standard uncertainty")
        if name == "ingest":
            c.add_argument("--format", choices=list(COLUMNS), default="iupac_v1")
            c.add_argument("--dry-run", action="store_true")
            c.add_argument("--previous", help="Table ID before appending observations")
    for name in ("instant", "drift"):
        c = command(
            name,
            "Compute instantaneous composition"
            if name == "instant"
            else "Predict residual feed and both compositions",
        )
        for param in ("r1", "r2", "f1" if name == "instant" else "f0"):
            c.add_argument("--" + param, type=float, required=True)
        if name == "drift":
            c.add_argument("--X", type=float, nargs="+", required=True)
            c.add_argument("--pair", nargs=2, default=["M1", "M2"])
    c = command("fit", "Fit reactivity ratios from cumulative composition")
    c.add_argument("table_id")
    c.add_argument("--weighting", choices=["uniform", "inverse_variance"], default="uniform")
    c.add_argument("--bootstrap", type=int, default=20)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--background", action="store_true")
    for name, help in {
        "job": "Check job progress",
        "cancel": "Request job cancellation",
        "result": "Read fit and diagnostics",
        "predict": "Predict a new run",
        "suggest": "Rank an approved JSON grid",
        "export": "Write a report to a new directory",
        "replay": "Recompute a recorded fit",
    }.items():
        c = command(name, help)
        c.add_argument("job_id")
        if name == "predict":
            c.add_argument("--f0", type=float, required=True)
            c.add_argument("--X", type=float, required=True)
        if name == "suggest":
            c.add_argument("--grid", type=Path, required=True)
        if name == "export":
            c.add_argument("--out", type=Path, required=True)
    c = command("lookup", "Find table IDs by evidence")
    c.add_argument("--evidence", required=True, choices=["synthetic", "measured", "simulated"])
    for flag in ("conditions", "endpoint", "material_id"):
        c.add_argument("--" + flag.replace("_", "-"))
    c.add_argument("--offset", type=int, default=0)
    command("provenance", "Show the recorded manifest").add_argument("run_id")
    command("backup", "Snapshot the project to a new directory").add_argument(
        "destination", type=Path
    )
    command("restore", "Restore to a new project").add_argument("source", type=Path)
    command("serve", "Serve this project over standard input and output")
    command("worker", "Resume pending jobs")
    c = command("update", "Check or apply a verified managed release")
    g = c.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    c.add_argument("--version")
    c.add_argument("--channel", choices=["stable", "prerelease"], default="stable")
    c.add_argument("--offline", action="store_true")
    command("rollback", "Return to the previous managed environment")
    return p


def load(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise Problem("too_large", "Supply a file up to 4 MiB")
    return data


def _load_json(path: Path):
    try:
        return json.loads(load(path))
    except RecursionError as exc:
        raise Problem("invalid_input", "JSON nesting is too deep") from exc


def _reserve_output(out: Path, cleanup: ExitStack) -> None:
    # Reserve before the service records a report. Only undo directories we created.
    missing = [out]
    try:
        for parent in out.parents:
            if parent.exists():
                break
            missing.append(parent)
        for path in reversed(missing):
            path.mkdir()
            cleanup.callback(path.rmdir)
    except OSError as exc:
        raise Problem("invalid_input", f"Choose a new directory for --out: {exc}") from exc


def dispatch(project: Path | None, op: str, a: dict):
    from .service import call, work

    root = project or Path.cwd()
    if op == "template":
        from .templates import template

        csv = template(a["profile"])
        if a.get("out") is None:
            return {"csv": csv, "evidence": "synthetic"}
        with a["out"].open("xb") as destination:
            destination.write(csv.encode("utf-8"))
        return {"file": str(a["out"]), "evidence": "synthetic"}
    if op == "audit":
        from .audit import audit_project

        return audit_project(root)
    if op == "screen":
        from .screening import screen_local

        return screen_local(load(a["training"]), load(a["queries"]), seed=a["seed"])
    if op == "doctor":
        from .kinetics import instant
        from .server import schemas

        if a.get("mcp"):
            from .health import check_stdio

            check_stdio()
        packages = capabilities()
        ok = abs(instant(0.4, 2, 0.5) - 4 / 7) < 1e-10 and all(
            packages[k]["available"] for k in ("numpy", "scipy", "rdkit", "mcp")
        )
        if not ok:
            raise Problem("environment", "Check the installation and locked dependencies")
        return {
            "ok": True,
            "version": __version__,
            "python": sys.version.split()[0],
            "packages": packages,
            "mcp_initialized": bool(a.get("mcp")),
            "tools": [s["name"] for s in schemas()],
        }
    if op == "demo":
        from .demo import demo

        if project:
            return demo(root)
        with tempfile.TemporaryDirectory() as tmp:
            return {**demo(Path(tmp)), "temporary": True}
    if op == "update" or op == "rollback":
        from . import updater

        if a.get("channel") == "prerelease":
            a["channel"] = "preview"
        return updater.update(**a) if op == "update" else updater.rollback()
    if op == "init":
        Project(root, create=True)
        return {"ok": True, "project": str(root.resolve())}
    if op == "restore":
        restore(a["source"], root)
        return {"ok": True}
    if op == "backup":
        Project(root).backup(a["destination"])
        return {"ok": True}
    if op == "serve":
        # Load native libraries before the Windows stdio reader blocks on input.
        from . import identity, inference  # noqa: F401
        from .server import serve

        serve(Project(root).root)
        return None
    if op == "worker":
        return {"attempts": work(root)}
    if op == "provenance":
        return Project(root).get(a["run_id"])
    if op == "drift":
        pair = a.pop("pair")
        a.update(pair={"m1_id": pair[0], "m2_id": pair[1]}, f10=a.pop("f0"))
    if op == "register":
        a = _load_json(a["file"])
        if not isinstance(a, dict) or a.keys() != {"architecture", "units", "stereo"}:
            raise Problem(
                "invalid_input", "Supply a JSON object with only architecture, units and stereo"
            )
    if op in ("ingest", "stage"):
        raw = load(a["file"])
        if op == "ingest":
            table = parse_csv(raw, a["format"], standard=a["standard"])
            if a["dry_run"]:
                return {"accepted": len(table["rows"]), "preview": table["rows"][:3]}
        if not a["evidence"]:
            raise Problem("evidence", "Choose --evidence measured, simulated or synthetic")
        source = call(
            root,
            "stage",
            {
                "csv": raw.decode("utf8"),
                "evidence": a["evidence"],
                "standard": a["standard"],
                "request_id": uuid4().hex,
            },
        )
        if op == "stage":
            return source
        a = {**source["result"], "format": a["format"], "previous": a["previous"]}
    if op in ("register", "fit", "ingest", "cancel", "export"):
        a["request_id"] = uuid4().hex
    if op == "fit":
        a["pair"] = Project(root).get(a["table_id"])["data"].get("pair")
    if op == "suggest":
        a["grid"] = _load_json(a["grid"])
        op = "information"
    if op == "export":
        p = Project(root)
        out = a.pop("out")
        with ExitStack() as cleanup:
            _reserve_output(out, cleanup)
            data = call(root, op, a, background=False)
            for name, art in data["result"]["artifacts"].items():
                path = out / name
                with path.open("xb") as stream:
                    cleanup.callback(path.unlink)
                    stream.write(p.read(art))
            cleanup.pop_all()
            return data
    bg = a.pop("background", False)
    data = call(root, op, a, background=bg)
    if op == "fit" and not bg:
        job_id = data["result"]["job_id"]
        try:
            fit = call(root, "result", {"job_id": job_id})
        except Problem as exc:
            # A submitted fit still has an inspectable ID if the worker slot was busy.
            reason = "No fit is available." if exc.detail["code"] == "cancelled" else str(exc)
            message = f"Job {job_id} ({data['result']['state']}): {reason}"
            raise Problem(**{**exc.detail, "message": message}) from exc
        data["result"].update(
            {k: fit["result"][k] for k in ("r1", "r2", "status", "joint_uncertainty")}
        )
        data["warnings"] = fit["warnings"]
    return data


def main() -> int:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    # Even the common parser can fail before returning its --json flag.
    json_mode = "--json" in takewhile(lambda arg: arg != "--", sys.argv[1:])
    parser_class = _JsonParser if json_mode else argparse.ArgumentParser
    common = parser_class(add_help=False, allow_abbrev=False)
    common.add_argument("--project", type=Path)
    common.add_argument("--json", action="store_true")
    job_id = None
    try:
        options, rest = common.parse_known_args()
        args = vars(parser(parser_class).parse_args(rest))
        name = args.pop("command")
        job_id = args.get("job_id")
        data = dispatch(options.project, name, args)
        if data is None:
            return 0
        if not options.json and name == "demo":
            print(
                f"Synthetic example: r1 = {data['r1']:.6g}, r2 = {data['r2']:.6g}. Replay matched."
            )
            if options.project:
                print(
                    "Export the refit with:",
                    f'polymermcp export {data["refit_job"]} --project "{options.project}" --out report',
                )
            else:
                print("To keep the results, run polymermcp demo --offline --project example")
        elif not options.json and name == "template" and "csv" in data:
            print(data["csv"], end="")
        elif not options.json and name == "doctor":
            print(f"PolymerMCP {__version__} is ready. Try polymermcp demo --offline")
        else:
            print(json.dumps(data, indent=None if options.json else 2, allow_nan=False))
        return 1 if name == "replay" and not data["result"]["matched"] else 0
    except (ValueError, KeyError, OSError, TypeError, ImportError, OverflowError) as exc:
        if isinstance(exc, Problem):
            problem = exc
            if job_id and exc.detail["code"] == "cancelled":
                message = f"Job {job_id} was cancelled. No fit is available."
                problem = Problem(**{**exc.detail, "message": message})
        elif isinstance(exc, FileNotFoundError) and exc.args and isinstance(exc.args[0], Path):
            # Project raises FileNotFoundError(catalog_path), without an OS diagnostic.
            problem = Problem(
                "invalid_input",
                f"Project not found: {exc}. Check --project or run polymermcp init --project DIR.",
            )
        else:
            problem = Problem(
                "invalid_input", str(exc) or "Check project, file, dependencies and inputs"
            )
        print(
            json.dumps(problem.detail)
            if json_mode
            else str(problem) + "\n" + "\n".join(problem.detail["fields"]),
            file=sys.stderr,
        )
        return 2
