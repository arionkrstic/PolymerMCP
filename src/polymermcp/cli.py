"""Operator CLI. No implicit package changes, network lookups or instrument commands."""

import argparse
import io
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from itertools import takewhile
from math import isfinite
from pathlib import Path
from typing import TypeGuard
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
        description="Analyze a closed binary batch locally. Select a project with --project DIR. "
        "Use --json for scripts or --human for summaries.",
        epilog="Try polymermcp demo --offline --project example --out report",
        allow_abbrev=False,
    )
    p.add_argument("--version", action="version", version="PolymerMCP " + __version__)
    sub = p.add_subparsers(dest="command", required=True, title="Commands", metavar="COMMAND")

    def command(name, help):
        return sub.add_parser(
            name,
            help=help,
            description=help,
            allow_abbrev=False,
            epilog="Use --project DIR for a saved project. Choose --human or --json for output.",
        )

    c = command("template", "Start a CSV from a synthetic example")
    c.add_argument("profile", help="iupac_v1, sec_v1, dsc_v1 or campaign_v1")
    c.add_argument("--out", type=Path, help="Write a new CSV file instead of printing it")

    def fit_options(c):
        c.add_argument("table_id")
        c.add_argument("--weighting", choices=["uniform", "inverse_variance"], default="uniform")
        c.add_argument("--bootstrap", type=int, default=20)
        c.add_argument("--seed", type=int, default=1)

    c = command("history", "Find saved tables and fit jobs, newest first")
    c.add_argument("--limit", type=int, default=20, help="Number of entries to show")
    c.add_argument("--offset", type=int, default=0, help="Number of entries to skip")
    c = command("compare", "Compare two related fits in order, before and after")
    c.add_argument("first", help="Original job ID")
    c.add_argument("second", help="Job ID after refitting")
    c = command("describe", "Check a table's coverage and uncertainty before fitting")
    c.add_argument("table_id")
    c = command("crosscheck", "Test cumulative composition predictions at every held-out feed")
    fit_options(c)
    c.add_argument(
        "--measurement-error",
        choices=["independent_normal"],
        help="Estimate prediction coverage only for independent normal errors with known standard dF. Requires at least 100 usable draws per fold.",
    )
    c = command("holdout", "Score predictions on whole groups excluded from fitting")
    fit_options(c)
    c.add_argument(
        "--group",
        dest="groups",
        action="append",
        required=True,
        help="Test group ID. Repeat to exclude multiple groups and their feeds.",
    )
    command("audit", "Check project records and files without changing them")
    c = command("screen", "Screen glass transition temperatures from local JSON data")
    c.add_argument("training", type=Path)
    c.add_argument("queries", type=Path)
    c.add_argument("--seed", type=int, default=1)
    command("doctor", "Check dependencies and a known composition").add_argument(
        "--mcp", action="store_true", help="Test an isolated stdio server with the official client"
    )
    c = command("engines", "Check dependencies and run examples or JSON inputs")
    c.epilog = "Use --human for a short list or --json for scripts. No project is needed."
    c.add_argument(
        "engine",
        nargs="?",
        help="Engine name: polykin, baybe, radonpy, iupac, smipoly, polyomics or consensus",
    )
    action = c.add_mutually_exclusive_group()
    action.add_argument("--example", action="store_true", help="Print a raw JSON input example")
    action.add_argument("--demo", action="store_true", help="Run the synthetic example")
    action.add_argument("--input", dest="input_file", type=Path, help="Run a UTF-8 JSON input file")
    command("init", "Create a project without replacing existing data")
    c = command("demo", "Run the synthetic workflow in a new project")
    c.add_argument("--offline", action="store_true", required=True)
    c.add_argument("--out", type=Path, help="Save the report in a new folder alongside --project")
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
    c = command("balance", "Check a closed batch for inconsistent mole fractions")
    c.add_argument("--f0", required=True, type=float, help="Initial M1 feed fraction")
    c.add_argument("--X", required=True, type=float, help="Total molar conversion")
    c.add_argument("--f1", required=True, type=float, help="Remaining M1 feed fraction")
    c.add_argument("--F", required=True, type=float, help="Cumulative M1 fraction in polymer")
    c.add_argument("--tolerance", required=True, type=float, help="Absolute half-width per input")
    c = command("target", "Find the initial feed for a cumulative M1 mole fraction")
    c.add_argument("--target", required=True, type=float, help="Desired cumulative M1 fraction")
    c.add_argument("--X", required=True, type=float, help="Total molar conversion between 0 and 1")
    c.add_argument("--r1", required=True, type=float, help="Positive M1 reactivity ratio")
    c.add_argument("--r2", required=True, type=float, help="Positive M2 reactivity ratio")
    c = command("sequences", "Estimate dyads, triads and run lengths at a fixed feed")
    c.add_argument("--f1", required=True, type=float, help="Current M1 feed mole fraction")
    c.add_argument("--r1", required=True, type=float)
    c.add_argument("--r2", required=True, type=float)
    c = command("moments", "Calculate molar mass averages from integrated mass bins")
    c.add_argument("--molar-mass", nargs="+", required=True, type=float, help="Bin masses in g/mol")
    c.add_argument("--mass", nargs="+", required=True, type=float, help="Relative mass per bin")
    c = command("timecourse", "Interpolate a time from increasing conversion measurements")
    c.add_argument("--minutes", nargs="+", required=True, type=float)
    c.add_argument("--conversion", nargs="+", required=True, type=float, help="Measured fractions")
    c.add_argument(
        "--target", required=True, type=float, help="Conversion within the measured range"
    )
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
    fit_options(c)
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


def _save_report(p: Project, report: dict, out: Path, cleanup: ExitStack) -> None:
    for name in ("report.html", "manifest.json", "points.csv"):
        path = out / name
        with path.open("xb") as stream:
            cleanup.callback(path.unlink)
            stream.write(p.read(report["artifacts"][name]))
    cleanup.pop_all()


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
    if op == "history":
        from .history import recent

        return recent(root, **a)
    if op == "compare":
        from .comparison import compare

        return compare(root, **a)
    if op == "crosscheck":
        from .service import crosscheck

        return crosscheck(root, **a)
    if op == "holdout":
        from .service import holdout

        return holdout(root, **a)
    if op == "audit":
        from .audit import audit_project

        return audit_project(root)
    if op == "screen":
        from .screening import screen_local

        return screen_local(load(a["training"]), load(a["queries"]), seed=a["seed"])
    if op == "engines":
        from . import engines

        engine = a["engine"]
        if engine is None:
            if a["example"] or a["demo"] or a["input_file"] is not None:
                raise Problem(
                    "invalid_input",
                    "Name an engine before using --example, --demo or --input.",
                    ["engine"],
                )
            return engines.catalog()
        actions = int(a["example"]) + int(a["demo"]) + int(a["input_file"] is not None)
        if actions != 1:
            raise Problem(
                "invalid_input",
                "Choose one action: --example, --demo or --input FILE.",
                ["engine"],
            )
        if a["example"]:
            return engines.example(engine)
        spec = engines._spec(engine)
        if a["demo"]:
            engines._require_dependency(spec)
            payload = engines.example(engine)
            return {
                "engine": engine,
                "mode": "demo",
                "evidence": "synthetic",
                "synthetic": True,
                "input": payload,
                "result": engines.run(engine, payload),
            }
        payload = engines._load_input(a["input_file"])
        return {
            "engine": engine,
            "mode": "input",
            "result": engines.run(engine, payload),
        }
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

        if out := a.get("out"):
            if (
                not project
                or out.resolve().is_relative_to(root.resolve())
                or root.resolve().is_relative_to(out.resolve())
            ):
                raise Problem("invalid_input", "Choose --project and a separate --out folder")
            with ExitStack() as cleanup:
                _reserve_output(out, cleanup)
                data = demo(root)
                _save_report(Project(root), data["report"], out, cleanup)
                return {**data, "report_path": str(out / "report.html")}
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
            _save_report(p, data["result"], out, cleanup)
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


def _format_engines_catalog(data: dict) -> str:
    lines: list[str] = []
    for entry in data["engines"].values():
        status = entry["status"]
        req = entry["requirement"]
        installed = entry["installed_version"]
        if status == "ready":
            dep = (
                "built-in (unverified)"
                if entry["builtin"]
                else f"version matches {req} (metadata unverified)"
            )
        elif status == "adapter_missing":
            dep = (
                "adapter missing (built-in)"
                if entry["builtin"]
                else f"adapter missing ({req}, metadata unverified)"
            )
        elif status == "metadata_error":
            problems = entry.get("metadata_errors") or [entry["distribution"]]
            dep = f"metadata problem for {', '.join(problems)} (need {req})"
        elif status == "missing":
            dep = f"missing (need {req})"
        elif status == "wrong_version":
            dep = f"wrong version (found {entry['distribution']}=={installed}, need {req})"
        elif status == "conflict":
            found = ", ".join(
                f"{item['distribution']}=={item['version']}" for item in entry["conflicts"]
            )
            if installed is not None:
                dep = (
                    f"conflict (found {entry['distribution']}=={installed} and "
                    f"conflicting {found}, need {req})"
                )
            else:
                dep = f"conflict (remove {found}, need {req})"
        else:
            dep = status
        lines.append(f"{entry['name']}: {entry['task']}")
        lines.append(f"  Status: {dep}")
        next_cmd = entry["next_command"]
        if next_cmd:
            lines.append(f"  Next: {next_cmd}")
        else:
            lines.append("  Next: unavailable until the adapter is included")
    return "\n".join(lines)


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _fmt_num(value: float) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{value:.6g}"


def _fmt_scalar(value: object) -> str | None:
    if value is None:
        return "none"
    if type(value) is bool:
        return "true" if value else "false"
    if _is_number(value):
        return _fmt_num(value)
    if isinstance(value, str):
        return value
    return None


def _fmt_caps(caps: object) -> str | None:
    if isinstance(caps, str) and caps:
        return caps
    if isinstance(caps, list) and caps and all(isinstance(item, str) and item for item in caps):
        shown = ", ".join(caps[:4])
        return f"{shown} and {len(caps) - 4} more" if len(caps) > 4 else shown
    if (
        isinstance(caps, dict)
        and caps
        and all(isinstance(k, str) and isinstance(v, str) and v for k, v in caps.items())
    ):
        pairs = [f"{k}: {v}" for k, v in list(caps.items())[:4]]
        shown = ", ".join(pairs)
        return f"{shown} and {len(caps) - 4} more" if len(caps) > 4 else shown
    return None


def _summarize_smipoly(result: dict) -> list[str] | None:
    products = result.get("products")
    declined = result.get("declined")
    if (
        result.get("evidence") != "hypothetical"
        or not isinstance(products, list)
        or not isinstance(declined, list)
    ):
        return None
    lines = [
        f"Hypothetical repeat units: {len(products)}",
        f"Monomers declined: {len(declined)}",
    ]
    for product in products[:3]:
        if not isinstance(product, dict) or not isinstance(product.get("psmiles"), str):
            return None
        unit = product["psmiles"]
        if len(unit) <= 70:
            lines.append(f"  {unit}")
    if products:
        lines.append("Check synthesis feasibility before using these structures.")
    elif declined:
        lines.append("Try monomers with a single terminal vinyl group.")
    return lines


def _summarize_polyomics(result: dict) -> list[str] | None:
    records = result.get("records")
    groups = result.get("independent_groups")
    ready = result.get("screen_ready")
    temperatures = result.get("tg_range_K")
    if (
        result.get("evidence") != "simulated"
        or type(records) is not int
        or type(ready) is not bool
        or not isinstance(temperatures, dict)
        or not _is_number(temperatures.get("min"))
        or not _is_number(temperatures.get("max"))
    ):
        return None
    low = _fmt_num(temperatures["min"])
    high = _fmt_num(temperatures["max"])
    if groups is None and result.get("screen_compatible") is False:
        check = "Catalog only. These records lack a supported screening format."
    elif type(groups) is int:
        status = "passed" if ready else "need at least 4 groups"
        check = f"Screening check: {groups} independent groups ({status})."
    else:
        return None
    lines = [f"Simulated records: {records}", f"Glass transition: {low} to {high} K", check]
    if result.get("duplicate_rows"):
        lines.append(f"Rows with repeated structures: {result['duplicate_rows']}")
    lines.append("No model was trained or experimentally validated.")
    return lines


def _summarize_comparisons(result: dict, *, consensus: bool) -> list[str] | None:
    comparisons = result.get("comparisons")
    if not isinstance(comparisons, dict) or not comparisons:
        return None
    step_lines: list[str] = []
    for step_key, entry in comparisons.items():
        if not isinstance(step_key, str) or not step_key or not isinstance(entry, dict):
            return None
        step = entry.get("step")
        if "step" in entry and (not _is_number(step) or step <= 0):
            return None
        agrees_fraction = entry.get("agrees_fraction")
        agrees_sse = entry.get("agrees_sse")
        diff = entry.get("max_abs_fraction_diff")
        if type(agrees_fraction) is not bool or type(agrees_sse) is not bool:
            return None
        if not _is_number(diff) or diff < 0:
            return None
        frac_status = "passed" if agrees_fraction else "failed"
        sse_status = "passed" if agrees_sse else "failed"
        title = f"Step {step_key}"
        if consensus:
            if step_key == "polykin":
                title = "PolyKin cumulative composition"
            else:
                title = f"IUPAC step {step_key.removeprefix('iupac_')}"
        step_lines.extend(
            [
                title,
                f"  Composition: {frac_status} (max diff {_fmt_num(diff)})",
                f"  SSE: {sse_status}",
            ]
        )
    if not consensus:
        return step_lines
    polykin = result.get("polykin")
    overall = result.get("all_agree")
    ranked = result.get("recommendations")
    spread = result.get("largest_numerical_spread")
    if (
        result.get("evidence") != "numerical_comparison"
        or type(overall) is not bool
        or not isinstance(polykin, dict)
        or not isinstance(ranked, list)
        or not isinstance(spread, dict)
        or not _is_number(spread.get("value"))
    ):
        return None
    if polykin.get("status") == "not_requested":
        step_lines.append("PolyKin: not requested.")
    elif polykin.get("status") == "compared" and type(polykin.get("agrees")) is bool:
        drift = "passed" if polykin["agrees"] else "failed"
        step_lines.append(f"PolyKin drift: {drift}.")
    else:
        return None
    verdict = "passed" if overall else "failed"
    lines = [
        f"Numerical agreement at fixed ratios: {verdict}.",
        f"Largest composition spread: {_fmt_num(spread['value'])}",
        *step_lines,
        "These checks don't establish experimental accuracy.",
    ]
    if ranked:
        first = ranked[0]
        if not isinstance(first, dict) or not all(
            _is_number(first.get(k)) for k in ("f0", "X", "dF")
        ):
            return None
        lines.extend(
            [
                "Top candidate for review:",
                f"  f0 = {first['f0']}, X = {first['X']}",
                f"  Assumed dF = {first['dF']}",
            ]
        )
    return lines


def _summarize_engine_result(engine: object, result: object) -> list[str] | None:
    if not isinstance(result, dict):
        return None
    if engine == "smipoly":
        return _summarize_smipoly(result)
    if engine == "polyomics":
        return _summarize_polyomics(result)
    if engine in ("iupac", "consensus"):
        return _summarize_comparisons(result, consensus=engine == "consensus")
    if engine == "polykin":
        agrees = result.get("agrees")
        errors = result.get("max_abs_error")
        tolerance = result.get("tolerance")
        if type(agrees) is not bool or not isinstance(errors, dict) or not errors:
            return None
        if not _is_number(tolerance) or tolerance < 0:
            return None
        items: list[tuple[str, float]] = []
        for key, val in errors.items():
            if not isinstance(key, str) or not _is_number(val) or val < 0:
                return None
            items.append((key, float(val)))
        items.sort(key=lambda pair: (-pair[1], pair[0]))
        status = "agreed" if agrees else "disagreed"
        lines = [
            f"Agreement: {status} (tolerance {_fmt_num(tolerance)}).",
            "Max abs error:",
        ]
        for key, val in items[:5]:
            note = " (above tolerance)" if val > tolerance else ""
            lines.append(f"  {key}: {_fmt_num(val)}{note}")
        if len(items) > 5:
            lines.append(f"  and {len(items) - 5} more.")
        return lines
    if engine == "baybe":
        if "cost" not in result or "cost_unit" not in result:
            return None
        candidate_id = result.get("candidate_id")
        values = result.get("values")
        units = result.get("units")
        cost = result.get("cost")
        cost_unit = result.get("cost_unit")
        if result.get("review_only") is not True:
            return None
        if not isinstance(candidate_id, str) or not candidate_id:
            return None
        if not isinstance(values, dict) or not values:
            return None
        if isinstance(units, dict):
            if not all(
                isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in units.items()
            ):
                return None
        elif not isinstance(units, str):
            return None
        if cost_unit is not None and not isinstance(cost_unit, str):
            return None
        if cost is None:
            cost_line = "Cost: not reported"
        elif _is_number(cost):
            cost_suffix = f" {cost_unit}" if cost_unit else ""
            cost_line = f"Cost: {_fmt_num(cost)}{cost_suffix}"
        else:
            return None
        value_lines: list[str] = []
        for key, val in values.items():
            if not isinstance(key, str):
                return None
            formatted = _fmt_scalar(val)
            if formatted is None:
                return None
            unit = units.get(key) if isinstance(units, dict) else None
            suffix = f" {unit}" if unit else ""
            value_lines.append(f"  {key}: {formatted}{suffix}")
        lines = [
            f"Candidate: {candidate_id}",
            "Review only: yes (human review before running).",
            "Values:",
            *value_lines[:6],
        ]
        if len(value_lines) > 6:
            lines.append(f"  and {len(value_lines) - 6} more.")
        if isinstance(units, str) and units:
            lines.append(f"Units: {units}")
        lines.append(cost_line)
        return lines
    if engine == "radonpy":
        smiles = result.get("smiles")
        formula = result.get("formula")
        molar_mass = result.get("molar_mass_g_mol")
        degree = result.get("degree")
        caps_text = _fmt_caps(result.get("caps"))
        if not isinstance(smiles, str) or not smiles:
            return None
        if not isinstance(formula, str) or not formula:
            return None
        if not _is_number(molar_mass) or molar_mass <= 0:
            return None
        if type(degree) is not int or degree <= 0:
            return None
        if caps_text is None:
            return None
        return [
            "Generated structure only (no MD).",
            f"Formula: {formula}",
            f"Molar mass: {_fmt_num(molar_mass)} g/mol",
            f"Degree: {degree}",
            f"Caps: {caps_text}",
            f"SMILES: {smiles}",
        ]
    return None


def _format_engines_result(data: dict) -> str:
    mode = data.get("mode")
    engine = data.get("engine")
    result = data.get("result")
    if mode == "demo":
        header = f"Synthetic demo for {engine} (sample data only)."
        fallback_header = f"Synthetic demo result for {engine} (sample data only)."
    elif engine == "polyomics" and isinstance(result, dict) and result.get("synthetic_fixture"):
        header = fallback_header = "PolyOmics result for the synthetic example."
    else:
        header = f"Result for {engine}."
        fallback_header = header
    summary_lines = _summarize_engine_result(engine, result)
    if summary_lines is None:
        return fallback_header + "\n" + json.dumps(result, indent=2, allow_nan=False)
    return "\n".join([header, *summary_lines, "Run with --json for full details."])


def _summary(name: str, data: dict, offset: int = 0) -> str | None:
    if name == "engines":
        if data.get("mode") in ("demo", "input"):
            return _format_engines_result(data)
        return _format_engines_catalog(data)
    if name == "describe":
        info = data["result"]
        rows = info["rows"]
        lines = [f"{rows} row{'s' if rows != 1 else ''} ({info['evidence']}, {info['format']})"]
        if "groups" in info:
            lines.extend(
                [
                    f"Runs: {info['runs']}    Groups: {info['groups']}",
                    "Initial feed: {} to {}".format(*info["f0_range"]),
                    "Conversion: {} to {}".format(*info["X_range"]),
                ]
            )
            if info["eligible_inverse_variance"]:
                lines.append("Standard uncertainties supplied for every row.")
            elif not info["standard"]:
                lines.append("Standard uncertainties weren't declared. Use uniform weighting.")
            else:
                lines.append(f"Missing uncertainties: {info['missing_dF']}. Use uniform weighting.")
        elif "samples" in info:
            lines.append(f"Samples: {info['samples']}")
            for field in ("methods", "criteria"):
                if field in info:
                    lines.append(f"{field.capitalize()}: {info[field]}")
        else:
            lines.extend(
                f"{status.capitalize()}: {n}" for status, n in info["status_counts"].items()
            )
        return "\n".join(lines)
    if name == "history":
        lines = []
        for entry in data["items"]:
            if entry["type"] == "import":
                lines.append(f"Table {entry['table_id']} ({entry['evidence']})")
            else:
                job = entry.get("job_id", "not submitted")
                lines.append(
                    f"Fit {job} ({entry.get('state', 'no job')}, {entry['evidence']})"
                    f"\n    Table {entry['table_id']}"
                )
        if data["next_offset"] is not None:
            lines.append(f"For more, add --offset {data['next_offset']}")
        if offset and not lines:
            return "No more entries. Omit --offset to return to the newest entries."
        return "\n".join(lines) or "No entries here. Use polymermcp ingest to import a table."
    from .presentation import summarize, warning_lines

    if name == "compare":
        lines = [f"Fit changes ({data['evidence']} inputs, second minus first)"]
        for ratio in ("r1", "r2"):
            first, second = (f"{data[k][ratio]:.6g}" for k in ("first", "second"))
            if first == second:
                lines.append(f"{ratio}: {first} (unchanged at displayed precision)")
            else:
                lines.append(f"{ratio}: {first} to {second} ({data['delta'][ratio]:+.4g})")
        lines.append("These changes alone don't establish an improvement.")
        return "\n".join(
            lines + warning_lines(w for w in data["warnings"] if w != "descriptive_only")
        )
    if name == "crosscheck":
        counts, metrics = data["counts"], data["metrics"]
        lines = [
            f"Scored {metrics['scored_rows']}/{counts['rows']} rows ({data['evidence']} inputs).",
            f"Held out each of {counts['folds']} feed levels in turn. {counts['inconclusive_folds']} inconclusive.",
        ]
        if counts["inconclusive_folds"]:
            lines.append("Check the unscored feeds in --json before interpreting errors.")
        if metrics["scored_rows"]:
            lines.extend(
                [
                    f"Mean absolute error in mole fraction: {metrics['mae']:.5g} (feed alone: {metrics['baseline_mae']:.5g})",
                    f"Bias (predicted minus observed): {metrics['bias']:+.5g}",
                ]
            )
        coverage = metrics["prediction_coverage_95"]
        if coverage["denominator"]:
            lines.append(
                f"95% prediction intervals contained {coverage['hits']}/{coverage['denominator']} observations with intervals."
            )
        else:
            lines.append(
                "Prediction coverage unavailable. Check the error model and usable draws in --json."
            )
        for warning in data["warnings"]:
            lines.append(
                f"Run {warning['run_id']}, data rows {warning['rows']}: {warning['message']}"
            )
        return "\n".join(lines)
    if name == "holdout":
        counts, metrics = data["counts"], data["metrics"]
        groups = counts["test_groups"]
        rows = counts["test_rows"]
        samples = (
            f"{rows} row{'s' if rows != 1 else ''} from {groups} group{'s' if groups != 1 else ''}"
        )
        lines = [
            f"Held out {samples} ({data['evidence']} inputs).",
            (
                f"Mean absolute error in mole fraction: {metrics['mae']:.5g} "
                f"(feed alone: {metrics['baseline_mae']:.5g})"
            ),
            f"Bias (predicted minus observed): {metrics['bias']:+.5g}",
        ]
        lines.extend(
            note
            for note in data["limitations"]
            if note.startswith(("Pure feed", "Coverage unavailable"))
        )
        return "\n".join(lines + warning_lines(data["fit"]["warnings"]))
    return summarize(name, data)


def main() -> int:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    # Even the common parser can fail before returning its --json flag.
    json_mode = "--json" in takewhile(lambda arg: arg != "--", sys.argv[1:])
    parser_class = _JsonParser if json_mode else argparse.ArgumentParser
    common = parser_class(add_help=False, allow_abbrev=False)
    common.add_argument("--project", type=Path)
    output = common.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--human", action="store_true")
    job_id = None
    try:
        options, rest = common.parse_known_args()
        args = vars(parser(parser_class).parse_args(rest))
        name = args.pop("command")
        job_id = args.get("job_id")
        if name != "serve" and isinstance(sys.stdout, io.TextIOWrapper) and not sys.stdout.isatty():
            # Windows pipes may default to a code page that cannot represent the saved path.
            sys.stdout.reconfigure(encoding="utf-8")
        data = dispatch(options.project, name, args)
        if data is None:
            return 0
        if not options.json and name == "demo":
            print(
                f"Synthetic example: r1 = {data['r1']:.6g}, r2 = {data['r2']:.6g}. Replay matched."
            )
            if "report_path" in data:
                print("Open", data["report_path"])
            elif options.project:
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
        elif name == "engines" and args.get("example"):
            print(json.dumps(data, indent=None if options.json else 2, allow_nan=False))
        else:
            summary = None
            if not options.json and (options.human or sys.stdout.isatty()):
                summary = _summary(name, data, args.get("offset", 0))
            print(summary or json.dumps(data, indent=None if options.json else 2, allow_nan=False))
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
