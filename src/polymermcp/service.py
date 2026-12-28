"""Shared project actions. Local paths enter only through the operator-selected root."""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from time import sleep
from uuid import uuid4

from . import __version__
from .domain import Pair, Problem, capabilities
from .ingestion import MAX_BYTES, parse_csv
from .jobs import Queue
from .kinetics import SOLVER_INFO, drift, instant
from .store import Project
from .uncertainty import fit_warnings as _fit_warnings


def encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def pin() -> dict:
    modules = ("domain.py", "kinetics.py", "inference.py")
    source = b"\0".join(
        Path(__file__).with_name(m).read_text(encoding="utf8").encode() for m in modules
    )
    return {
        "implementation": hashlib.sha256(source).hexdigest(),
        "version": __version__,
        "solver": SOLVER_INFO,
        "estimator": "grouped-nls-v1",
        "dependencies": {k: version(k) for k in ("numpy", "scipy")},
        "basis": "mole fraction",
    }


def check_pin(payload: dict):
    expected = pin()
    method = dict(payload["method"])
    # The first development build predates implementation fingerprints.
    if "implementation" not in method and method.get("version") == "0.1.0.dev1":
        method["implementation"] = (
            "ab1961f068f1ee9960abefa30893cd4a515134e19366db8ce6f37933d154ca16"
        )
    # A packaging-only change can replay identical mathematics and dependencies.
    if not method.pop("version", None) or not expected.pop("version") or method != expected:
        raise Problem(
            "environment_mismatch",
            "Restore the recorded version and locked dependencies before replay",
        )


def resource(project: Path, artifact_id: str) -> str:
    raw = Project(project).read(artifact_id)
    if len(raw) > MAX_BYTES:
        raise Problem("too_large", "Export this artifact locally")
    return raw.decode("utf-8")


def required(p: Project, run: str, kind: str) -> dict:
    record = p.get(run)
    if record["kind"] != kind:
        raise Problem("wrong_kind", f"Expected a {kind} record")
    return record


def _verify_sources(p: Project, table: dict, verified: set[str]) -> None:
    # Store reads verify one document, not its parents. Check each revision once per page.
    evidence = table["evidence"]
    while table["id"] not in verified:
        parents = table["parents"]
        if len(parents) not in (2, 3):
            raise Problem("wrong_source", "Missing or ambiguous table ancestry")
        source = required(p, parents[0], "source")
        if source["parents"] != [parents[1]] or source["evidence"] != evidence:
            raise Problem("wrong_source", "Table source or evidence differs from its manifest")
        data = table["data"]
        if data.get("format") == "iupac_v1" and data["standard"] is not source["data"].get(
            "standard"
        ):
            raise Problem("wrong_source", "Standard uncertainty declaration differs from source")
        original = parse_csv(
            p.read(parents[1]), data["format"], standard=source["data"]["standard"]
        )
        if encode(original) != encode(data):
            raise Problem("wrong_source", "Table differs from its original CSV source")
        verified.add(table["id"])
        if len(parents) == 2:
            return
        table = required(p, parents[2], "table")
        if not _extends(data, table["data"]):
            raise Problem("wrong_source", "Table does not extend its recorded previous revision")
        if table["evidence"] != evidence:
            raise Problem("wrong_source", "Table evidence differs from its previous revision")


def _extends(new: dict, old: dict) -> bool:
    return (
        all(old.get(k) == new.get(k) for k in ("format", "pair", "conditions", "standard"))
        and len(new["rows"]) > len(old["rows"])
        and new["rows"][: len(old["rows"])] == old["rows"]
    )


def _check_request(p: Project, payload: dict) -> None:
    request = required(p, payload["request"], "fit_request")
    expected = {**request["data"], "request": request["id"]}
    if request["parents"] != [payload.get("table_id")] or encode(payload) != encode(expected):
        raise Problem("request_conflict", "Job inputs differ from the recorded fit request")


def _check_fit_options(obs: dict, a: dict) -> None:
    if a["weighting"] == "inverse_variance" and (
        not obs["standard"] or any(r["dF"] is None for r in obs["rows"])
    ):
        raise Problem("uncertainty", "Supply standard uncertainties for every row")
    if (
        not 1 <= a["bootstrap"] <= 5000
        or not 1 <= a["seed"] <= 2147483647
        or a["weighting"] not in ("inverse_variance", "uniform")
        or len(obs["rows"]) * a["bootstrap"] > 500000
    ):
        raise Problem(
            "validation",
            "Check seed, weighting and bootstrap count (maximum 500000 row-resamples)",
        )


def _validation_table(root: Path, table_id: str, settings: dict) -> dict:
    p = Project(root)
    table = required(p, table_id, "table")
    obs = table["data"]
    if obs["format"] != "iupac_v1":
        raise Problem("wrong_source", "Choose a kinetic table imported with iupac_v1")
    _check_fit_options(obs, settings)
    _verify_sources(p, table, set())
    return table


def crosscheck(
    root: Path,
    table_id: str,
    weighting: str = "uniform",
    bootstrap: int = 20,
    seed: int = 1,
    measurement_error: str | None = None,
) -> dict:
    """Leave out each feed in turn without writing a new analysis."""
    from .validation_batches import evaluate_batches

    settings = {"weighting": weighting, "bootstrap": bootstrap, "seed": seed}
    table = _validation_table(root, table_id, settings)
    obs = table["data"]
    if measurement_error and (not obs["standard"] or any(row["dF"] is None for row in obs["rows"])):
        raise Problem(
            "uncertainty",
            "Prediction intervals need standard dF for every row. Check your uncertainties or omit --measurement-error.",
        )
    result = evaluate_batches(
        obs,
        evidence=table["evidence"],
        measurement_error=measurement_error,
        weighting=weighting,
        bootstrap=bootstrap,
        seed=seed,
    )
    return dict(result, table_id=table_id, method=pin(), seed=seed)


def holdout(
    root: Path,
    table_id: str,
    groups: list[str],
    weighting: str = "uniform",
    bootstrap: int = 20,
    seed: int = 1,
) -> dict:
    """Score independent groups without submitting a job or saving another fit."""
    from .validation import validate_holdout

    settings = {"weighting": weighting, "bootstrap": bootstrap, "seed": seed}
    table = _validation_table(root, table_id, settings)
    obs = table["data"]
    result = validate_holdout(_fit_rows(obs), groups=groups, **settings)
    return dict(
        result,
        evidence=table["evidence"],
        table_id=table_id,
        groups=groups,
        conditions=obs["conditions"],
        pair=obs["pair"],
        method=pin(),
    )


def _fit_rows(obs: dict) -> list[dict]:
    return obs["rows"] if obs["standard"] else [{**r, "dF": None} for r in obs["rows"]]


def calculate(p: Project, payload: dict, cancelled=None) -> dict:
    from .inference import fit

    check_pin(payload)
    table = required(p, payload["table_id"], "table")
    obs = table["data"]
    if (
        payload["evidence"] != table["evidence"]
        or payload["pair"] != obs["pair"]
        or payload["conditions"] != obs["conditions"]
    ):
        raise Problem("wrong_source", "Fit request differs from the recorded table")
    _verify_sources(p, table, set())
    return fit(
        _fit_rows(obs),
        weighting=payload["weighting"],
        bootstrap=payload["bootstrap"],
        seed=payload["seed"],
        cancelled=cancelled,
    )


def work(root: Path, *, wait: bool = True) -> int:
    from .updater import ROOT_VAR, active_job

    with active_job() if os.environ.get(ROOT_VAR) else nullcontext():
        p = Project(root)
        try:
            queue = Queue(p.root, catalog_stat=p._catalog_stat)
        except Problem as exc:
            if exc.detail["code"] == "project_changed":
                return 0
            raise
        return _drain(p, queue, wait=wait)


def _drain(p: Project, queue: Queue, *, wait: bool) -> int:
    def handle(kind, payload, control):
        if kind != "fit":
            raise Problem("unsupported", "Only fitting jobs are enabled")
        _check_request(p, payload)
        control.report(0.05, {"step": "validated"})
        result = calculate(p, payload, control)
        if control():
            raise Problem("cancelled", "Fit cancelled")
        control.report(0.95, {"step": "estimated"})
        return result

    count = 0
    while True:
        if not queue.run_one(handle):
            # One timed recheck per miss, outside SQLite. A renewed lease belongs
            # to a live worker; don't follow its heartbeats indefinitely.
            delay = queue._retry_delay() if wait else None
            if delay is None:
                break
            if delay:
                sleep(delay)
            if not queue.run_one(handle):
                break
        count += 1
    return count


def start(root: Path):
    # A client may disconnect immediately. Never share its protocol or stderr pipes.
    from .updater import ROOT_VAR, _register_job

    env = os.environ.copy()
    env.pop("POLYMERMCP_SWITCH_OWNER", None)
    marker = _register_job() if env.get(ROOT_VAR) else None
    if marker:
        env["POLYMERMCP_HANDOFF"] = marker.name
    # Keep isolation, but use the submitting package even when -I ignores PYTHONPATH.
    entry = (
        "import sys; sys.path.insert(0, sys.argv.pop(1)); "
        "from polymermcp.cli import main; raise SystemExit(main())"
    )
    package_root = str(Path(__file__).resolve().parents[1])
    args = [sys.executable, "-I", "-B", "-c", entry, package_root, "worker", "--project", str(root)]
    try:
        subprocess.Popen(
            args,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        if marker:
            marker.unlink()
        raise


def lookup(p: Project, a: dict) -> dict:
    limit = a.get("limit", 50)
    offset = a.get("offset", 0)
    if not 1 <= limit <= 100 or offset < 0:
        raise Problem("validation", "Invalid page")
    page = p.list("table", limit, offset)
    matches = []
    verified: set[str] = set()
    for record in page:
        table = record["data"]
        if record["evidence"] != a["evidence"]:
            continue
        if a.get("conditions") and table.get("conditions") != a["conditions"]:
            continue
        for row in table["rows"]:
            if a.get("material_id") and row.get("sample_id") != a["material_id"]:
                continue
            if (
                table["format"] == "campaign_v1"
                and a.get("endpoint") == "responses"
                and row["status"] != "completed"
            ):
                continue
            if a.get("endpoint") and row.get(a["endpoint"]) in (None, ""):
                continue
            _verify_sources(p, record, verified)
            matches.append(record["id"])
            break
    return {"records": matches, "next_offset": offset + limit if len(page) == limit else None}


def call(project: Path, name: str, args: dict, *, background=True) -> dict:
    op = name.removeprefix("poly_")
    a = args

    def result(data: dict, run_id=None, warnings=None) -> dict:
        return {"run_id": run_id or uuid4().hex, "result": data, "warnings": warnings or []}

    if op == "balance":
        from .balance import check_balance

        return result(check_balance(**a))
    if op == "target":
        from .target import target_feed

        return result(target_feed(**a))
    if op == "sequences":
        from .sequences import sequence_stats

        return result(sequence_stats(**a))
    if op == "moments":
        from .distribution_moments import mass_moments

        return result(mass_moments(**a))
    if op == "timecourse":
        from .timecourse import time_at_conversion

        return result(time_at_conversion(**a))
    if op == "instant":
        return result({"F1": instant(a["f1"], a["r1"], a["r2"])})
    if op == "drift":
        Pair.model_validate(a["pair"])
        return result({"points": drift(a["f10"], a["r1"], a["r2"], a["X"])})
    if op == "capabilities":
        from .server import schemas

        return result(
            {
                "packages": capabilities(),
                "tools": [s["name"] for s in schemas()],
                "method": pin(),
                "simulation": "unavailable",
            }
        )
    if op == "history":
        from .history import recent

        return result(recent(project, **a))
    p = Project(project)
    key = hashlib.sha256(encode([op, a["request_id"]])).hexdigest() if "request_id" in a else None
    if op == "register":
        from .identity import register

        material = register(a["architecture"], a["units"], a["stereo"])
        rid = p.put("material", material, request_id=key)
        return result({k: material[k] for k in ("material_id", "normalized_units")}, rid)
    if op == "stage":
        raw = a["csv"].encode()
        if (
            not 0 < len(raw) <= MAX_BYTES
            or a["evidence"] not in ("synthetic", "simulated", "measured")
            or type(a["standard"]) is not bool
        ):
            raise Problem("validation", "Check CSV size, evidence and uncertainty")
        art = p.stage(raw)
        rid = p.put(
            "source",
            {"standard": a["standard"]},
            parents=[art],
            evidence=a["evidence"],
            request_id=key,
        )
        return result({"artifact_id": art, "manifest_id": rid}, rid)
    if op in ("ingest", "append"):
        source = required(p, a["manifest_id"], "source")
        if [a["artifact_id"]] != source["parents"]:
            raise Problem("wrong_source", "Artifact and manifest differ")
        parsed = parse_csv(
            p.read(a["artifact_id"]), a["format"], standard=source["data"]["standard"]
        )
        parents = [source["id"], a["artifact_id"]]
        if op == "append" and not a.get("previous"):
            raise Problem("revision_mismatch", "Append requires a previous table")
        if a.get("previous") is not None:
            previous = required(p, a["previous"], "table")
            old = previous["data"]
            _verify_sources(p, previous, set())
            if previous["evidence"] != source["evidence"] or not _extends(parsed, old):
                raise Problem(
                    "revision_mismatch",
                    "Append observations to a complete unchanged table with matching evidence",
                )
            parents.append(previous["id"])
        rid = p.put("table", parsed, parents=parents, evidence=source["evidence"], request_id=key)
        return result({"table_id": rid, "accepted": len(parsed["rows"])}, rid)
    if op == "describe":
        from .coverage import table_summary

        table = required(p, a["table_id"], "table")
        _verify_sources(p, table, set())
        return result(
            {
                **table_summary(table["data"]),
                "table_id": table["id"],
                "evidence": table["evidence"],
                "source_id": table["parents"][0],
                "previous": next(iter(table["parents"][2:]), None),
            },
            table["id"],
        )
    if op == "lookup":
        return result(lookup(p, a))
    if op == "provenance":
        rec = p.get(a["run_id"])
        parents = rec["parents"]
        return result(
            {
                "manifest_id": rec["id"],
                "parents": [k for k in parents if k.startswith("run_")],
                "artifacts": list(rec["metadata"]["artifacts"]),
            },
            rec["id"],
        )
    if op == "artifact":
        return result({"text": resource(project, a["artifact_id"])})
    q = Queue(p.root, catalog_stat=p._catalog_stat)
    if op == "fit":
        table = required(p, a["table_id"], "table")
        obs = table["data"]
        if obs["format"] != "iupac_v1" or obs["pair"] != a["pair"]:
            raise Problem("pair_mismatch", "Use the same ordered pair as the kinetic table")
        _check_fit_options(obs, a)
        params = {k: a[k] for k in ("table_id", "pair", "weighting", "bootstrap", "seed")}
        params.update(method=pin(), evidence=table["evidence"], conditions=obs["conditions"])
        rid = p.put("fit_request", params, parents=[a["table_id"]], request_id=key)
        jid = q.submit("fit", {**params, "request": rid}, rid)
        if q.get(jid)["state"] == "queued":
            if background:
                start(p.root)
            else:
                work(p.root, wait=False)
        job = q.get(jid)
        warnings = _fit_warnings(job["result"]) if job["state"] == "succeeded" else []
        return result({"job_id": jid, "state": job["state"]}, rid, warnings)
    if op not in ("job", "cancel", "result", "information", "export", "replay", "predict"):
        raise Problem("unsupported", "Unsupported operation")
    jid = a["job_id"]
    job = q.get(jid)
    if job["kind"] != "fit" or "request" not in job["payload"]:
        raise Problem("wrong_kind", "Expected a fit job with a recorded request")
    if background and op == "job" and job["state"] in ("queued", "running"):
        wake = q._recover_for_poll()
        if wake is not None:
            if wake:
                start(p.root)
            job = q.get(jid)
    params = job["payload"]
    rid = params["request"]
    if op == "cancel":
        cancel = p.put("cancel", {"job_id": jid}, parents=[rid], request_id=key)
        if q._cancel(jid) and background:
            start(p.root)
        return result({"job_id": jid, "state": q.get(jid)["state"]}, cancel)
    error = job["error"]
    warnings = []
    if job["state"] == "succeeded":
        _check_request(p, params)
        warnings = _fit_warnings(job["result"])
    if op == "job":
        messages = (
            [error["message"]]
            if error
            else [f"Attempt {job['attempt']}, progress {job['progress']:.0%}"]
        )
        return result(
            {"job_id": jid, "state": job["state"], "artifacts": [], "messages": messages},
            rid,
            warnings,
        )
    if job["state"] != "succeeded":
        if error:
            raise Problem(**error)
        raise Problem(job["state"], "No completed fit yet. Inspect the job.")
    fit = job["result"]
    if op == "replay":
        # calculate verifies the pin and source chain before we publish an analysis.
        rerun = calculate(p, params)
        if encode(rerun) != encode(fit):
            return result({"matched": False, "r1": rerun["r1"], "r2": rerun["r2"]}, rid, warnings)
    rid = p.put(
        "analysis",
        {"job_id": jid, "fit": fit, "inputs": params},
        parents=[rid],
        request_id="analysis_" + jid,
    )
    if op == "result":
        return result({**fit, "inputs": params}, rid, warnings)
    if op == "export":
        from .report import render

        manifest = p.get(rid)
        assets = {k: p.stage(v) for k, v in render(manifest).items()}
        report = p.put("report", assets, parents=[rid, *assets.values()], request_id=key)
        return result({"artifacts": assets}, report, warnings)
    if op == "replay":
        return result({"matched": True, "r1": fit["r1"], "r2": fit["r2"]}, rid, warnings)
    check_pin(params)
    if fit["r1"] is None or fit["r2"] is None:
        raise Problem("inconclusive", "Fit did not identify a solution")
    if op == "predict":
        return result(drift(a["f0"], fit["r1"], fit["r2"], [a["X"]])[0], rid, warnings)
    from .design import information

    obs = required(p, params["table_id"], "table")["data"]
    if not obs["standard"]:
        raise Problem("uncertainty", "Information gain requires standard uncertainties")
    if (len(obs["rows"]) + len(a["grid"])) * (1 + len(fit["draws"])) > 1_000_000:
        raise Problem(
            "validation",
            "Reduce the grid or bootstrap count to stay within 1,000,000 point evaluations",
            ["grid"],
        )
    ranked = information(obs["rows"], fit["r1"], fit["r2"], a["grid"], fit["draws"] or None)
    return result(
        {
            "ranked": ranked,
            "review_required": True,
            "criterion": "Increase information for both ratios; rank new directions first for singular designs",
        },
        rid,
        warnings,
    )
