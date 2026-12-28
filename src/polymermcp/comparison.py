"""Descriptive changes between verified fits of successive observation tables."""

from pathlib import Path

from . import service
from .domain import Problem
from .jobs import Queue
from .store import Project


def _fit(project: Project, queue: Queue, job_id: str) -> dict:
    job = queue.get(job_id)
    if job["kind"] != "fit" or "request" not in job["payload"]:
        raise Problem("wrong_kind", "Expected a fit job with a recorded request")
    if job["state"] != "succeeded":
        raise Problem(job["state"], f"Fit {job_id} has not succeeded. Inspect the job.")
    service._check_request(project, job["payload"])
    if not isinstance(job["result"], dict) or job["result"].get("status") != "ok":
        raise Problem("inconclusive", "Cannot compare inconclusive or nonconverged fits")
    return job


def _check_revision(project: Project, first: str, second: str) -> None:
    table = service.required(project, second, "table")
    while len(table["parents"]) == 3:
        parent = service.required(project, table["parents"][2], "table")
        old, new = parent["data"], table["data"]
        n = len(old["rows"])
        if (
            any(old.get(k) != new.get(k) for k in ("format", "pair", "conditions", "standard"))
            or len(new["rows"]) <= n
            or new["rows"][:n] != old["rows"]
        ):
            break
        if parent["id"] == first:
            return
        table = parent
    raise Problem(
        "revision_mismatch", "The second fit must use an appended revision of the first table"
    )


def _summary(project: Project, job: dict) -> dict:
    # The service result/replay actions publish an analysis. Verify without writing one.
    inputs, fit = job["payload"], job["result"]
    if service.encode(service.calculate(project, inputs)) != service.encode(fit):
        raise Problem("replay_mismatch", "Recorded fit differs from replay")
    return {
        "job_id": job["job_id"],
        "fit_request_id": inputs["request"],
        "table_id": inputs["table_id"],
        **{k: fit[k] for k in ("r1", "r2", "status", "diagnostics", "warnings")},
    }


def compare(root: Path, first: str, second: str) -> dict:
    """Return second-minus-first changes, not a test of significance or improvement."""
    project = Project(root)
    # Queue initialization would create tables in a project that has never run a fit.
    if not project.list("fit_request", limit=1):
        raise Problem("job_not_found", "No fit requests in this project")
    queue = Queue(project.root)
    before, after = _fit(project, queue, first), _fit(project, queue, second)
    a, b = before["payload"], after["payload"]
    for field in ("pair", "conditions", "evidence", "method", "weighting", "bootstrap", "seed"):
        if a[field] != b[field]:
            raise Problem("incompatible_fits", f"Fits differ in {field}", [field])
    _check_revision(project, a["table_id"], b["table_id"])
    left, right = _summary(project, before), _summary(project, after)
    return {
        **{k: a[k] for k in ("pair", "conditions", "evidence", "method")},
        "first": left,
        "second": right,
        "delta": {k: right[k] - left[k] for k in ("r1", "r2")},
        "interpretation": (
            "Descriptive only: second minus first, not a significance test or proof of improvement."
        ),
        "warnings": ["descriptive_only", *left["warnings"], *right["warnings"]],
    }
