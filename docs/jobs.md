# Local jobs

`polymermcp.jobs.Queue(root: Path)` uses `catalog.sqlite3` for a project (backup includes the queue) or `jobs.sqlite` for standalone use in an **existing**
operator-selected local project directory. It does not use the catalog. The application
launches the runner and supplies a trusted handler. Importing this module starts nothing.

## Calls

- `submit(kind: str, payload: dict, request_id: str) -> str` returns a job ID. Kind and
  request ID are project identifiers (`[a-zA-Z0-9_-]{1,96}`). Replaying the same request
  ID, kind and JSON input returns the original ID, even after completion. Object key order
  does not matter; numeric encodings like `1` and `1.0` differ. Reusing an ID for different
  input raises `Problem("request_conflict", ...)`.
- `get(job_id: str) -> dict` returns `job_id`, `state`, `kind`, `payload`, `result`,
  `error`, `attempt` (zero before claim), `progress` (fraction), `checkpoint` and
  `cancel_requested`. Payload, result, checkpoint and error are decoded JSON objects;
  the latter three can be null. Use finite JSON values, string keys and lists, not tuples.
- `cancel(job_id: str) -> None` immediately cancels queued work. Running work stays
  `running` with `cancel_requested=true` until the handler exits or recovery observes
  expiry. If cancellation commits before completion, it wins over results and retries.
  Terminal jobs are unchanged. Both lookup and cancellation raise `job_not_found` for
  unknown IDs.
- `run_one(handler) -> bool` recovers expired work and claims the oldest eligible job.
  `True` means it claimed an attempt, **not** that the job succeeded. `False` can mean an
  empty queue, a busy slot, or a deferred retry. Poll again with a delay; `get` does not
  run recovery. The queue never treats job data as a command, path or import name.

The handler signature is `handler(kind: str, payload: dict, cancelled: JobControl) -> dict`.
Dispatch only approved kinds. `cancelled()` detects a cancellation request or lost lease.
`cancelled.checkpoint` is the resume snapshot at claim, initially `None`.
`cancelled.report(progress: float, checkpoint: dict | None = None) -> bool` atomically
stores a fraction in `[0, 1]` and optionally replaces the checkpoint; omitting it keeps
the previous one. Stop if the call returns `False`. Successful completion sets progress
to one. Use state, not progress, to detect completion.

```python
from polymermcp.domain import Problem


def handle(kind, payload, cancelled):
    if kind != "synthetic_count":
        raise Problem("unsupported_kind", "Unknown job kind")
    start = (cancelled.checkpoint or {}).get("done", 0)
    for i in range(start, 10):
        if cancelled():
            return {}
        # One bounded, replay-safe unit of work.
        if not cancelled.report((i + 1) / 10, {"done": i + 1}):
            return {}
    return {"done": 10}
```

## Failure and recovery

SQLite serializes short write transactions; no transaction spans handler execution. A
unique index permits one running job per project. An attempt-scoped thread renews its
30-second lease every 5 seconds, including while a cancellation is pending. Only a live,
matching attempt can renew, checkpoint or publish. If the runner dies, the next
`run_one` after expiry cancels requested work or makes it eligible for immediate replay.
The attempt limit is three, including crashes. This assumes local SQLite locking and a
stable system clock. A stuck handler that keeps heartbeating needs runner supervision;
cancellation is cooperative, not a process kill.

Only `Problem(..., retryable=True)` requests handler retries, after 1 then 2 seconds.
Its `detail` is visible in `error` during backoff and cleared on claim. On exhaustion
`state` is `failed` even if `retryable` still describes a transient cause. Other problems,
invalid results and ordinary unexpected exceptions fail without retry. Unexpected
exception messages are not stored. Keep explicit problem details safe to disclose.

Execution is **at least once** across recovery, not exactly once. Fencing protects the
queue, not external side effects: an expired worker could still be computing. Poll between
bounded steps, make work replay-safe, and publish through the fenced result. Do not use
this lease as a lock on an external system.

## Offline density data

`validate_density_protocol(protocol: dict) -> dict` accepts the `density_v1` subset of
`poly_simulate` without `request_id` (pass that separately to `submit`). Submitting kind
`density_v1` applies this check automatically. All fields below are required, with no
extras. Material and protocol IDs are identifiers, not paths or resolved resources.
Bounds are integer seed 1–2147483647, cores 1–128, RAM 1–524288 MiB, wall time 1–10080
minutes. These are input limits, not resource reservations or runtime enforcement.

```python
from polymermcp.jobs import density_bundle

protocol = {
    "preset": "density_v1", "material_id": "synthetic", "protocol_id": "example",
    "seed": 5, "cores": 1, "ram_mib": 512, "wall_minutes": 10,
}
bundle = density_bundle(protocol, [1.0, 1.001] * 20)  # synthetic samples only
```

`density_bundle(protocol: dict, density_g_cm3: list[float]) -> dict` returns portable
JSON data (`format: density_bundle_v1`), the validated protocol, a copy of the supplied
trace and `stationarity` diagnostics. Supply 20–100000 equally spaced production samples
in `[1e-6, 100]` g/cm³. Invalid inputs raise `Problem`; a failed screen retains the data.
No simulator, backend, filesystem access or executable content is involved.

The screen splits the series into four consecutive nearly equal blocks. It reports block
means and population standard deviations, the range of each across blocks, and absolute
least-squares linear drift over the full series. Each range and the drift are divided by
the overall mean. `passed` requires all three ratios to be at most 0.01. This heuristic
can miss autocorrelation, periodicity or a poorly sampled regime. It does not establish
stationarity, equilibration, convergence or physical validity.

## Offline simulation exchange

Use `polymermcp.exchange.request_bundle(protocol)` to serialize an approved request, then `read_result(request, response)` from the same module to check a returned bundle. Both inputs are bytes. This is file exchange; no remote connection or simulation is started. `polymermcp.replicates` analyzes paired density and energy traces. An arbitrary change in the energy zero can hide a trend in relative metrics. As an additional check, a fitted end-to-end energy change greater than three times the largest within-block population standard deviation fails the screen. This is a heuristic, not a convergence test. The optional Linux check runs only a fixed Lennard-Jones fluid. It does not test polymer construction or establish a density prediction.
