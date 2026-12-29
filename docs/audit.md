# Trace the inputs to a saved run

Use `polymermcp.lineage.trace` to answer “Which inputs did this run declare?”
Give it a trusted local project directory and the **run ID**, not a job ID,
artifact ID or filename. For a saved report, start with the `run_id` returned by
`export`. Follow its analysis parent to the fit request, imported table, source
manifest and original CSV artifact. The report's own files are separate parents.

## Try a synthetic trace

This example creates a disposable project. Only the setup writes records;
`trace` reads one committed snapshot without creating or migrating a catalog.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from polymermcp.lineage import trace
from polymermcp.store import Project

with TemporaryDirectory() as directory:
    root = Path(directory)
    project = Project(root, create=True)
    raw = project.stage(b"synthetic input")
    run = project.put("source", {}, parents=[raw], evidence="synthetic")
    graph = trace(root, run)
    assert graph["complete"]
    assert [node["id"] for node in graph["nodes"]] == [raw, run]
    assert graph["nodes"][0]["path"] == [run, raw]
```

## Read the graph

Check `complete` first. When true, `status` is `complete` and `issues` is empty.
`nodes` lists parents before their dependents, not by timestamp. Each ID appears
once. `parents` preserves every declared link in order, including repeated inputs.
`path` goes the opposite way from the list order: from the requested run to this
node, inclusive. It shows one shortest route, with ties settled by parent order.
For example, a table can link to the CSV both directly and through its source;
use `parents` to see both routes.

Run `evidence` is the stored class (`synthetic`, `simulated`, `measured` or
`derived`). A derived analysis does not make its inputs measured. Check the source
and table nodes. Custom labels for kind or evidence appear as `other`. Artifacts
have `kind` `artifact`, `size_bytes` in bytes and null evidence. Treat even these
IDs and links as private. The graph omits file contents, run data, request keys,
environment details and filesystem paths.

## Incomplete traces and recovery

If `status` is `incomplete`, inspect each issue's `code`, `path` and `recovery`.
Returned nodes can still name unresolved parents. Do not treat a partial graph as
verified ancestry.

- `node_limit`: `max_nodes` defaults to 128. It accepts integers from 1 to 256,
  including the requested run, artifacts and failed lookups. The issue shows the
  first skipped ID. Increase the budget or trace an earlier run separately.
- `link_limit`: the graph allows 4,096 parent references, including duplicates.
  A run that would exceed the remaining budget is omitted, not silently shortened.
  Inspect smaller branches separately.
- `not_found`: confirm the ID and project. No other catalog is searched. A backup
  may predate the run or one of its inputs.
- `corrupt`: stop relying on the chain. Preserve the original and [restore a
  trusted backup](store.md#snapshots) to a new directory. Trace the same ID there;
  restoration preserves project identity. Never overwrite a failing record.

Invalid arguments and failures to open or maintain a consistent snapshot raise
`polymermcp.domain.Problem`. Check `detail["code"]`, `detail["fields"]` and
`detail["retryable"]`. Use an existing current-schema project on a filesystem with
SQLite locking. If a read-only WAL snapshot is unavailable, retry with an existing
project connection open.

## What the check establishes

`Project.get` verifies the run document, project identity and data digest.
`Project.read` verifies artifact bytes against their project-scoped IDs. The trace
also checks the direct artifact digest declarations on each visited run. The
budgets bound graph traversal, not individual payload sizes: the store reads a
whole record or artifact at a time.

Only declared parents count. IDs embedded in data, queue state and unrelated runs
are not inspected. Use `polymermcp.audit.audit_project(root)` for catalog-wide
integrity and parent order checks. Neither operation authenticates the author,
replays the science or proves the declared evidence is accurate.
