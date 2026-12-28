# PolymerMCP over stdio

The operator selects one project when launching the process. The CLI calls
`polymermcp.server.serve(project: Path) -> None` synchronously. The official MCP 1.x
low-level server uses stdin and stdout for MCP messages until disconnect. Keep launcher
output and diagnostics off stdout. There is no HTTP listener, project-switching tool,
installer, updater or filesystem-path argument.

## Registry and migration

`polymermcp.server.schemas() -> list[dict]` is the package's tool registry. Each entry has
`name`, `description`, `inputSchema` and `outputSchema`. For a starter-format snapshot,
wrap the list as `{"tools": schemas()}` before JSON serialization. The server does not
load a snapshot, scan a project or import the service during discovery.

Refresh cached tool lists and use `tools/list` rather than advertising the entire starter
catalog. `poly_register`, `poly_ingest`, `poly_instant`, `poly_drift`, `poly_fit`,
`poly_job`, `poly_cancel` and `poly_provenance` retain their starter contracts.
`poly_screen`, `poly_simulate` and `poly_suggest` are deferred, not stubs.

New tools require exactly the arguments below. IDs are 1–96 ASCII letters, digits,
underscores or hyphens. Extension results are objects and may contain additional keys.

| Tool | Arguments | Use |
| --- | --- | --- |
| `poly_balance` | `f0`, `X`, `f1`, `F`, `tolerance` | Check M1 balance with an absolute half-width on each reported fraction. |
| `poly_target` | `target`, `X`, `r1`, `r2` | Find the initial feed for a cumulative composition, given positive ratios. |
| `poly_sequences` | `f1`, `r1`, `r2` | Estimate ordered sequence fractions and run lengths at fixed feed. |
| `poly_moments` | `molar_mass`, `mass` | Compute molar mass averages from paired arrays of g/mol and integrated bin masses. |
| `poly_timecourse` | `minutes`, `conversion`, `target` | Interpolate times from strictly increasing paired observations. |
| `poly_engines` | none | Discover the built-in comparison without running it. |
| `poly_engine` | `name`, `payload` | [Compare IUPAC and native predictions](protocol.md) at supplied ratios without saving a run. |
| `poly_capabilities` | `{}` | Inspect capabilities; package discovery alone does not establish backend readiness. |
| `poly_stage` | `request_id`, `csv`, `evidence`, `standard` | Send nonempty inline CSV (≤4 MiB UTF-8), `measured`, `synthetic` or `simulated` evidence, and a boolean flag meaning dF is a standard uncertainty. Pass the returned `artifact_id` and `manifest_id` to `poly_ingest` with its format and a new request ID. |
| `poly_history` | Optional `limit`, `offset` | Page through tables and fits, newest first. Continue at `next_offset` until it is null. |
| `poly_describe` | `table_id` | Inspect coverage and evidence before choosing a weighting. |
| `poly_result` | `job_id` | Read results after polling `poly_job`. |
| `poly_information` | `job_id`, `grid` | Supply 1–200 objects such as `{"f0":0.4,"X":0.3,"dF":0.02}`. Use molar fractions: `0 ≤ f0 ≤ 1`, `0 < X < 1`, `dF > 0`. |
| `poly_lookup` | `evidence`, `limit`, optional `offset`, `conditions`, `material_id`, `endpoint` | Table IDs for matching records. Material filter refers to the sample ID. Follow `next_offset` even on empty filtered pages. |
| `poly_append` | `request_id`, `previous`, `artifact_id`, `format`, `manifest_id` | Import a new revision from a complete extended CSV; `previous` is a table ID. |
| `poly_predict` | `job_id`, `f0`, `X` | Get instantaneous and cumulative composition plus residual feed. |
| `poly_export` | `request_id`, `job_id` | Export within the project, without choosing a destination path. |
| `poly_replay` | `job_id` | Request replay from the recorded job. |
| `poly_artifact` | `artifact_id` | Read an artifact through the tool interface. |

`poly_information` uses all accepted draws. If (observations + candidates) × (1 + accepted draws) exceeds 1,000,000, use a smaller grid. Oversized requests fail rather than silently discarding draws. For `poly_result`, check the outer warnings as well as the stored fit. A narrow or collapsed bootstrap interval does not imply exact ratios.

The server handles `poly_engines` and `poly_engine` directly without reading or writing the project. Their run IDs identify responses, not stored analyses. For other tools, `tools/call` forwards the full `poly_*` name and validated arguments to
`service.call(project, name, args)`. Both paths return the same
`{"run_id": ..., "warnings": [...], "result": {...}}` envelope. On success, read
`structuredContent` or parse the equivalent single JSON text block, not both. Check
`isError` first: tool errors have only a JSON text block containing
`{"error":{"code": ..., "message": ..., "fields": [...], "retryable": ...}}`.
`domain.Problem.detail` is client-visible. Unexpected exceptions and invalid service
responses produce generic errors, not exception strings or raw results.

For resource clients, use `resources/templates/list` and `resources/read` with
`polymer://artifacts/{artifact_id}`. The server does not enumerate project contents.
It accepts a single ID in the SDK-parsed URI, with no query or fragment, and calls
`service.resource(project, artifact_id)` for `text/plain` content. Resource errors are
MCP errors; service problems carry their detail in `error.data`. The 4 MiB UTF-8 limit
applies to resource text or, for `poly_artifact`, the compact JSON envelope before the
text fallback is duplicated. Oversize content is rejected, not truncated. The service
must also bound storage reads; the transport checks content after the service returns.

## Hermes integration

Use the [source quickstart](../README.md) to create a project. Merge **one** example into the `mcp_servers` mapping of your chosen [Hermes configuration](https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp). Replace the example paths with absolute paths. Avoid shell aliases and activation scripts. Use a separate profile and a disposable synthetic project first. Anyone with access to this connection can read and write this project; do not connect a private project to an unapproved client or model.

Linux or macOS:

```yaml
mcp_servers:
  polymer:
    command: '/opt/research/PolymerMCP/.venv/bin/polymermcp'
    args: ['serve', '--project', '/opt/research/polymer-example']
    sampling:
      enabled: false
```

Windows:

```yaml
mcp_servers:
  polymer:
    command: 'C:/Projects/PolymerMCP/.venv/Scripts/polymermcp.exe'
    args: ['serve', '--project', 'C:/Projects/polymer-example']
    sampling:
      enabled: false
```

Run `hermes mcp test polymer` from the chosen profile. Restart the connection and check the discovered tools. Call `poly_instant` with `{"f1":0.4,"r1":2,"r2":0.5}` and check `result.F1` against 4/7. Hermes may prefix tool names. After upgrading, reconnect and refresh discovery. For a managed install see [stable launch arguments](updater.md); do not select a version directory.

For a fit, stage CSV text, ingest with the returned IDs, then submit `poly_fit` and poll `poly_job`. Fetch `poly_result` only after success. Use unique request IDs for new writes. A retry must keep its original request ID and payload. See the [installed stdio flow](../tests/test_stdio_flow.py) and the [schema snapshot](../schemas/tools.json). `tests/test_server.py` separately tests transport edge cases against a controlled service.
