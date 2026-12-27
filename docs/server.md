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
`poly_lookup`, `poly_screen`, `poly_simulate` and `poly_suggest` are deferred, not stubs.

New tools require exactly the arguments below. IDs are 1–96 ASCII letters, digits,
underscores or hyphens. Extension results are objects and may contain additional keys.

| Tool | Arguments | Use |
| --- | --- | --- |
| `poly_capabilities` | `{}` | Inspect capabilities; package discovery alone does not establish backend readiness. |
| `poly_stage` | `request_id`, `csv`, `evidence`, `standard` | Send nonempty inline CSV (≤4 MiB UTF-8), `measured`, `synthetic` or `simulated` evidence, and a boolean standard-condition flag. Pass the returned `artifact_id` and `manifest_id` to `poly_ingest` with its format and a new request ID. |
| `poly_result` | `job_id` | Read results after polling `poly_job`. |
| `poly_information` | `job_id`, `grid` | Supply 1–200 objects such as `{"f0":0.4,"X":0.3,"dF":0.02}`. Use molar fractions: `0 ≤ f0 ≤ 1`, `0 < X < 1`, `dF > 0`. |
| `poly_export` | `request_id`, `job_id` | Export within the project, without choosing a destination path. |
| `poly_replay` | `job_id` | Request replay from the recorded job. |
| `poly_artifact` | `artifact_id` | Read an artifact through the tool interface. |

`tools/call` forwards the full `poly_*` name and validated arguments to
`service.call(project, name, args)`. The service supplies the complete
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

Configure a local stdio MCP server in Hermes. Use an operator-controlled launcher that
selects the intended project and invokes `serve` in the correct environment. Example
configuration fragment for a launcher that already binds the project (placeholder only):

```yaml
mcp_servers:
  polymermcp:
    command: '<absolute-path-to-project-bound-launcher>'
    args: []
```

If using the CLI instead, supply its documented stdio arguments as separate `args`
entries. Do not put paths or environment setup into tool calls. Restart the connection,
refresh discovery, and try `poly_capabilities` with `{}`. Hermes may prefix tool names;
use the discovered name. For a tools-only client, use `poly_artifact` instead of a
resource URI. Allow only the tools appropriate for that project.

`tests/test_server.py` uses the SDK client and a subprocess with a controlled synthetic
service. It tests the wire contract, not a deployed CLI, Hermes session or real analysis.
