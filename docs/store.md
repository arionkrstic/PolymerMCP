# Local project store

`polymermcp.store` uses a project directory containing `catalog.sqlite3`. JSON runs,
request IDs and byte artifacts live in the same SQLite database. No server, absolute
paths in the catalog, external blob directory or long-lived connection is required.
Use operator-supplied paths on a local filesystem with SQLite locking.

```python
from pathlib import Path
from polymermcp import store

p = store.Project(Path("trial"), create=True)
source = p.stage(b"synthetic observations")
table = p.put("table", {"units": "molar fraction"}, parents=[source], evidence="synthetic")
fit = p.put("fit", {"method": "example", "seed": 7}, parents=[table], request_id="fit_1")
assert p.get(fit)["parents"] == [table]
assert p.read(source) == b"synthetic observations"
p.backup(Path("snapshot"))
store.restore(Path("snapshot"), Path("recovered"))
assert store.Project(Path("recovered")).get(fit) == p.get(fit)
```

## Interface

- `Project(root: Path, create=False)` opens an existing project or raises `FileNotFoundError`
  if absent. `create=True` also allows creating a missing directory/catalog, not resetting
  an existing one. `p.root` is the resolved directory. Opening migrates supported older
  catalogs in one transaction. SQLite `user_version` 1 contains project identity and
  artifacts; 2 adds runs, a unique request key and a kind index. Unknown versions fail.
- `p.stage(raw: bytes) -> str` stores exact bytes, including empty input. Staging identical
  bytes in the same project returns the same `art_…` ID and verifies the existing bytes.
  `p.read(artifact_id: str) -> bytes` recomputes the digest before returning. IDs are
  project-scoped, not file paths. Artifacts are not parsed. Each call takes the full
  payload in memory and is subject to the local SQLite BLOB size limit.
- `p.put(kind: str, data: dict, *, parents=(), evidence="derived", request_id=None) -> str`
  appends a run. `kind` and `evidence` are nonblank labels. `data` must be a UTF-8 JSON
  object with string keys, lists, objects and finite JSON scalars; no implicit conversion
  of tuples, bytes or numeric keys. `parents` is an ordered sequence of existing local
  run or artifact IDs. IDs inside `data` are plain strings, **not** checked references;
  include inputs in `parents` to establish lineage.
- `p.get(id: str) -> dict` returns `id`, `kind`, `data`, `parents` (a list), `evidence` and
  `metadata`. `p.list(kind: str, limit=100, offset=0) -> list[dict]` returns the same full
  records for an exact kind, newest insertion first, with nonnegative integer paging.
  Pages are separate snapshots. Returned objects are detached; mutating them cannot edit
  the catalog. Reads verify each returned record, not its entire ancestry.
- `p.backup(destination: Path) -> None` and `store.restore(source: Path, destination: Path)
  -> None` use **directories**. Both raise `FileExistsError` for any existing destination,
  even an empty directory. Open the restored project with `Project(destination)`.

Each operation has its own transaction. Writers take a SQLite write reservation before
checking requests or parents. A request ID (`[A-Za-z0-9_-]{1,96}`) is unique across kinds
in the project. Retrying the same kind, canonical data, ordered parents and evidence
returns the original ID and metadata. Changing any of them gives `request_conflict`.
Omitting the key creates a distinct event each time. A failed put consumes no key;
a separately staged artifact remains available. There is no update or delete API.

Validation, missing IDs, conflicts, detected corruption and SQLite failures raise
`domain.Problem` (see `detail["code"]` and `detail["retryable"]`). Filesystem failures
can raise `OSError` subclasses. Never repair a digest failure by overwriting a record.

## Provenance and integrity

`run_` IDs contain the SHA-256 of the entire stored JSON document, excluding the ID
itself. Canonical encoding here means Python `json.dumps` with sorted keys, compact
separators, `ensure_ascii=False`, `allow_nan=False`, encoded as UTF-8. The metadata records
`project_id`, unique `event_id`, `request_id`, UTC `created_at`, PolymerMCP `version`,
`schema_version`, `environment` (Python, platform, SQLite), and `actor` (`local`, a role,
not a username or authenticated identity). No host, profile or environment-variable dump
is collected. `data_sha256` covers just the canonical data. `artifacts` maps direct byte
parents to raw SHA-256 hex digests. Artifact IDs are `art_` plus the SHA-256 of the ASCII
string `project_id:raw_digest_hex`.

For scientific replay, follow run parents with `get` and byte parents with `read`.
Supply the evidence class explicitly and record method/backend versions, units, ordered
inputs, uncertainties, assumptions, seeds and parameters as applicable in `data`. The
store preserves these claims; it does not infer a protocol or validate scientific results.

## Snapshots

Backup uses SQLite's online backup API, checks database integrity, digests and parent
links, and writes `catalog.sqlite3` and `catalog.sha256`. Keep both files unchanged.
Restore checks the whole-file checksum on a private copy before opening, migrating and
verifying it. Only the catalog is published into the restored directory. Restoration
preserves the project identity, IDs and request history; it is not a new independent
namespace. Unrelated files in the project directory are not backed up.

Verification runs in a temporary sibling directory. Publication reserves a new directory
and moves the catalog last. A process or power interruption can leave temporary files or
an incomplete destination; use a fresh destination for a retry. Checksums detect accidental
corruption, not malicious replacement of a database and its checksum. Use trusted local
projects and backups; this is not encryption, access control or a signed audit log.
