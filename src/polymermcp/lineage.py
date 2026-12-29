"""Bounded ancestry of one run in a committed, read-only project snapshot."""

import re
import sqlite3
from collections import deque
from graphlib import CycleError, TopologicalSorter
from os.path import samestat
from pathlib import Path
from stat import S_ISREG

from . import store
from .audit import _Snapshot
from .domain import Problem

_MAX_NODES = 256
_MAX_LINKS = 4096
_RUN = re.compile(r"run_[0-9a-f]{64}")
_PARENT = re.compile(r"(?:run|art)_[0-9a-f]{64}")
_KINDS = {"source", "table", "fit_request", "analysis", "report", "cancel", "material", "fit"}
_EVIDENCE = {"synthetic", "simulated", "measured", "derived"}
_RECOVERY = {
    "not_found": "Check the run ID and selected project or restore a backup containing the input.",
    "corrupt": "Stop using this chain. Audit the project and restore a verified backup separately.",
    "node_limit": "Increase max_nodes up to 256 or trace an earlier run separately.",
    "link_limit": "Trace smaller branches separately or use a full project audit for integrity.",
}


def _node(project: store.Project, identifier: str, links_left: int) -> dict:
    if identifier.startswith("art_"):
        # Project.read verifies the bytes against this project-scoped artifact ID.
        size = len(project.read(identifier))
        return {
            "id": identifier,
            "kind": "artifact",
            "evidence": None,
            "parents": [],
            "size_bytes": size,
        }

    record = project.get(identifier)
    parents = record["parents"]
    kind, evidence = record["kind"], record["evidence"]
    if (
        record["id"] != identifier
        or not isinstance(record["data"], dict)
        or not isinstance(parents, list)
        or not isinstance(kind, str)
        or not kind.strip()
        or not isinstance(evidence, str)
        or not evidence.strip()
    ):
        raise Problem("corrupt", "Invalid run manifest")
    if len(parents) > links_left:
        raise Problem("link_limit", "Too many parent references")
    if any(not isinstance(p, str) or not _PARENT.fullmatch(p) for p in parents):
        raise Problem("corrupt", "Invalid parent identifier")

    # Bind every declaration (even on a second edge to a shared artifact) to the
    # ID verified by read(). Project.get already verified the project and run digests.
    meta = record["metadata"]
    artifacts = meta["artifacts"]
    expected = {p for p in parents if p.startswith("art_")}
    if (
        not isinstance(artifacts, dict)
        or artifacts.keys() != expected
        or any(
            not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or store._artifact_id(meta["project_id"], digest) != parent
            for parent, digest in artifacts.items()
        )
    ):
        raise Problem("corrupt", "Artifact manifest mismatch")
    # Project.put accepts arbitrary labels; do not echo user text into a trace.
    return {
        "id": identifier,
        "kind": kind if kind in _KINDS else "other",
        "evidence": evidence if evidence in _EVIDENCE else "other",
        "parents": parents,
    }


def _issue(code: str, path: list[str]) -> dict:
    return {"code": code, "path": path, "recovery": _RECOVERY[code]}


def _walk(project: store.Project, run_id: str, max_nodes: int) -> dict:
    # Reserve the budget on discovery, not on dequeue. A single shortest path per
    # ID avoids expanding exponentially many paths through a shared ancestor.
    paths = {run_id: [run_id]}
    pending = deque([run_id])
    nodes: dict[str, dict] = {}
    issues: list[dict] = []
    links_left = _MAX_LINKS
    limited = False
    while pending:
        identifier = pending.popleft()
        path = paths[identifier]
        try:
            node = _node(project, identifier, links_left)
        except Problem as exc:
            code = exc.detail["code"]
            if code not in _RECOVERY:
                raise
            issues.append(_issue(code, path))
            continue
        except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
            issues.append(_issue("corrupt", path))
            continue
        nodes[identifier] = {**node, "path": path}
        links_left -= len(node["parents"])
        for parent in node["parents"]:
            if parent in paths:
                continue
            if len(paths) == max_nodes:
                if not limited:
                    issues.append(_issue("node_limit", [*path, parent]))
                    limited = True
                continue
            paths[parent] = [*path, parent]
            pending.append(parent)

    # Retain the original ordered links, but never manufacture a node for an
    # unreadable or over-budget ID. Sort only the verified subset.
    dependencies = {key: [p for p in node["parents"] if p in nodes] for key, node in nodes.items()}
    try:
        ordered = [nodes[key] for key in TopologicalSorter(dependencies).static_order()]
    except CycleError as exc:
        # graphlib reports parent-to-child edges; paths follow the reverse direction.
        cycle = list(reversed(exc.args[1]))
        issues.append(_issue("corrupt", paths[cycle[0]] + cycle[1:]))
        ordered = []
    return {
        "run_id": run_id,
        "status": "incomplete" if issues else "complete",
        "complete": not issues,
        "nodes": ordered,
        "issues": issues,
        "limits": {"max_nodes": max_nodes, "max_links": _MAX_LINKS},
    }


def trace(root: Path, run_id: str, *, max_nodes: int = 128) -> dict:
    """Trace declared parents, dependencies first. Check complete before use."""
    if type(run_id) is not str or not _RUN.fullmatch(run_id):
        raise Problem("invalid_id", "Expected a project run ID", ["run_id"])
    if type(max_nodes) is not int or not 1 <= max_nodes <= _MAX_NODES:
        raise Problem("validation", "Expected max_nodes from 1 through 256", ["max_nodes"])

    # Like audit_project, avoid Project.__init__ (which can migrate a catalog),
    # and bind the public Project accessors to one read-only transaction.
    try:
        path = Path(root).resolve() / store._CATALOG
        original = path.lstat()
        if not S_ISREG(original.st_mode):
            raise Problem("invalid_project", "Catalog must be a project-local file")
        if not original.st_size:
            raise Problem("corrupt", "Empty project catalog")
        with store._connect(path, "ro") as db:
            # Do not create WAL sidecars if the project has no active WAL pair.
            if not all(path.with_name(path.name + s).is_file() for s in ("-wal", "-shm")):
                db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.text_factory = bytes.decode
            db.execute("BEGIN")
            if store._schema(db) != store._SCHEMA:
                raise Problem("unsupported_schema", "Trace requires the current catalog schema")
            graph = _walk(_Snapshot(db), run_id, max_nodes)
            if not samestat(original, path.lstat()):
                raise Problem(
                    "project_changed", "Project changed during trace; retry", retryable=True
                )
            return graph
    except Problem as exc:
        if not isinstance(exc.__cause__, sqlite3.DatabaseError):
            raise
        code = getattr(exc.__cause__, "sqlite_errorcode", 0)
        if code == sqlite3.SQLITE_IOERR_LOCK or code & 0xFF == sqlite3.SQLITE_READONLY:
            raise Problem(
                "store_error", "Cannot obtain a read-only snapshot", retryable=True
            ) from None
        if code & 0xFF in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_ERROR):
            raise Problem("corrupt", "Invalid project catalog or schema") from None
        raise exc from None
    except FileNotFoundError:
        raise Problem("not_found", "Project not found; select an existing project") from None
    except OSError:
        raise Problem("store_error", "Cannot access the project catalog") from None
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
        raise Problem("corrupt", "Invalid catalog record") from None
