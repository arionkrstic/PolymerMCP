"""Local Tg screening from JSON bytes only; the fitted model never leaves memory."""

import hashlib
import json

from . import __version__, screen
from .domain import Problem
from .ingestion import MAX_BYTES, number


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _rows(raw: bytes, name: str, limit: int) -> list[dict]:
    if not isinstance(raw, bytes):
        raise Problem("invalid_input", f"Supply {name} as UTF-8 JSON bytes")
    if len(raw) > MAX_BYTES:
        raise Problem("too_large", f"Supply {name} up to 4 MiB")
    try:
        # Check both nonstandard constants and ordinary JSON numbers that overflow float.
        rows = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=number,
            parse_float=number,
        )
    except (ValueError, RecursionError) as exc:
        raise Problem(
            "invalid_input",
            f"Expected strict UTF-8 JSON for {name} with unique keys and finite numbers",
        ) from exc
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise Problem("invalid_input", f"Expected a JSON array of objects for {name}")
    if not 1 <= len(rows) <= limit:
        raise Problem("invalid_batch", f"Supply 1 to {limit} rows for {name}")
    return rows


def screen_local(training: bytes, queries: bytes, seed: int = 1) -> dict:
    """Fit up to 10,000 pinned Tg samples and screen 1–200 queries in input order.

    Each UTF-8 JSON array is limited to 4 MiB. Digests cover the exact input bytes.
    """
    samples = _rows(training, "training", 10_000)
    candidates = _rows(queries, "queries", 200)
    model = screen.train(samples, seed=seed)
    report = model.report
    return {
        "endpoint": "tg_K",
        "evidence": "predicted",
        # train requires a single source kind and retains every verified manifest.
        "source_evidence": next(iter(report["sources"].values()))["kind"],
        "software": {"polymermcp": __version__, **report["versions"]},
        "input_sha256": {
            "training": hashlib.sha256(training).hexdigest(),
            "queries": hashlib.sha256(queries).hexdigest(),
        },
        "report": report,
        "predictions": screen.predict(model, candidates),
    }
