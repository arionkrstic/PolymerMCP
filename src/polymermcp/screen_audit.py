"""Retrospective, held-out audit of the local Tg screen. See docs/calibration.md."""

from collections import Counter, defaultdict
from itertools import batched
from statistics import fmean, median

from . import screen
from .domain import Problem
from .identity import register

_QUERY = ("material_id", "conditions_id", "repeat_smiles", "mn_g_mol", "dispersity")
_FOLDS = {"train", "tune", "calibrate", "test"}


def _bound(rows: list[dict]) -> None:
    # Leave pin, evidence, chemistry and scalar validation to screen.train. Bound the
    # two variable-length arrays before invoking its validator or computing descriptors.
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise Problem("invalid_batch", "Supply 1 to 1000 local Tg rows", ["rows"])
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("source"), dict):
            raise Problem("invalid_rows", "Expected pinned Tg row objects", ["rows"])
        related = row.get("related_families", [])
        if not isinstance(related, list) or len(related) > 64:
            raise Problem("invalid_batch", "Supply at most 64 related families per row", ["rows"])
        for key in ("mn_g_mol", "dispersity", "tg_K"):
            if type(row.get(key)) not in (int, float):
                raise Problem("invalid_rows", "Expected JSON numbers", [key])


def _verify_split(index: dict[str, dict], splits: dict[str, list[str]]) -> None:
    """Check actual fit membership independently of the splitter and its counts."""
    invalid = Problem("invalid_split", "Expected four exhaustive, independent folds", ["splits"])
    if set(splits) != _FOLDS or not all(splits.values()):
        raise invalid
    seen: set[str] = set()
    owners: dict[tuple[str, str], str] = {}
    for fold, ids in splits.items():
        for record_id in ids:
            if record_id in seen or record_id not in index:
                raise invalid
            seen.add(record_id)
            row = index[record_id]
            unit = {"psmiles": row["repeat_smiles"], "mole_fraction": 1}
            canonical = register("linear_homo", [unit], "unknown")["normalized_units"][0]
            keys = [
                ("repeat", canonical),
                ("source", row["source"]["id"]),
                ("material", row["material_id"]),
                ("family", row["family_id"]),
            ]
            keys.extend(("family", f) for f in row.get("related_families", []))
            if row.get("group_id") is not None:
                keys.append(("group", row["group_id"]))
            # No edge may cross folds, so neither can a transitive chain of edges.
            if any(owners.setdefault(key, fold) != fold for key in keys):
                raise invalid
    if seen != index.keys():
        raise invalid


type _Scored = tuple[dict, dict]  # Validated sample and its actual screen.predict response.


def _summary(pairs: list[_Scored], center: float) -> dict:
    issued = [(r, p) for r, p in pairs if p["status"] == "ok"]
    reasons = Counter(p["reason"] for _, p in pairs if p["status"] == "abstain")
    n = len(issued)
    covered = sum(p["lower90"] <= r["tg_K"] <= p["upper90"] for r, p in issued)
    return {
        "total": len(pairs),
        "n": n,
        "abstained": reasons.total(),
        "abstentions": dict(reasons),
        "mae_K": fmean(abs(p["estimate"] - r["tg_K"]) for r, p in issued) if n else None,
        "median_mae_K": fmean(abs(center - r["tg_K"]) for r, _ in issued) if n else None,
        "median_all_mae_K": fmean(abs(center - r["tg_K"]) for r, _ in pairs),
        "covered90": covered,
        "coverage90": covered / n if n else None,
        "mean_width_K": fmean(p["upper90"] - p["lower90"] for _, p in issued) if n else None,
    }


def evaluate(rows: list[dict], *, seed: int = 1) -> dict:
    """Audit one pinned Tg cohort using the screen's train/tune/calibrate/test split."""
    _bound(rows)
    model = screen.train(rows, seed=seed)
    report = model.report
    splits = report["splits"]
    index = {row["record_id"]: row for row in rows}
    _verify_split(index, splits)
    center = float(median(index[key]["tg_K"] for key in splits["train"]))

    # The pipeline's diagnostic baselines include unsupported rows. Replay the public
    # query path instead, preserving abstentions and matching by record, not material.
    pairs: list[_Scored] = []
    families: dict[str, list[_Scored]] = defaultdict(list)
    sources: dict[str, list[_Scored]] = defaultdict(list)
    for ids in batched(splits["test"], 200):
        samples = [index[key] for key in ids]
        queries = [{k: row[k] for k in _QUERY} for row in samples]
        predictions = screen.predict(model, queries)
        for row, prediction in zip(samples, predictions, strict=True):
            pair = row, prediction
            pairs.append(pair)
            families[row["family_id"]].append(pair)
            sources[row["source"]["id"]].append(pair)

    return {
        "endpoint": "tg_K",
        "unit": "K",
        "evidence": "offline_audit",
        "source_evidence": rows[0]["source"]["kind"],
        "limits": [
            "Independence is checked only for declared links and canonical repeats.",
            "Coverage is empirical on issued test rows, not a guarantee under shift.",
            "Synthetic checks do not establish predictive or experimental accuracy.",
        ],
        "seed": seed,
        "versions": report["versions"],
        "conditions_id": report["conditions_id"],
        "sources": report["sources"],
        "splits": splits,
        "split_independent": True,
        "group_counts": report["group_counts"],
        "elements": report["elements"],
        "features": report["features"],
        "selected": report["selected"],
        "calibration": report["calibration"],
        "train_median_K": center,
        "test": _summary(pairs, center),
        "by_family": {key: _summary(group, center) for key, group in families.items()},
        "by_source": {key: _summary(group, center) for key, group in sources.items()},
    }
