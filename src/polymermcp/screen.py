"""Local, single-condition glass-transition screening. See docs/screen.md."""

import hashlib
import json
import math
import platform
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
import pydantic
from pydantic import Field, TypeAdapter, ValidationError
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors as rd

from .domain import Identifier, Problem, Record
from .identity import register


class _Source(Record):
    id: Identifier
    kind: Literal["authorized", "simulated"]
    revision: Identifier
    evidence_id: Identifier
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Query(Record):
    material_id: Identifier
    conditions_id: Identifier
    repeat_smiles: str = Field(min_length=3, max_length=512, pattern=r"^[!-~]+$")
    mn_g_mol: float = Field(ge=1, le=1e9)
    dispersity: float = Field(ge=1, le=100)


class _Sample(_Query):
    record_id: Identifier
    source: _Source
    family_id: Identifier
    related_families: list[Identifier] = Field(default_factory=list)
    group_id: Identifier | None = None
    tg_K: float = Field(gt=0, le=5000)


def source_sha256(rows: list[dict]) -> str:
    """Digest the entire supplied subset of ONE source, excluding its manifest."""
    ordered = sorted(rows, key=lambda r: r["record_id"])
    payload = [{k: v for k, v in r.items() if k != "source"} for r in ordered]
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _validate(rows: list[dict]) -> tuple[list[_Sample], dict]:
    try:
        samples = TypeAdapter(list[_Sample]).validate_python(rows, strict=True)
    except ValidationError:
        raise Problem("invalid_rows", "Expected complete, pinned Tg samples") from None
    if not samples or len({r.record_id for r in samples}) != len(samples):
        raise Problem("invalid_records", "Supply nonempty data and unique record IDs")
    if len({(r.conditions_id, r.source.kind) for r in samples}) != 1:
        raise Problem("mixed_domain", "Use a single condition and source kind")

    sources: dict[str, dict] = {}
    subsets: dict[str, list] = {}
    for sample, raw in zip(samples, rows, strict=True):
        source = sample.source
        manifest = source.model_dump()
        if sources.setdefault(source.id, manifest) != manifest:
            raise Problem("source_conflict", "One manifest required per source ID")
        subsets.setdefault(source.id, []).append(raw)
    for sid, subset in subsets.items():
        if source_sha256(subset) != sources[sid]["sha256"]:
            raise Problem("pin_mismatch", "Source subset does not match its pinned digest")
    return sorted(samples, key=lambda r: r.record_id), dict(sorted(sources.items()))


_FEATURES = (
    "mn_g_mol",
    "dispersity",
    "repeat_mass_Da",
    "heavy_atoms",
    "tpsa_A2",
    "rotatable_bonds",
    "rings",
    "aromatic_fraction",
    "fraction_csp3",
)


@dataclass(frozen=True)
class _Descriptor:
    canonical: str
    elements: frozenset[str]
    values: tuple[float, ...]


def _describe(row: _Query) -> _Descriptor:
    invalid = Problem("unsupported_repeat", "Expected a neutral repeat with two terminal * bonds")
    # Check isotope, map and charge syntax before RDKit removes H or treats zero as unset.
    if re.search(r"\[\d|\[[^]]*[:+-]", row.repeat_smiles):
        raise invalid
    # Normalize before descriptor extraction: direct H removal can change diene
    # geometry, splitting equivalent repeats across folds and merging stereoisomers.
    try:
        unit = {"psmiles": row.repeat_smiles, "mole_fraction": 1}
        canonical = register("linear_homo", [unit], "unknown")["normalized_units"][0]
    except Problem:
        raise invalid from None
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise invalid
    atoms = list(mol.GetAtoms())
    elements = frozenset(a.GetSymbol() for a in atoms)
    if (
        not elements <= {"*", "C", "N", "O", "S", "F", "Cl", "Br", "Si", "P"}
        or "C" not in elements
        or any(
            a.GetIsotope() or a.GetAtomMapNum() or a.GetFormalCharge() or a.GetNumRadicalElectrons()
            for a in atoms
        )
    ):
        raise invalid
    # Keep descriptor sums bitwise consistent at domain limits across equivalent SMILES.
    ranks = Chem.CanonicalRankAtoms(mol)
    mol = Chem.RenumberAtoms(mol, sorted(range(len(atoms)), key=ranks.__getitem__))
    heavy = mol.GetNumHeavyAtoms()
    return _Descriptor(
        canonical,
        elements,
        (
            row.mn_g_mol,
            row.dispersity,
            rd.CalcExactMolWt(mol),
            heavy,
            rd.CalcTPSA(mol),
            rd.CalcNumRotatableBonds(mol),
            rd.CalcNumRings(mol),
            sum(a.GetIsAromatic() for a in atoms) / heavy,
            rd.CalcFractionCSP3(mol),
        ),
    )


def _split(
    samples: list[_Sample], descriptors: list[_Descriptor], seed: int
) -> dict[str, list[list[int]]]:
    # Union connected records before assigning any fold. Keys live in separate namespaces.
    parents = list(range(len(samples)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners: dict[tuple[str, str], int] = {}
    for i, row in enumerate(samples):
        keys = [
            ("source", row.source.id),
            ("material", row.material_id),
            ("repeat", descriptors[i].canonical),
            ("family", row.family_id),
        ]
        keys.extend(("family", f) for f in row.related_families)
        if row.group_id:
            keys.append(("group", row.group_id))
        for key in keys:
            parents[root(i)] = root(owners.setdefault(key, i))

    components: dict[int, list[int]] = {}
    for i in range(len(samples)):
        components.setdefault(root(i), []).append(i)
    n = len(components)
    if n < 4:
        raise Problem("insufficient_groups", "Need four independent source/family components")

    # First member is the smallest record ID; neither labels nor source digests seed the split.
    def order(group: list[int]) -> bytes:
        return hashlib.sha256(f"{seed}:{samples[group[0]].record_id}".encode()).digest()

    groups = sorted(components.values(), key=order)
    holdout = max(1, n // 8)
    calibration = n // 4
    return {
        "test": groups[:holdout],
        "tune": groups[holdout : 2 * holdout],
        "calibrate": groups[2 * holdout : 2 * holdout + calibration],
        "train": groups[2 * holdout + calibration :],
    }


@dataclass(frozen=True)
class _Domain:
    condition: str
    elements: frozenset[str]
    low: np.ndarray
    high: np.ndarray

    def supports(self, descriptor: _Descriptor) -> bool:
        values = np.asarray(descriptor.values)
        return descriptor.elements <= self.elements and bool(
            np.all((self.low <= values) & (values <= self.high))
        )


_Predictor = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Model:
    """In-process fit; only report is intended for JSON output."""

    report: dict
    _domain: _Domain
    _point: _Predictor
    _radius: float | None


def _fit(z: np.ndarray, y: np.ndarray, seed: int, versions: dict) -> dict[str, _Predictor]:
    center, intercept = np.median(y), y.mean()
    weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - intercept))
    predictors: dict[str, _Predictor] = {
        "median": lambda a: np.full(len(a), center),
        # Use the same reduction for batches and single queries, even at zero radius.
        "ridge": lambda a: intercept + np.sum(a * weights, axis=1),
    }
    try:
        import sklearn
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
        versions["sklearn"] = None
    else:
        from sklearn.ensemble import RandomForestRegressor

        versions["sklearn"] = sklearn.__version__
        forest = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)
        predictors["random_forest"] = forest.fit(z, y).predict
    return predictors


def _metrics(errors: np.ndarray) -> dict:
    return {
        "n": len(errors),
        "mae_K": float(np.mean(np.abs(errors))) if len(errors) else None,
        "rmse_K": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
    }


def _physical(estimate: float) -> bool:
    return 0 < estimate < math.inf


def _add_up(a: float, b: float) -> float:
    """Round toward +infinity only if the nearest float undershoots the exact sum."""
    total = a + b
    if math.fsum((a, b, -total)) > 0:
        return math.nextafter(total, math.inf)
    return total


def _interval(estimate: float, radius: float) -> tuple[float, float]:
    return -_add_up(-estimate, radius), _add_up(estimate, radius)


def _calibrate(
    groups: list[list[int]], supported: np.ndarray, point: _Predictor, z: np.ndarray, y: np.ndarray
) -> dict:
    # One score per independent component, not per measurement/replicate.
    maxima: dict[int, float] = {}
    eligible = [(g, i) for g, group in enumerate(groups) for i in group if supported[i]]
    if eligible:
        ids = [i for _, i in eligible]
        for (g, i), value in zip(eligible, point(z[ids]), strict=True):
            if not _physical(value):
                continue
            # Round the score outward too: endpoint rounding alone cannot undo cancellation.
            low, high = sorted((float(value), float(y[i])))
            error = _add_up(high, -low)
            maxima[g] = max(maxima.get(g, 0.0), error)
    scores = sorted(maxima.values())
    n = len(scores)
    rank = (9 * (n + 1) + 9) // 10
    return {"n_groups": n, "rank": rank, "radius_K": scores[rank - 1] if rank <= n else None}


def train(rows: list[dict], seed: int = 1) -> Model:
    """Fit baselines on pinned local samples and calibrate only the tune-selected fit."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise Problem("invalid_seed", "Expected an unsigned 32-bit integer")
    samples, sources = _validate(rows)
    descriptors = [_describe(r) for r in samples]
    groups = _split(samples, descriptors, seed)
    folds = {name: [i for group in fold for i in group] for name, fold in groups.items()}
    x = np.array([d.values for d in descriptors])
    y = np.array([r.tg_K for r in samples])
    fit, tune, test = folds["train"], folds["tune"], folds["test"]
    xt = x[fit]
    domain = _Domain(
        samples[0].conditions_id,
        frozenset().union(*(descriptors[i].elements for i in fit)),
        xt.min(axis=0),
        xt.max(axis=0),
    )
    supported = np.array([domain.supports(d) for d in descriptors])
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rdkit": rdBase.rdkitVersion,
        "pydantic": pydantic.__version__,
    }
    # A mean between adjacent floats can round to one endpoint. Center in training
    # offsets so both the population scale and ridge's unpenalized intercept are correct.
    shifted = xt - domain.low
    offset, scale = shifted.mean(axis=0), shifted.std(axis=0)
    mean = domain.low + offset
    scale[domain.low == domain.high] = 1.0

    def transform(values: np.ndarray) -> np.ndarray:
        return ((values - domain.low) - offset) / scale

    z = transform(x)
    predictors = _fit(z[fit], y[fit], seed, versions)
    baselines = {name: {"tune": _metrics(fn(z[tune]) - y[tune])} for name, fn in predictors.items()}
    selected = min(baselines, key=lambda name: baselines[name]["tune"]["mae_K"])
    point = predictors[selected]
    calibration = _calibrate(groups["calibrate"], supported, point, z, y)
    radius = calibration["radius_K"]

    # No test scores until both selection and calibration are frozen.
    estimates = {name: fn(z[test]) for name, fn in predictors.items()}
    for name, values in estimates.items():
        baselines[name]["test"] = _metrics(values - y[test])
    issued = supported[test] & (radius is not None)
    issued &= [_physical(value) for value in estimates[selected]]
    center, observed = estimates[selected][issued], y[test][issued]
    coverage = width = None
    if len(center):
        # Compare the actual inclusive endpoints: subtracting first can round differently.
        lower, upper = np.array([_interval(float(value), radius) for value in center]).T
        coverage = float(np.mean((lower <= observed) & (observed <= upper)))
        width = float(np.mean(upper - lower))
    report = {
        "seed": seed,
        "versions": versions,
        "sources": sources,
        "conditions_id": domain.condition,
        "splits": {name: [samples[i].record_id for i in ids] for name, ids in folds.items()},
        "group_counts": {name: len(fold) for name, fold in groups.items()},
        "elements": sorted(domain.elements),
        "features": {
            name: {
                "mean": float(mean[i]),
                "scale": float(scale[i]),
                "min": float(domain.low[i]),
                "max": float(domain.high[i]),
            }
            for i, name in enumerate(_FEATURES)
        },
        "selected": selected,
        "baselines": baselines,
        "calibration": calibration,
        "test": _metrics(center - observed)
        | {
            "abstained": len(test) - len(center),
            "coverage90": coverage,
            "mean_width_K": width,
        },
    }
    return Model(report, domain, lambda a: point(transform(a)), radius)


_ID = TypeAdapter(Identifier)


def predict(model: Model, rows: list[dict]) -> list[dict]:
    """Return poly_screen result rows, never an uncalibrated point estimate."""
    if not isinstance(model, Model):
        raise Problem("invalid_model", "Use a live model returned by train")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 200:
        raise Problem("invalid_batch", "Supply 1 to 200 queries")
    results = []
    for raw in rows:
        try:
            material_id = _ID.validate_python(raw.get("material_id"), strict=True)
        except (AttributeError, ValidationError):
            raise Problem("invalid_material", "Expected a query with a material ID") from None
        try:
            row = _Query.model_validate(raw)
            descriptor = _describe(row)
        except (ValidationError, Problem):
            reason = "invalid_descriptor"
        else:
            if row.conditions_id != model._domain.condition:
                reason = "condition_mismatch"
            elif not model._domain.supports(descriptor):
                reason = "outside_training_domain"
            elif model._radius is None:
                reason = "insufficient_calibration"
            else:
                estimate = float(model._point(np.array([descriptor.values]))[0])
                if _physical(estimate):
                    lower, upper = _interval(estimate, model._radius)
                    results.append(
                        {
                            "material_id": material_id,
                            "status": "ok",
                            "unit": "K",
                            "estimate": estimate,
                            "lower90": lower,
                            "upper90": upper,
                        }
                    )
                    continue
                reason = "invalid_estimate"
        results.append({"material_id": material_id, "status": "abstain", "reason": reason})
    return results
