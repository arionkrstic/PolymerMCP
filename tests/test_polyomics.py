"""Synthetic local interchange only; no upstream dataset or network required."""

import hashlib
import json

import pytest

from polymermcp import screen
from polymermcp.domain import Problem
from polymermcp.ingestion import MAX_BYTES
from polymermcp.polyomics import read_subset


def sample(i=1):
    return {
        "record_id": f"r{i}",
        "material_id": f"m{i}",
        "conditions_id": "sim1",
        "tg_K": 310 + i,
        "source": {
            "id": f"s{i}",
            "kind": "simulated",
            "revision": "v1",
            "evidence_id": "recipe_7",
        },
    }


def training(i=1):
    return sample(i) | {
        "family_id": f"f{i}",
        "repeat_smiles": "*N" + "C" * i + "*",
        "mn_g_mol": 12000,
        "dispersity": 1.5,
    }


def composition(i=1):
    return sample(i) | {
        "architecture": "linear_statistical",
        "stereo": "unknown",
        "units": [
            {"psmiles": "*CC*", "mole_fraction": 0.75},
            {"psmiles": "*CC(C)*", "mole_fraction": 0.25},
        ],
    }


def encode(rows):
    for row in rows:
        source = row["source"]
        subset = [r for r in rows if r["source"]["id"] == source["id"]]
        source["sha256"] = screen.source_sha256(subset)
    return json.dumps(rows).encode()


def read(raw, revision="v1"):
    return read_subset(raw, revision=revision, sha256=hashlib.sha256(raw).hexdigest())


def test_screen_interchange_keeps_pins_and_simulated_evidence_through_fit():
    rows = [training(i) for i in (4, 2, 1, 3)]
    raw = encode(rows)
    result = read(raw)
    assert result == {
        "revision": "v1",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "evidence": "simulated",
        "screen_compatible": True,
        "records": rows,
    }
    assert type(result["records"][0]["mn_g_mol"]) is int
    report = screen.train(result["records"]).report
    assert report["sources"] == {r["source"]["id"]: r["source"] for r in rows}


def test_ordered_compositions_are_not_training_rows():
    rows = [composition(2), composition(1)]
    rows[1]["source"]["id"] = rows[0]["source"]["id"]
    rows[1]["units"].reverse()
    result = read(encode(rows))
    assert result["evidence"] == "simulated"
    assert result["records"] == rows
    assert not result["screen_compatible"]
    with pytest.raises(Problem) as error:
        screen.train(result["records"])
    assert error.value.detail["code"] == "invalid_rows"


@pytest.mark.parametrize("factory", [training, composition])
def test_exact_bytes_revision_and_each_source_pin_are_independent(factory):
    rows = [factory(1), factory(2)]
    raw = encode(rows)
    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(Problem):
        read_subset(raw + b" ", revision="v1", sha256=digest)
    with pytest.raises(Problem):
        read_subset(raw, revision="v1", sha256=digest.upper())
    with pytest.raises(Problem):
        read(raw, revision="v2")
    rows[1]["source"]["revision"] = "v2"
    with pytest.raises(Problem):
        read(encode(rows))
    rows[1]["source"]["revision"] = "v1"
    rows[1]["tg_K"] += 1
    with pytest.raises(Problem) as error:
        read(json.dumps(rows).encode())
    assert error.value.detail["code"] == "pin_mismatch"


def test_manifest_only_edit_is_bound_by_the_intake_pin():
    raw = encode([training()])
    edited = raw.replace(b"recipe_7", b"recipe_8")
    with pytest.raises(Problem) as error:
        read_subset(edited, revision="v1", sha256=hashlib.sha256(raw).hexdigest())
    assert error.value.detail["code"] == "pin_mismatch"


@pytest.mark.parametrize("revision", ["", "latest", "HEAD", "main", "bad revision"])
def test_invalid_revision_even_when_manifest_matches(revision):
    row = composition()
    row["source"]["revision"] = revision
    with pytest.raises(Problem):
        read(encode([row]), revision=revision)


@pytest.mark.parametrize("factory", [training, composition])
@pytest.mark.parametrize("kind", ["authorized", "measured", "synthetic", None])
def test_never_infer_or_upgrade_evidence(factory, kind):
    rows = [factory()]
    if kind is None:
        del rows[0]["source"]["kind"]
    else:
        rows[0]["source"]["kind"] = kind
    with pytest.raises(Problem):
        read(encode(rows))


@pytest.mark.parametrize("factory", [training, composition])
def test_conflicting_manifests_and_duplicate_records(factory):
    rows = [factory(1), factory(2)]
    rows[1]["source"].update(id="s1", evidence_id="other")
    with pytest.raises(Problem):
        read(encode(rows))
    with pytest.raises(Problem):
        read(encode([factory(), factory()]))


@pytest.mark.parametrize("share", [True, "0.75", 75, -0.1, 0.7, 1, 0])
def test_no_fraction_coercion_or_normalization(share):
    row = composition()
    row["units"][0]["mole_fraction"] = share
    with pytest.raises(Problem):
        read(encode([row]))


@pytest.mark.parametrize(
    "rows",
    [
        [training(), composition(2)],
        [composition(), training(2)],
        [training() | {"repeat_smiles": "CC"}],
        [composition() | {"architecture": "blend"}],
        [composition() | {"units": []}],
        [composition() | {"tg_K": True}],
        [composition() | {"tg_K": 0}],
        [composition() | {"tg_degC": 30}],
        [training() | {"units": "degC"}],
    ],
)
def test_reject_unsupported_shapes_and_units(rows):
    with pytest.raises(Problem):
        read(encode(rows))


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"{}",
        b"[null]",
        b'[{"source":{},"source":{}}]',
        b'[{"tg_K":1e999}]',
        b"\xff",
        b" " * (MAX_BYTES + 1),
    ],
)
def test_bounded_strict_json(raw):
    with pytest.raises(Problem):
        read(raw)


@pytest.mark.parametrize("location", ["https://example.invalid/data", "data.json"])
def test_no_url_or_path_resolution(location):
    with pytest.raises(Problem):
        read_subset(location, revision="v1", sha256="0" * 64)
