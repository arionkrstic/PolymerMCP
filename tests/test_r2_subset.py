"""Synthetic, offline PolyOmics intake and grouping checks."""

import hashlib
import json
import sys

import pytest

from polymermcp import screen
from polymermcp.domain import Problem
from polymermcp.engine_polyomics import example, run


def _payload(text: str, revision: str = "v1") -> dict:
    return {
        "subset_text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "revision": revision,
    }


def _row(i: int) -> dict:
    return {
        "record_id": f"r{i}",
        "material_id": f"m{i}",
        "conditions_id": "sim1",
        "tg_K": 300 + i,
        "source": {"id": f"s{i}", "kind": "simulated", "revision": "v1", "evidence_id": "sim"},
        "family_id": f"f{i}",
        "repeat_smiles": "*N" + "C" * i + "*",
        "mn_g_mol": 12000,
        "dispersity": 1.5,
    }


def _catalog(i: int) -> dict:
    row = _row(i)
    for key in ("family_id", "repeat_smiles", "mn_g_mol", "dispersity"):
        del row[key]
    return row | {
        "architecture": "linear_statistical",
        "stereo": "unknown",
        "units": [
            {"psmiles": "*CC*", "mole_fraction": 0.75},
            {"psmiles": "*CO*", "mole_fraction": 0.25},
        ],
    }


def _pin(rows: list[dict]) -> dict:
    for row in rows:
        source = row["source"]
        same = [r for r in rows if r["source"]["id"] == source["id"]]
        source["sha256"] = screen.source_sha256(same)
    return _payload(json.dumps(rows, indent=2).replace("\n", "\r\n") + "\r\n")


def _reject(payload: object, code: str) -> None:
    with pytest.raises(Problem) as exc:
        run(payload)
    assert exc.value.detail["code"] == code
    assert exc.value.detail["retryable"] is False
    assert exc.value.detail["fields"]
    json.dumps(exc.value.detail, allow_nan=False)


def test_documented_example_is_fresh_pinned_and_does_not_train(monkeypatch):
    monkeypatch.setattr(screen, "train", lambda *a, **kw: pytest.fail("unexpected training"))
    payload = example()
    before = payload.copy()
    report = run(payload)
    assert report["synthetic_fixture"] is True
    assert report["evidence"] == "simulated"
    assert report["endpoint"] == "tg_K"
    assert report["tg_range_K"] == {"min": 300, "max": 330}
    assert report["screen_ready"] is True
    assert report["independent_groups"] == 4
    assert report["sha256"] == hashlib.sha256(payload["subset_text"].encode()).hexdigest()
    assert payload == before
    payload.clear()
    assert example() == before
    assert run(example()) == report
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_fixture_label_is_not_inferred_from_revision_or_manifest():
    demo = example()
    changed = _payload(demo["subset_text"] + "\n", demo["revision"])
    assert not run(changed)["synthetic_fixture"]


def test_exact_bytes_and_both_levels_of_pins():
    payload = _pin([_row(2), _row(1)])
    text = payload["subset_text"]
    report = run(payload)
    assert report["sha256"] == payload["sha256"]
    assert report["revision"] == "v1"
    assert report["synthetic_fixture"] is False
    assert report["evidence"] == "simulated"
    assert report["tg_range_K"] == {"min": 301, "max": 302}
    _reject(payload | {"subset_text": text.replace("\r\n", "\n")}, "pin_mismatch")
    _reject(payload | {"subset_text": text.replace('"sim"', '"new"')}, "pin_mismatch")
    _reject(payload | {"revision": "v2"}, "pin_mismatch")
    rows = json.loads(text)
    rows[0]["tg_K"] = 450
    _reject(_payload(json.dumps(rows)), "pin_mismatch")
    del rows[0]["source"]["sha256"]
    _reject(_payload(json.dumps(rows)), "invalid_rows")


def test_transitive_groups_and_canonical_repeats_match_screen_split():
    rows = [_row(i) for i in range(1, 10)]
    rows[1]["source"]["id"] = "s1"
    rows[2]["material_id"] = "m2"
    rows[2]["related_families"] = ["f4"]
    rows[3]["group_id"] = rows[4]["group_id"] = "batch"
    rows[5]["repeat_smiles"] = "*CCCCCN*"  # reverse of r5
    rows[6]["group_id"] = "s1"  # different namespace
    report = run(_pin(rows[::-1]))
    samples, _ = screen._validate(rows)
    folds = screen._split(samples, [screen._describe(r) for r in samples], seed=1)
    assert report["independent_groups"] == sum(map(len, folds.values())) == 4
    assert report["screen_compatible"] and report["screen_ready"]
    assert report["records"] == 9
    assert report["distinct_sources"] == 8
    assert report["distinct_structures"] == 8
    assert report["duplicate_rows"] == 1
    assert report["composition"]["explicit_rows"] == 0
    assert "repeated_structures" in report["warnings"]
    rows[6]["related_families"] = rows[7]["related_families"] = ["common"]
    report = run(_pin(rows))
    assert report["independent_groups"] == 3
    assert report["screen_compatible"] and not report["screen_ready"]
    assert "insufficient_groups" in report["warnings"]


def test_catalog_preserves_order_fractions_stereo_and_never_enters_screen(monkeypatch):
    monkeypatch.setattr(screen, "_describe", lambda *a: pytest.fail("projected a catalog row"))
    rows = [_catalog(i) for i in range(6)]
    rows[1]["units"].reverse()
    rows[2]["units"][0]["mole_fraction"] = rows[2]["units"][1]["mole_fraction"] = 0.5
    rows[3]["stereo"] = "atactic"
    rows[4]["units"][1]["psmiles"] = "*OC*"  # equivalent to r0
    rows[4]["conditions_id"] = "sim2"
    rows[5].update(architecture="linear_homo", units=[{"psmiles": "*CC*", "mole_fraction": 1}])
    report = run(_pin(rows))
    assert not report["screen_compatible"] and not report["screen_ready"]
    assert report["independent_groups"] is None
    assert report["distinct_structures"] == 5
    assert report["distinct_repeat_units"] == 2
    assert report["distinct_conditions"] == 2
    assert "mixed_catalog_conditions" in report["warnings"]
    assert report["duplicate_rows"] == 1
    assert report["composition"] == {"explicit_rows": 6, "linear_homo": 1, "linear_statistical": 5}
    assert "catalog_only" in report["warnings"]
    assert "psmiles" not in json.dumps(report)


def test_grouping_import_failure_is_closed_after_validation(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.cluster.hierarchy", None)
    _reject(example() | {"sha256": "0" * 64}, "pin_mismatch")
    _reject(example(), "unavailable")
    assert not run(_pin([_catalog(1)]))["screen_ready"]


def test_warnings_are_aggregated_not_per_record():
    rows = [_row(1) | {"record_id": f"r{i}"} for i in range(100)]
    report = run(_pin(rows))
    assert report["duplicate_rows"] == 99
    assert report["independent_groups"] == 1
    assert sorted(report["warnings"]) == ["insufficient_groups", "repeated_structures"]


@pytest.mark.parametrize(
    "change, code",
    [
        ({"record_id": "r1"}, "invalid_records"),
        ({"conditions_id": "other"}, "mixed_domain"),
        ({"group_id": "../bad"}, "invalid_rows"),
        ({"related_families": [False]}, "invalid_rows"),
        ({"tg_degC": 30}, "invalid_rows"),
        ({"tg_K": True}, "invalid_rows"),
        ({"tg_K": 5001}, "invalid_rows"),
        ({"repeat_smiles": "CC"}, "invalid_rows"),
        ({"repeat_smiles": "CCC"}, "unsupported_repeat"),
    ],
)
def test_invalid_grouping_endpoint_or_structure(change, code):
    _reject(_pin([_row(1), _row(2) | change]), code)


def test_reject_mixed_forms_invalid_shares_and_provenance():
    _reject(_pin([_row(1), _catalog(2)]), "invalid_rows")
    catalog = _catalog(1)
    catalog["units"][0]["mole_fraction"] = 75
    _reject(_pin([catalog]), "invalid_fraction")
    rows = [_row(1), _row(2)]
    rows[1]["source"].update(id="s1", evidence_id="another")
    _reject(_pin(rows), "source_conflict")
    for kind in ("authorized", "synthetic", "measured", None):
        rows[1]["source"]["kind"] = kind
        _reject(_pin(rows), "invalid_evidence")


@pytest.mark.parametrize("revision", ["", "main", "MaStEr", "HEAD", "latest", "../v1", 1])
def test_fixed_revision_required_even_when_manifest_matches(revision):
    row = _row(1)
    row["source"]["revision"] = revision
    _reject(_pin([row]) | {"revision": revision}, "invalid_revision")


def test_strict_envelope_and_bounded_utf8_json():
    payload = _pin([_row(1)])
    for invalid in (None, [], {}, payload | {"path": "file.json"}, {"subset_text": "[]"}):
        _reject(invalid, "invalid_input")
    for bad in (b"[]", None, [], "\ud800"):
        _reject(payload | {"subset_text": bad}, "invalid_input")
    for bad in (None, True, "A" * 64, "0" * 63):
        _reject(payload | {"sha256": bad}, "invalid_pin")
    for text in ('[{"x":1,"x":2}]', '[{"x":1e999}]', "file.json", "https://example.invalid"):
        _reject(_payload(text), "invalid_input")
    _reject(_payload("[]"), "invalid_batch")
    _reject(_payload("[" + ",".join(["{}"] * 10_001) + "]"), "invalid_batch")
    _reject(_payload("é" * (2 * 1024**2 + 1)), "too_large")
