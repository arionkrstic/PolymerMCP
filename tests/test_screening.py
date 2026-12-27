"""Synthetic, local examples through the public bytes-to-report API."""

import hashlib
import json

import pytest

from polymermcp import __version__, screen
from polymermcp.domain import Problem
from polymermcp.ingestion import MAX_BYTES
from polymermcp.screening import screen_local


def synthetic(n):
    rows = []
    for i in range(n):
        row = {
            "record_id": f"r{i}",
            "material_id": f"m{i}",
            "family_id": f"f{i}",
            "conditions_id": "sim",
            "repeat_smiles": "*N" + "C" * (i + 1) + "*",
            "mn_g_mol": 10000,
            "dispersity": 1.5,
            "tg_K": 300,
        }
        row["source"] = {
            "id": f"s{i}",
            "kind": "simulated",
            "revision": "v1",
            "evidence_id": "constant_300K",
            "sha256": screen.source_sha256([row]),
        }
        rows.append(row)
    return rows


def test_screen_local_real_fit_and_replay_evidence():
    rows = synthetic(48)
    candidate = {
        "material_id": "candidate",
        "conditions_id": "sim",
        "repeat_smiles": "*N" + "C" * 20 + "*",
        "mn_g_mol": 10000,
        "dispersity": 1.5,
    }
    training = json.dumps(rows, indent=2).encode()
    queries = json.dumps([candidate, candidate | {"material_id": "other", "mn_g_mol": 5}]).encode()
    result = screen_local(training, queries, seed=7)

    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["input_sha256"] == {
        "training": hashlib.sha256(training).hexdigest(),
        "queries": hashlib.sha256(queries).hexdigest(),
    }
    assert result["evidence"] == "predicted"
    assert result["source_evidence"] == "simulated"
    report = result["report"]
    assert report["seed"] == 7
    assert report["sources"] == {row["source"]["id"]: row["source"] for row in rows}
    assert result["software"] == {"polymermcp": __version__, **report["versions"]}
    assert report["baselines"][report["selected"]]["tune"]["mae_K"] == 0
    assert report["test"]["coverage90"] == 1
    assert report["calibration"]["radius_K"] == 0
    assert result["predictions"] == [
        {
            "material_id": "candidate",
            "status": "ok",
            "unit": "K",
            "estimate": 300,
            "lower90": 300,
            "upper90": 300,
        },
        {"material_id": "other", "status": "abstain", "reason": "outside_training_domain"},
    ]


def test_inclusive_limits_and_insufficient_calibration():
    rows = synthetic(4)
    training = json.dumps(rows).encode().ljust(MAX_BYTES)
    fields = ("material_id", "conditions_id", "repeat_smiles", "mn_g_mol", "dispersity")
    queries = [{k: row[k] for k in fields} for row in rows]
    result = screen_local(training, json.dumps(queries * 50).encode())
    assert result["report"]["seed"] == 1
    assert len(result["predictions"]) == 200
    assert all(p["status"] == "abstain" and "estimate" not in p for p in result["predictions"])
    assert any(p["reason"] == "insufficient_calibration" for p in result["predictions"])


def test_pins_and_seed_are_checked_by_train():
    rows = synthetic(4)
    rows[0]["tg_K"] += 1
    training = json.dumps(rows).encode()
    with pytest.raises(Problem) as exc:
        screen_local(training, b"[{}]")
    assert exc.value.detail["code"] == "pin_mismatch"
    with pytest.raises(Problem) as exc:
        screen_local(training, b"[{}]", seed=True)
    assert exc.value.detail["code"] == "invalid_seed"


@pytest.mark.parametrize(
    "raw",
    [
        b"\x80\x04].",  # pickled empty list, not JSON
        b"\xff",
        "[{}]".encode("utf-16"),
        b"{}",
        b"[null]",
        b"[{}] trailing",
        b'[{"source":{"id":"one","\\u0069d":"two"}}]',
        b'[{"x":NaN}]',
        b'[{"x":Infinity}]',
        b'[{"x":-Infinity}]',
        b'[{"x":1e999}]',
        b"[" * 2000 + b"]" * 2000,
    ],
)
def test_strict_json_before_fitting(raw):
    for training, queries in [(raw, b"[{}]"), (b"[{}]", raw)]:
        with pytest.raises(Problem) as exc:
            screen_local(training, queries)
        assert exc.value.detail["code"] == "invalid_input"


def test_input_limits_before_fitting():
    oversized = b"[{}]".ljust(MAX_BYTES + 1)
    for training, queries in [(oversized, b"[{}]"), (b"[{}]", oversized)]:
        with pytest.raises(Problem) as exc:
            screen_local(training, queries)
        assert exc.value.detail["code"] == "too_large"
    for training, queries in [
        (b"[]", b"[{}]"),
        (b"[{}]", b"[]"),
        (b"[" + b"{}," * 10_000 + b"{}]", b"[{}]"),
        (b"[{}]", b"[" + b"{}," * 200 + b"{}]"),
    ]:
        with pytest.raises(Problem) as exc:
            screen_local(training, queries)
        assert exc.value.detail["code"] == "invalid_batch"
