"""Synthetic production traces only; no engine, files or external data."""

import hashlib
import json

import pytest

from polymermcp.density_analysis import assess_density
from polymermcp.density_trace import parse_trace
from polymermcp.domain import Problem

PROTOCOL = {
    "preset": "density_v1",
    "material_id": "synthetic",
    "protocol_id": "npt",
    "seed": 1,
    "cores": 1,
    "ram_mib": 512,
    "wall_minutes": 10,
}
STATE = {"temperature_k": 300, "pressure_bar": 1}


def trace(chains: int = 4, n: int = 20) -> bytes:
    header = (
        f"density_trace_v1,phase=production,energy_basis=box,chains={chains},"
        f"first_step=100,stride=10,samples={n}\n"
        "step,density[kg/m3],energy[kcal/mol]\n"
    )
    return header.encode() + b"".join(
        f"{100 + 10 * i},1250,{-2 * chains}\n".encode() for i in range(n)
    )


def parse(raw: bytes) -> dict:
    return parse_trace(raw, PROTOCOL, chain_count=4, energy_basis="box")


def test_documented_example_and_raw_identity():
    raw = trace()
    result = parse(raw)
    assert result["sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["phase"] == "production" and result["energy_basis"] == "box"
    assert result["source_units"] == {"density": "kg/m3", "energy": "kcal/mol"}
    assert result["units"] == {"density": "g/cm3", "energy": "kJ/mol of chains"}
    assert result["sampling"] == {"first_step": 100, "last_step": 290, "stride": 10, "samples": 20}
    run = result["run"]
    assert run["protocol"] == PROTOCOL and run["protocol"] is not PROTOCOL
    assert run["chain_count"] == 4
    # 1250 kg/m³ = 1.25 g/cm³; -8 thermochemical kcal/mol boxes / 4 chains.
    assert run["density_g_cm3"] == [1.25] * 20
    assert run["energy_kj_mol"] == pytest.approx([-8.368] * 20, rel=1e-14)
    assert all(screen["passed"] for screen in result["stationarity"].values())
    assert result["evidence"] == "simulated" and result["smoke_only"]
    assert not result["quantitative_validation"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    report = assess_density([run | STATE | {"packing_id": "p1"}])
    assert report["status"] == "inconclusive" and not report["quantitative_validation"]
    other = parse(raw.rstrip(b"\n").replace(b"\n", b"\r\n"))
    assert other["run"] == run and other["sha256"] != result["sha256"]


def test_alternate_units_exact_large_steps_and_paired_order():
    start = 2**53 - 1 - 190
    header = trace().splitlines()[0].replace(b"first_step=100", f"first_step={start}".encode())
    raw = (
        header
        + b"\nstep,density[g/cm3],energy[kJ/mol]\n"
        + b"".join(f"{start + i * 10},{100 + i}e-2,{4 * (i - 10)}\n".encode() for i in range(20))
    )
    result = parse(raw)
    assert result["sampling"]["last_step"] == 2**53 - 1
    assert result["run"]["density_g_cm3"] == pytest.approx([(100 + i) / 100 for i in range(20)])
    assert result["run"]["energy_kj_mol"] == list(range(-10, 10))
    for screen in result["stationarity"].values():
        assert not screen["passed"]
    with pytest.raises(Problem):
        parse(raw.replace(str(start).encode(), str(start + 1).encode()))


def test_inclusive_sample_and_observable_limits():
    raw = trace(n=100_000).replace(b"kcal/mol", b"kJ/mol")
    raw = raw.replace(b"1250,-8", b"0.001,-4e12", 1).replace(b"1250,-8", b"100000,4e12", 1)
    result = parse(raw)
    assert result["sampling"]["last_step"] == 1_000_090
    assert len(result["run"]["energy_kj_mol"]) == 100_000
    assert result["run"]["density_g_cm3"][:2] == [1e-6, 100]
    assert result["run"]["energy_kj_mol"][:2] == [-1e12, 1e12]


def test_normalized_size_comparison_and_energy_drift():
    runs = []
    for seed, chains in enumerate([4, 4, 4, 8, 8, 8], 1):
        result = parse_trace(
            trace(chains), dict(PROTOCOL, seed=seed), chain_count=chains, energy_basis="box"
        )
        runs.append(result["run"] | STATE | {"packing_id": f"p{seed}"})
    report = assess_density(runs)
    assert report["status"] == "screen_passed" and not report["quantitative_validation"]
    assert report["size_effects"][0]["energy_kj_mol"]["difference"] == 0
    drift = parse(trace().replace(b",-8\n", b",-7\n", 10))
    assert drift["stationarity"]["density_g_cm3"]["passed"]
    assert not drift["stationarity"]["energy_kj_mol"]["passed"]
    runs[0].update(drift["run"])
    report = assess_density(runs)
    assert report["status"] == "inconclusive"
    assert any(
        d["code"] == "stationarity_failed" and d["observable"] == "energy_kj_mol"
        for d in report["diagnostics"]
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"density_trace_v1", b"density_trace_v2"),
        (b"phase=production,", b""),
        (b"production", b"equilibration"),
        (b"energy_basis=box", b"energy_basis=per_atom"),
        (b"chains=4", b"chains=8"),
        (b"kg/m3", b"g/L"),
        (b"kcal/mol", b"eV/atom"),
        (b"stride=10", b"stride=0"),
        (b"first_step=100", b"first_step=90"),
        (b"110,", b"100,"),
        (b"110,", b"90,"),
        (b"110,", b"111,"),
        (b"110,", b"1.1e2,"),
        (b"110,1250,-8\n", b""),
        (b"110,", b"step,density[g/cm3],energy[kJ/mol]\n110,"),
        (b"1250", b"nan"),
        (b"1250", b"0"),
        (b"1250", b"100001"),
        (b"1250", b"0.00099"),
        (b"-8", b""),
        (b"-8", b"-8,0"),
        (b"-8", b"-8 kcal/mol"),
        (b"-8", b"\xff"),
        (b"-8", b"Inf"),
        (b"-8", b"NaN"),
        (b"-8", b"1e999"),
        (b"-8", b"1e-999"),
        (b"-8", b"-1e12"),
        (b"-8", b"0" * 257),
    ],
)
def test_reject_malformed_or_mixed_trace(old, new):
    raw = trace()
    assert old in raw
    with pytest.raises(Problem) as exc:
        parse(raw.replace(old, new, 1))
    assert exc.value.detail["code"] == "invalid_trace"
    assert exc.value.detail["fields"] == ["raw"]


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "trace.csv",
        bytearray(trace()),
        b"",
        trace(n=19),
        trace().replace(b"samples=20", b"samples=100001"),
        trace()[:-12],
        trace() + b"300,1250,-8\n",
        trace() + b"\n",
    ],
    ids=["null", "path", "mutable", "empty", "short", "count", "truncated", "extra", "blank"],
)
def test_reject_invalid_input_and_incomplete_series(raw):
    with pytest.raises(Problem) as exc:
        parse(raw)
    assert exc.value.detail["fields"] == ["raw"]


def test_oversized_input_rejected_before_header_parsing():
    with pytest.raises(Problem, match="8388608"):
        parse(b"0" * (8 * 1024 * 1024 + 1))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chain_count", True),
        ("chain_count", 4.0),
        ("chain_count", 0),
        ("chain_count", 1_000_001),
        ("energy_basis", "per_atom"),
        ("energy_basis", "per_chain"),
        ("energy_basis", ""),
        ("energy_basis", None),
        ("protocol", PROTOCOL | {"seed": True}),
        ("protocol", PROTOCOL | {"file": "trace.csv"}),
    ],
)
def test_reject_invalid_arguments(field, value):
    args = {"chain_count": 4, "energy_basis": "box", "protocol": PROTOCOL, field: value}
    with pytest.raises(Problem) as exc:
        parse_trace(trace(), **args)
    assert exc.value.detail["fields"] == [field]
