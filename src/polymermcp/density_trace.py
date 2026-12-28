"""Bounded normalization of supplied density_trace_v1 production samples."""

import re
from hashlib import sha256
from io import BytesIO

from .domain import Problem
from .jobs import density_bundle, validate_density_protocol
from .replicates import _energy_stationarity

_MAX_BYTES = 8 * 1024 * 1024
_MAX_LINE = 192
_MAX_STEP = 2**53 - 1  # Preserve integer steps even with binary64 JSON consumers.
_METADATA = re.compile(
    rb"density_trace_v1,phase=production,energy_basis=box,chains=([0-9]{1,7}),"
    rb"first_step=([0-9]{1,16}),stride=([0-9]{1,16}),samples=([0-9]{1,6})"
)
_COLUMNS = re.compile(rb"step,density\[(g/cm3|kg/m3)\],energy\[(kJ/mol|kcal/mol)\]")
# Bound both significand and exponent before float conversion, including for tiny energies.
_NUMBER = rb"[+-]?[0-9]{1,32}(?:\.[0-9]{1,32})?(?:[eE][+-]?[0-9]{1,2})?"
_SAMPLE = re.compile(rb"([0-9]{1,16}),(" + _NUMBER + rb"),(" + _NUMBER + rb")")


def _invalid(message: str) -> Problem:
    return Problem("invalid_trace", message, ["raw"])


def _line(stream: BytesIO) -> bytes:
    line = stream.readline(_MAX_LINE + 1)
    if len(line) > _MAX_LINE:
        raise _invalid(f"Expected at most {_MAX_LINE} bytes per line")
    if line.endswith(b"\n"):
        return line[:-1].removesuffix(b"\r")
    return line


def _sampling(stream: BytesIO, chain_count: int) -> dict[str, int]:
    metadata = _METADATA.fullmatch(_line(stream))
    if not metadata:
        raise _invalid("Expected density_trace_v1 production metadata with box energy")
    chains, first, stride, count = map(int, metadata.groups())
    if chains != chain_count:
        raise _invalid("Declared chains must match chain_count")
    last = first + (count - 1) * stride
    if not 20 <= count <= 100_000 or stride == 0 or last > _MAX_STEP:
        raise _invalid("Expected 20 to 100000 samples with positive stride and exact steps")
    return {"first_step": first, "last_step": last, "stride": stride, "samples": count}


def parse_trace(raw: bytes, protocol: dict, *, chain_count: int, energy_basis: str) -> dict:
    """Read one fixed-schema ASCII trace; never infer phase, units or missing steps.

    Only energies per mole of whole boxes are accepted (energy_basis="box").
    Add packing_id, temperature_k and pressure_bar to the returned `run` for
    density_analysis.assess_density. Stationarity is only a smoke screen.
    """
    if type(raw) is not bytes or not 0 < len(raw) <= _MAX_BYTES:
        raise _invalid(f"Expected a nonempty trace of at most {_MAX_BYTES} bytes")
    if type(chain_count) is not int or not 1 <= chain_count <= 1_000_000:
        raise Problem("invalid_chain_count", "Expected 1 to 1000000 chains", ["chain_count"])
    if type(energy_basis) is not str or energy_basis != "box":
        raise Problem("invalid_energy_basis", "Expected whole-box energy", ["energy_basis"])
    if type(protocol) is not dict or len(protocol) != 7:
        raise Problem("invalid_protocol", "Expected a density_v1 protocol", ["protocol"])
    try:
        protocol = validate_density_protocol(protocol)
    except Problem as exc:
        raise Problem(exc.detail["code"], str(exc), ["protocol"]) from None

    stream = BytesIO(raw)
    sampling = _sampling(stream, chain_count)
    columns = _COLUMNS.fullmatch(_line(stream))
    if not columns:
        raise _invalid("Expected step, density (g/cm3 or kg/m3) and energy (kJ/mol or kcal/mol)")
    density_unit, energy_unit = (unit.decode("ascii") for unit in columns.groups())
    density_divisor = 1000 if density_unit == "kg/m3" else 1
    energy_factor = 4.184 if energy_unit == "kcal/mol" else 1.0
    densities: list[float] = []
    energies: list[float] = []
    for i in range(sampling["samples"]):
        row = _SAMPLE.fullmatch(_line(stream))
        if not row:
            raise _invalid(f"Expected a step and paired finite values at sample {i + 1}")
        step, density, energy = row.groups()
        if int(step) != sampling["first_step"] + i * sampling["stride"]:
            raise _invalid(f"Step does not match declared sampling at sample {i + 1}")
        rho = float(density) / density_divisor
        per_chain = float(energy) * energy_factor / chain_count
        if not 1e-6 <= rho <= 100:
            raise _invalid("Expected normalized densities in [1e-6, 100] g/cm3")
        if not -1e12 <= per_chain <= 1e12:
            raise _invalid("Expected normalized energies in [-1e12, 1e12] kJ/mol of chains")
        densities.append(rho)
        energies.append(per_chain)
    if stream.read(1):
        raise _invalid("Unexpected content after declared production samples")

    density_screen = density_bundle(protocol, densities)["stationarity"]
    return {
        "format": "density_trace_v1",
        "sha256": sha256(raw).hexdigest(),
        "phase": "production",
        "sampling": sampling,
        "energy_basis": energy_basis,
        "source_units": {"density": density_unit, "energy": energy_unit},
        "units": {"density": "g/cm3", "energy": "kJ/mol of chains"},
        "run": {
            "protocol": protocol,
            "chain_count": chain_count,
            "density_g_cm3": densities,
            "energy_kj_mol": energies,
        },
        "stationarity": {
            "density_g_cm3": density_screen,
            "energy_kj_mol": _energy_stationarity(energies, density_screen["tolerance"]),
        },
        "evidence": "simulated",
        "smoke_only": True,
        "quantitative_validation": False,
    }
