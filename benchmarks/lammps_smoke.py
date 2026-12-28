"""Optional serial LAMMPS smoke run: synthetic classical Lennard-Jones beads in LJ units."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

STEPS = 10


def _worker():
    # Load native code only in the disposable interpreter.
    try:
        from lammps import lammps

        engine = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    except (ImportError, OSError, RuntimeError):
        print(json.dumps({"status": "unavailable"}))
        return

    try:
        for command in (
            "units lj",
            "atom_style atomic",
            "suffix off",
            "processors 1 1 1",  # Reject any multi-rank communicator at box creation.
            "lattice fcc 0.8",
            "region cell block 0 4 0 4 0 4",
            "create_box 1 cell",
            "create_atoms 1 box",
            "mass 1 1.0",
            "pair_style lj/cut 2.5",
            "pair_coeff 1 1 1.0 1.0",
            "velocity all create 1.0 87287 mom yes dist gaussian",
            "fix integrate all nve",
            "timestep 0.005",
            "thermo_style custom step atoms etotal density",
            "thermo_modify norm no",  # Total energy, not LJ's default energy per atom.
            f"run {STEPS}",
        ):
            engine.command(command)
        result = {
            "steps": engine.get_thermo("step"),
            "atoms": engine.get_thermo("atoms"),
            "total_energy": engine.get_thermo("etotal"),
            "density": engine.get_thermo("density"),
        }
    finally:
        engine.close()
    print(json.dumps(result, allow_nan=False))


def _environment(work):
    env = dict.fromkeys(
        ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMPDIR", "TMP", "TEMP"), work
    )
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        env["PATH"] = str(Path(env["SYSTEMROOT"]) / "System32")
    if sys.platform.startswith("linux") and sys.prefix != sys.base_prefix:
        # The pinned MPICH wheel installs its runtime outside site-packages.
        lib = Path(sys.prefix) / "lib"
        if (lib / "libmpi.so.12").is_file():
            env["LD_LIBRARY_PATH"] = str(lib)
    for library in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
        env[f"{library}_NUM_THREADS"] = "1"
    env.update(OMP_THREAD_LIMIT="1", VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    return env


def _measure():
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="lj-smoke-") as work:
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import runpy, sys; runpy.run_path(sys.argv[1])['_worker']()",
                str(Path(__file__).resolve()),
            ],
            cwd=work,
            env=_environment(work),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=True,
        )
    result = json.loads(child.stdout)
    if result == {"status": "unavailable"}:
        return {
            "status": "unavailable",
            "reason": "LAMMPS Python API or native library unavailable",
        }

    # Four atoms per FCC cell; NVE keeps the initial box and number density fixed.
    if (
        not isinstance(result, dict)
        or result.keys() != {"steps", "atoms", "density", "total_energy"}
        or not all(type(x) in (int, float) and math.isfinite(x) for x in result.values())
        or result["steps"] != STEPS
        or result["atoms"] != 4 * 4**3
        or not math.isclose(result["density"], 0.8, rel_tol=1e-12)
    ):
        raise ValueError("Unexpected LJ thermodynamics")
    result.update(
        status="ok",
        units="lj",
        steps=STEPS,
        atoms=int(result["atoms"]),
        seconds=perf_counter() - start,
    )
    return result


def main():
    try:
        report = _measure()
    except subprocess.TimeoutExpired:
        report = {"status": "failed", "reason": "LAMMPS smoke timeout"}
    except subprocess.CalledProcessError as exc:
        report = {
            "status": "failed",
            "reason": "Engine process failed",
            "engine_exit": exc.returncode,
        }
    except (json.JSONDecodeError, UnicodeDecodeError):
        report = {"status": "failed", "reason": "Invalid engine response"}
    except (ValueError, OverflowError):
        report = {"status": "failed", "reason": "Unexpected LJ thermodynamics"}
    except OSError:
        report = {"status": "failed", "reason": "Could not start or clean up engine"}
    print(json.dumps({"benchmark": "lammps_lj_smoke", **report}, allow_nan=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("usage: python benchmarks/lammps_smoke.py")
    raise SystemExit(main())
