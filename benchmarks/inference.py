"""Time a synthetic 10-group fit with 3 aliquots per group and 200 resamples."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from polymermcp import inference


def main():
    root = Path(__file__).resolve().parents[1]
    if not Path(inference.__file__).resolve().is_relative_to(root / "src"):
        raise RuntimeError("Set PYTHONPATH to this checkout's src directory")
    rng = np.random.default_rng(17)
    rows = []
    for i, f in enumerate(np.linspace(0.1, 0.9, 10)):
        bias = rng.normal(0, 0.002)
        for x in (0.1, 0.4, 0.7):
            # Analytic residual M2 fraction at r1=2, r2=1/2.
            z = 2 * (1 - x) / (1 - f + np.sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
            y = f * (1 - z**2) / x + bias + rng.normal(0, 0.003)
            rows.append({"run_id": f"r{i}", "group": f"g{i}", "f0": f, "X": x, "F": y, "dF": 0.004})
    start = perf_counter()
    result = inference.fit(rows, "inverse_variance", bootstrap=200, seed=1)
    elapsed = perf_counter() - start
    summary = {key: result[key] for key in ("status", "warnings", "r1", "r2", "diagnostics")}
    print(
        json.dumps(
            dict(
                seconds=elapsed, intervals=result["joint_uncertainty"]["percentiles_95"], **summary
            ),
            allow_nan=False,
        )
    )
    if result["status"] != "ok" or len(result["draws"]) != 200:
        raise SystemExit("Incomplete benchmark fit")


if __name__ == "__main__":
    main()
