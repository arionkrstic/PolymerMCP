"""Time one synthetic design decision with 100 observations and a finite approved grid."""

import json
from math import sqrt
from time import perf_counter

from polymermcp.design import information


def main():
    rows = []
    for i in range(100):
        f, x = (i + 1) / 101, 0.4
        z = 2 * (1 - x) / (1 - f + sqrt((1 - f) ** 2 + 4 * f * (1 - x)))
        rows.append(
            {
                "run_id": f"r{i}",
                "group": f"g{i}",
                "f0": f,
                "X": x,
                "F": f * (1 - z**2) / x,
                "dF": 0.01,
            }
        )
    grid = [{"f0": i / 20, "X": x, "dF": 0.01} for i in range(1, 20) for x in (0.1, 0.3, 0.7)]
    start = perf_counter()
    ranked = information(rows, 2.0, 0.5, grid)
    elapsed = perf_counter() - start
    assert len(ranked) == len(grid) and ranked[0]["logdet_gain"] > 0
    print(
        json.dumps(
            {
                "seconds": elapsed,
                "observations": len(rows),
                "candidates": len(grid),
                "best": ranked[0],
            }
        )
    )


if __name__ == "__main__":
    main()
