"""One local pass over 1,000 synthetic repeat units; no files or external services."""

import json
from time import perf_counter

from polymermcp import screen


def main() -> None:
    inputs = []
    for i in range(1000):
        chain = "".join("CO"[(i >> j) & 1] + "C" for j in range(10))
        inputs.append(
            {
                "material_id": f"m{i}",
                "conditions_id": "sim1",
                "repeat_smiles": f"*C{chain}N*",
                "mn_g_mol": 10000 + i,
                "dispersity": 1.5,
            }
        )
    start = perf_counter()
    descriptors = [screen._describe(screen._Query.model_validate(row)) for row in inputs]
    elapsed = perf_counter() - start
    assert len({d.canonical for d in descriptors}) == 1000
    print(
        json.dumps(
            {
                "descriptors": len(descriptors),
                "features": len(descriptors[0].values),
                "seconds": elapsed,
                "descriptors_per_second": len(descriptors) / elapsed,
            }
        )
    )


if __name__ == "__main__":
    main()
