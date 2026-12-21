"""Remeasure all ten saved nominal MOSIS traces without a model card."""
import json
from pathlib import Path

import numpy as np

from replay import CASES, evaluate, reference


def main():
    folder = Path(__file__).resolve().parent / "results/mosis"
    results = {}
    for case in CASES:
        path = folder / "nominal" / (case + ".csv")
        with path.open(encoding="utf-8-sig") as f:
            names = f.readline().strip().split(",")
            data = np.loadtxt(f, delimiter=",", ndmin=2)
        trace = dict(zip(names, data.T, strict=True))
        results[case] = evaluate(case, trace, 1.8)

    for bit in (0, 1):
        results[f"hold_{bit}"]["leak_uA"] = results[f"leak_{bit}"]["leak_uA"]
    expected = json.loads((folder / "summary.json").read_text())["nominal"]
    measured = reference.aggregate(results)
    for key, target in expected.items():
        np.testing.assert_allclose(measured[key], target, rtol=1e-8, atol=1e-12)
        print(f"{key} = {measured[key]:.9g}")


if __name__ == "__main__":
    main()
