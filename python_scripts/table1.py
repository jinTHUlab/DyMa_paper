"""Table 1, computed from replication-level ARI and pooled out-of-fold AUC."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

from mypkg.comparison import METHODS
from mypkg.simulations import ROOT, SETTINGS


def display(value):
    # The Monte Carlo summary uses three decimal places before table formatting.
    return str(
        Decimal(f"{value:.3f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    )


def summarize(source, target):
    with source.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    keys = {(s, i, m) for s in SETTINGS for i in range(100) for m in METHODS}
    observed = {(r["setting"], int(r["replication"]), r["method"]) for r in records}
    if keys != observed or len(records) != len(keys):
        raise ValueError(
            "Table 1 requires 100 unique replications per setting and method."
        )
    rows = []
    for setting in SETTINGS:
        for metric in ("ARI", "AUC"):
            cells = []
            for method in METHODS:
                values = np.array(
                    [
                        float(r[metric])
                        for r in records
                        if r["setting"] == setting and r["method"] == method
                    ]
                )
                if not np.isfinite(values).all():
                    raise ValueError("Missing or non-finite Monte Carlo result.")
                cells.append(
                    f"{display(values.mean())} ({display(values.std(ddof=1))})"
                )
            rows.append([setting, metric, *cells])
    with target.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Setting", "Task", *METHODS])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "results/simulation_reference.csv"
    )
    args = parser.parse_args()
    output = ROOT / "results/table1.csv"
    summarize(args.input, output)
    print(output.read_text())
