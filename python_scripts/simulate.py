"""Run the simulation study from raw draws. Each row records one completed fit."""

import argparse
import csv

import numpy as np
from mypkg.comparison import FACTORS, METHODS, classify, clustering
from mypkg.dyma import DyMa
from mypkg.simulations import ROOT, SETTINGS, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=SETTINGS, nargs="+", default=SETTINGS)
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument(
        "--reps", type=int, choices=range(1, 101), metavar="1..100", default=100
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 60 subjects, two folds and two tuning factors for a smoke test.",
    )
    args = parser.parse_args()
    path = ROOT / "results" / ("quick.csv" if args.quick else "simulation.csv")
    path.parent.mkdir(exist_ok=True)
    old = set()
    if path.exists():
        with path.open(newline="") as f:
            old = {
                (r["setting"], int(r["replication"]), r["method"])
                for r in csv.DictReader(f)
            }
    folds, factors = (2, np.array([0.01, 0.1])) if args.quick else (10, FACTORS)
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(["setting", "replication", "method", "ARI", "AUC"])
        for setting in args.setting:
            for i in range(1 if args.quick else args.reps):
                missing = [
                    m for m in dict.fromkeys(args.method) if (setting, i, m) not in old
                ]
                if not missing:
                    continue
                X, y = generate(setting, i, group_size=30 if args.quick else None)
                X = DyMa.smooth(X, 1e-4)
                for method in missing:
                    ari, _ = clustering(method, X, y, factors)
                    auc, _ = classify(method, X, y, folds=folds, factors=factors)
                    writer.writerow([setting, i, method, ari, auc])
                    old.add((setting, i, method))
                    f.flush()
                    print(
                        f"{setting}  {i+1}  {method}  ARI {ari:.4f}  AUC {auc:.4f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
