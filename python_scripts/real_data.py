"""Resting-state MEG application in Section 6 and Supplement H."""

import argparse
import csv
from functools import partial
from pathlib import Path

from scipy.stats import ttest_ind

from mypkg import meg, meg_figures
from mypkg.comparison import METHODS, classify, clustering

ROOT = Path(__file__).resolve().parents[1]


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def study(input_path, surface=None, *, skip_classification=False):
    raw, freq, age, y, regions = meg.read_spectra(input_path)
    results = ROOT / "results" / "meg"
    figs = ROOT / "figs" / "meg"
    for folder in (results, figs):
        folder.mkdir(parents=True, exist_ok=True)
    groups = [age[y == g] for g in (1, 0)]
    write(
        results / "age.csv",
        ["group", "n", "mean", "sd"],
        [
            [name, len(a), a.mean(), a.std(ddof=1)]
            for name, a in zip(("AD", "CN"), groups)
        ],
    )
    write(
        results / "welch.csv", ["statistic", "p"], [ttest_ind(*groups, equal_var=False)]
    )
    prepare = partial(meg.prepare, freq=freq)
    X, _ = prepare(raw, None, age, None)
    hz = freq[meg.retained(freq)]
    meg_figures.mean_psd(X, y, hz, figs)
    ari, oof, tuning = {}, {}, []
    for method in METHODS:
        ari[method], fit = clustering(method, X, y, exclude_shared=method == "DyMa-U")
        if fit is not None:
            tuning.append(
                (method, "clustering", "", fit.lam_, fit.component_indices_[0] + 1)
            )
        if method == "DyMa-N":
            model = fit
        print(f"{method}  ARI {ari[method]:.4f}", flush=True)
    write(results / "clustering.csv", ["method", "ARI"], ari.items())

    rows, matrices = meg.components(model, y, hz)
    write(
        results / "components.csv",
        [
            "component",
            "T",
            "p",
            "Bonferroni_reject",
            "ARI",
            "AD_AD",
            "AD_CN",
            "CN_AD",
            "CN_CN",
        ],
        rows,
    )
    curves = model.embedding_.copy()
    # Fix the arbitrary sign of C1 for the AD minus CN display.
    if curves[y == 1, 0].mean() > curves[y == 0, 0].mean():
        curves[:, 0] *= -1
    band = meg.difference_band(curves[:, 0], y)
    write(
        results / "C1_band.csv", ["Hz", "AD_minus_CN", "lower", "upper"], zip(hz, *band)
    )
    deletion = meg.band_ablation(X, y, hz, ari["DyMa-N"])
    write(results / "band_ablation.csv", ["removed_band", "ARI", "decrease"], deletion)
    a, rho = meg.functional_cca(X, curves[:, 0], hz)
    write(
        results / "functional_cca.csv",
        ["region", "weight", "absolute_weight"],
        zip(regions, a, abs(a)),
    )
    write(results / "functional_correlation.csv", ["correlation"], [[rho]])
    meg_figures.component_plots(curves, y, hz, rows, matrices, band, deletion, figs)
    if surface:
        meg_figures.cortex(a, regions, surface, figs)
    if not skip_classification:
        for method in METHODS:
            auc, probabilities, choices = classify(
                method,
                raw,
                y,
                age=age,
                prepare=prepare,
                exclude_shared=method == "DyMa-U",
                return_tuning=True,
            )
            oof[method] = auc, probabilities
            tuning.extend(
                (method, "classification", fold, lam, rank)
                for fold, lam, rank in choices
            )
            print(f"{method}  AUC {auc:.4f}", flush=True)
        write(
            results / "classification.csv",
            ["method", "AUC"],
            [[m, oof[m][0]] for m in METHODS],
        )
    write(
        results / "tuning.csv",
        ["method", "analysis", "outer_fold", "lambda", "eigenvalue_rank"],
        tuning,
    )
    meg_figures.comparisons(ari, oof, y, figs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/meg_psd.npz")
    parser.add_argument(
        "--surface",
        type=Path,
        help="FreeSurfer fsaverage5 directory for Figure 4, lower right.",
    )
    parser.add_argument(
        "--skip-classification",
        action="store_true",
        help="Omit nested classification and Figure 3C.",
    )
    args = parser.parse_args()
    study(args.input, args.surface, skip_classification=args.skip_classification)
