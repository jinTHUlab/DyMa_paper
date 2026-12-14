"""Figure panels for the resting-state MEG application."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.metrics import roc_curve

GROUPS = [(1, "AD", "#0072B2"), (0, "CN", "#D55E00")]
COMPARISON_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 20,
    "axes.titlesize": 24,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", dpi=240)
    plt.close(fig)


def frequency_axis(ax, ylabel):
    ax.set(
        xlabel="Frequency (Hz)",
        ylabel=ylabel,
        xticks=[2, 4, 8, 12, 20, 30],
        xlim=(2, 30),
    )
    ax.spines[["top", "right"]].set_visible(False)


@plt.rc_context(COMPARISON_STYLE)
def mean_psd(X, y, freq, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    rng = np.random.default_rng(42)
    for group, label, color in GROUPS:
        curves = X[y == group].mean(axis=1)
        draws = rng.integers(len(curves), size=(2000, len(curves)))
        lo, hi = np.quantile(curves[draws].mean(1), [0.025, 0.975], axis=0)
        ax.fill_between(freq, lo, hi, color=color, alpha=0.2, linewidth=0)
        ax.plot(
            freq,
            curves.mean(0),
            color=color,
            lw=2.2,
            label=f"{label} (n={len(curves)})",
        )
    ax.axhline(0, color="0.5", lw=0.8, zorder=0)
    ax.set(
        xlabel="Frequency (Hz)",
        ylabel="Standardized PSD",
        title="Age-adjusted PSD: AD vs CN",
    )
    ax.legend(frameon=False)
    save(fig, out / "figure3A.pdf")


@plt.rc_context(COMPARISON_STYLE)
def comparisons(ari, predictions, y, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    colors = {
        "DyMa-U": "#56B4E9",
        "DyMa-N": "#0072B2",
        "LE": "#CC79A7",
        "mFPCA": "#009E73",
        "UMAP": "#E69F00",
    }
    bars = ax.bar(
        list(colors),
        [ari[key] for key in colors],
        color=list(colors.values()),
        width=0.65,
    )
    ax.axhline(0, color="0.3", lw=0.8)
    ax.margins(y=0.22)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set(ylabel="Adjusted Rand index (ARI)", title="Clustering")
    save(fig, out / "figure3B.pdf")
    if predictions:
        fig, ax = plt.subplots(figsize=(6.2, 5.2), layout="constrained")
        for method, color in colors.items():
            auc, prob = predictions[method]
            fpr, tpr, _ = roc_curve(y, prob)
            ax.plot(fpr, tpr, lw=2, color=color, label=f"{method} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color="0.55", lw=1)
        ax.set(
            title="Classification",
            xlabel="False positive rate",
            ylabel="True positive rate",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )
        ax.legend(
            frameon=False,
            loc="lower right",
            fontsize=16,
            handlelength=1.4,
            handletextpad=0.5,
            labelspacing=0.4,
            borderpad=0.2,
        )
        save(fig, out / "figure3C.pdf")


def component_plots(curves, y, freq, rows, matrices, band, deletion, out):
    for j, (values, row, cm) in enumerate(
        zip(curves.transpose(1, 0, 2), rows, matrices), start=1
    ):
        fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
        for g, label, color in GROUPS:
            sample = values[y == g]
            ax.plot(freq, sample.T, alpha=0.1, lw=0.7, color=color)
            ax.plot(freq, sample.mean(0), color=color, lw=2.4, label=label)
        frequency_axis(ax, f"C{j}")
        ax.legend(frameon=False, ncol=2)
        if j == 1:
            fig.savefig(out / "figure4_upper_left.pdf", bbox_inches="tight")
        ax.set_title(f"C{j}   Global p = {row[2]:.4f}")
        save(fig, out / f"figureS2_C{j}_curves.pdf")
        fig, ax = plt.subplots(figsize=(3.4, 3.1), layout="constrained")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for (r, c), count in np.ndenumerate(cm):
            ax.text(
                c,
                r,
                str(count),
                ha="center",
                va="center",
                fontsize=14,
                color="white" if count > 0.6 * cm.max() else "#10273a",
            )
        ax.set_xticks([0, 1], labels=["AD", "CN"])
        ax.set_yticks([0, 1], labels=["AD", "CN"])
        ax.set(
            xlabel="Matched cluster",
            ylabel="Diagnosis",
            title=f"C{j}   ARI = {row[4]:.3f}",
        )
        save(fig, out / f"figureS2_C{j}_clustering.pdf")
    diff, lo, hi = band
    fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
    ax.fill_between(
        freq, lo, hi, color="#56B4E9", alpha=0.4, label="95% simultaneous band"
    )
    ax.plot(freq, diff, color="#0072B2", lw=2)
    ax.axhline(0, color="0.4", ls="--", lw=0.8)
    frequency_axis(ax, "C1 mean difference (AD − CN)")
    ax.legend(frameon=False)
    save(fig, out / "figure4_upper_right.pdf")
    fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
    bars = ax.bar(
        [r[0] for r in deletion], [r[2] for r in deletion], color="#0072B2", width=0.65
    )
    ax.axhline(0, color="0.35", lw=0.9)
    ax.margins(y=0.18)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(xlabel="Removed frequency band", ylabel="Decrease in ARI")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out / "figure4_lower_left.pdf")


def cortex(weights, regions, surface, out):
    """Project the absolute CCA weights onto FreeSurfer's Desikan–Killiany atlas."""
    from nibabel.freesurfer import read_annot, read_geometry

    roi = dict(zip(regions, abs(weights)))
    cmap, norm = plt.get_cmap("inferno"), Normalize(0, max(roi.values()))
    fig, axes = plt.subplots(
        2, 2, figsize=(8, 5.6), subplot_kw={"projection": "3d"}, layout="constrained"
    )
    matched = set()
    for col, hemi in enumerate(("lh", "rh")):
        vertices, faces = read_geometry(surface / "surf" / f"{hemi}.inflated")
        labels, _, names = read_annot(surface / "label" / f"{hemi}.aparc.annot")
        colors = np.tile([0.79, 0.79, 0.79, 1.0], (len(vertices), 1))
        for i, name in enumerate(names):
            key = f"{hemi}.{name.decode()}"
            if key in roi:
                colors[labels == i] = cmap(norm(roi[key]))
                matched.add(key)
        for row, view in enumerate(("Lateral", "Medial")):
            ax = axes[row, col]
            surface_plot = Poly3DCollection(
                vertices[faces],
                facecolors=colors[faces].mean(1),
                linewidths=0,
                rasterized=True,
                shade=True,
                antialiased=False,
            )
            ax.add_collection3d(surface_plot)
            ax.auto_scale_xyz(*vertices.T)
            ax.set_box_aspect(np.ptp(vertices, axis=0), zoom=1.24)
            ax.view_init(elev=0, azim=180 if row == col else 0)
            ax.set_proj_type("ortho")
            ax.set_axis_off()
            ax.set_title(
                ("Left" if col == 0 else "Right") + f" · {view.lower()}", pad=0
            )
    if len(matched) != len(roi):
        raise ValueError(f"Unrecognized atlas labels: {sorted(set(roi)-matched)}")
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        shrink=0.65,
        label="Absolute functional CCA weight",
    )
    save(fig, out / "figure4_lower_right.pdf")
