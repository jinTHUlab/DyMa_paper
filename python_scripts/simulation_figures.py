"""Representative observations in Figure 2 and the MNIST illustration in Figure S1."""

import argparse
import matplotlib.pyplot as plt
import numpy as np

from mypkg.mnist import MNIST
from mypkg.simulations import ROOT, SETTINGS, generate, parameters

COLORS = ("#1f77b4", "#ff7f0e")
OUT = ROOT / "figs"


def full():
    for index, setting in enumerate(SETTINGS[:3]):
        x, groups = generate(setting, illustration=True)
        t = np.linspace(0, 1, x.shape[-1])
        fig = plt.figure(figsize=(15, 4.1), layout="constrained")
        limits = [(a.min(), a.max()) for a in x.transpose(1, 0, 2)]
        for j, target in enumerate(np.linspace(0, 1, 5)):
            time = np.argmin(abs(t - target))
            ax = fig.add_subplot(1, 5, j + 1, projection="3d")
            for g in (0, 1):
                ax.scatter(
                    *x[groups == g, :, time].T,
                    s=6,
                    alpha=0.85,
                    edgecolors="none",
                    marker=("D", "o")[g],
                    color=COLORS[g],
                    label=f"Group {g+1}",
                )
            ax.set(
                xlim=limits[0],
                ylim=limits[1],
                zlim=limits[2],
                title=f"t = {t[time]:.2f}",
            )
            ax.tick_params(labelsize=7, pad=0)
            ax.view_init(elev=28, azim=45)
            if j == 0:
                ax.legend(
                    frameon=False, loc="lower left", bbox_to_anchor=(0, -0.22), ncol=2
                )
        fig.suptitle(setting, fontsize=15, y=1.03)
        fig.savefig(OUT / f"figure2_{index+1}.pdf", bbox_inches="tight")
        plt.close(fig)


def strip(images, titles, name, colors=None):
    fig, axes = plt.subplots(
        1, len(images), figsize=(1.45 * len(images), 1.9), layout="constrained"
    )
    for i, (ax, image, title) in enumerate(zip(axes, images, titles)):
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=np.max(images))
        ax.set_title(title, color=colors[i] if colors else "#263648", fontsize=10)
        ax.axis("off")
    fig.savefig(OUT / f"figureS1_{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def semi():
    cfg = parameters("MNIST (4)")
    sim = MNIST(noise_std=cfg["noise_std"], **cfg["dm_params"])
    # Magnify the poses and keep the nuisance panel visible at low contrast.
    sim.stable_horizontal_amp, sim.stable_vertical_amp, sim.stable_rotation_amp = (
        11,
        4,
        0.45,
    )
    (
        sim.nuisance_horizontal_amp,
        sim.nuisance_vertical_amp,
        sim.nuisance_rotation_amp,
    ) = (2, 2, 0.30)
    sim.pulse_low, sim.pulse_high, sim.pulse_concentration = 1.0, 1.9, 10.0
    s, v = 0.5, 0.8
    strip(
        [sim.template_at(s), *sim.templates_aligned],
        ["Blend", *[f"Template {i}" for i in range(1, 9)]],
        "templates",
    )
    u = np.mod([2.5, 2.85, 3.45, 3.8, -0.65, -0.3, 0.3, 0.65], 2 * np.pi)
    stable = sim.render_stable_panel([[s, ui, v] for ui in u])
    strip(
        stable,
        ["Group 1"] * 4 + ["Group 2"] * 4,
        "informative",
        [COLORS[i // 4] for i in range(8)],
    )
    nuisance = sim.render_nuisance_panel([[s, 0, v]])[0]
    center = float(nuisance.mean())
    times = np.linspace(0, 1, 5)
    strip(
        [
            np.clip(center + b * (nuisance - center), 0, 1)
            for b in sim.pulse_values(times)
        ],
        [f"t = {t:.2f}" for t in times],
        "nuisance",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["2", "S1", "both"], default="both")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.figure != "S1":
        full()
    if args.figure != "2":
        semi()
