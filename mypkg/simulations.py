"""Fully simulated and semi-simulated settings in Supplement G."""

from pathlib import Path
import numpy as np
import yaml
from scipy.stats import beta

from .mnist import MNIST

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("Spiral I", "Spiral II", "Swiss roll", "MNIST (4)", "MNIST (8)")


def parameters(setting):
    return yaml.safe_load((ROOT / "cfgs/simulations.yml").read_text())[setting]


def spiral(u, t, D, p):
    """Map the material coordinate u to a D-dimensional dynamic spiral."""
    A, _ = np.linalg.qr(np.random.default_rng(p["embedding_seed"]).normal(size=(D, 2)))
    turns = p["turns0"] + p["turns_amp"] * np.sin(4 * np.pi * t)
    theta = 0.01 + (2 * np.pi * turns - 0.01) * u[:, None]
    kappa = p["u_scale_kappa"]
    radial = p["u_scale_amp"] * np.tanh(kappa * (2 * u - 1)) / np.tanh(kappa)
    r = (
        p["r_scale0"]
        * theta
        * np.exp(np.sin(np.pi * t / 2) * (p["scale_amp"] + radial[:, None]))
    )
    eta = p["anisotropy_amp"] * np.sin(2 * np.pi * t)
    angle = theta + p["delta0"]
    plane = np.stack(
        [np.exp(eta) * r * np.cos(angle), np.exp(-eta) * r * np.sin(angle)], axis=1
    )
    return A @ plane


def swiss_roll(n, t, D, p, rng):
    u1 = rng.uniform(p["u1_low"], p["u1_high"], (n, 1))
    u2 = rng.uniform(p["u2_low"], p["u2_high"], (n, 1))
    v1 = u1 + p["drift_u1"] * u2 * t
    v2 = u2 + p["drift_u2"] * t
    angle = v1 + p["rotation_freq"] * np.pi * t
    x = np.empty((n, D, len(t)))
    x[:, 0] = v1 * np.cos(angle)
    x[:, 1] = v2 + p["translate_speed"] * t
    x[:, 2] = v1 * np.sin(angle)
    phase = np.linspace(0, 1, D - 3)
    x[:, 3:] = t * np.sin((v1 * np.cos(v1) + v2)[:, None] + phase[None, :, None])
    return x


def generate(setting, replication=0, *, illustration=False, group_size=None):
    """Draw parameters once per replication, sharing the geometry across groups."""
    cfg = parameters(setting)
    rng = np.random.default_rng(42 + replication)
    if not illustration:
        for section, widths in cfg["perturbation"].items():
            for key, delta in widths.items():
                cfg[section][key] += rng.uniform(-delta, delta)
    t = np.linspace(0, 1, cfg["nt"])
    sizes = [group_size or cfg["nsubj1"], group_size or cfg["nsubj2"]]
    p = cfg["dm_params"]
    sigma = cfg["noise_std"]
    if setting.startswith("MNIST"):
        return MNIST(noise_std=sigma, **p).sample(*sizes, t, rng)
    D = 3 if illustration else cfg["D"]
    if illustration and setting.startswith("Spiral"):
        sizes = [500, 500]
    if setting == "Spiral II":
        u = rng.uniform(size=2000 if illustration else cfg["n_pool"])
        x = spiral(u, t, D, p)
        y = x + rng.normal(scale=sigma, size=x.shape)
        f1, f2 = beta.pdf(u, 4, 7), beta.pdf(u, 7, 4)
        groups = rng.random(len(u)) < f2 / (f1 + f2 + 1e-300)
        keep = np.concatenate(
            [
                np.sort(rng.choice(np.flatnonzero(groups == g), n, replace=False))
                for g, n in enumerate(sizes)
            ]
        )
        return y[keep], groups[keep].astype(int)
    samples = []
    for g, n in enumerate(sizes):
        params = {**p, **cfg[f"sim{g+1}"]}
        x = (
            spiral(rng.uniform(size=n), t, D, params)
            if setting == "Spiral I"
            else swiss_roll(n, t, D, params, rng)
        )
        samples.append(x + rng.normal(scale=sigma, size=x.shape))
    return np.concatenate(samples), np.repeat([0, 1], sizes)
