"""Semi-simulated data and panels for Figure S1 (Section G.3)."""
from __future__ import annotations
import gzip
import struct
import urllib.request
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
from scipy.ndimage import map_coordinates

DEFAULT_PADDING = 6
DEFAULT_N_TEMPLATES = 8
NATIVE_IMAGE_SIZE = 28

# Google CVDF mirror of the classic MNIST IDX files.
_MNIST_URLS = {
    "train-images-idx3-ubyte.gz": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz"
    ),
    "train-labels-idx1-ubyte.gz": (
        "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz"
    ),
}


def default_data_dir():
    return Path(__file__).resolve().parents[1] / "data"


def ensure_mnist(data_dir: Union[str, Path, None] = None) -> Path:
    """Download MNIST IDX files into ``{data_dir}/MNIST/raw/`` if missing.

    Returns:
        The resolved ``data_dir`` path.
    """
    data_dir = Path(default_data_dir() if data_dir is None else data_dir)
    raw_dir = data_dir / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in _MNIST_URLS.items():
        gz_path = raw_dir / filename
        ubyte_path = raw_dir / filename.replace(".gz", "")
        if ubyte_path.is_file():
            continue
        if not gz_path.is_file():
            urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, "rb") as src, open(ubyte_path, "wb") as dst:
            dst.write(src.read())

    return data_dir


def _read_idx_images(path: Path) -> np.ndarray:
    with open(path, "rb") as stream:
        magic, n, rows, cols = struct.unpack(">IIII", stream.read(16))
        if magic != 2051:
            raise ValueError(f"Bad image magic {magic} in {path}")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    return data.reshape(n, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with open(path, "rb") as stream:
        magic, n = struct.unpack(">II", stream.read(8))
        if magic != 2049:
            raise ValueError(f"Bad label magic {magic} in {path}")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    if data.shape[0] != n:
        raise ValueError(f"Expected {n} labels, got {data.shape[0]}")
    return data


def align_intensity_centroid(
    image: np.ndarray,
    order: int = 3,
) -> np.ndarray:
    """Shift an image so its intensity centroid sits at the pixel center."""
    image = np.asarray(image, dtype=float)
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    mass = float(image.sum())
    if mass < 1e-12:
        return image.copy()
    cy = float((image * yy).sum() / mass)
    cx = float((image * xx).sum() / mass)
    dy = (h - 1) / 2.0 - cy
    dx = (w - 1) / 2.0 - cx
    src_y = yy - dy
    src_x = xx - dx
    return map_coordinates(
        image,
        [src_y, src_x],
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )


def load_aligned_digit_bank(
    digit: int = 4,
    n_templates: int = DEFAULT_N_TEMPLATES,
    data_dir: Union[str, Path, None] = None,
    padding: int = DEFAULT_PADDING,
    order: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the first ``n_templates`` MNIST digit images, align, and pad.

    Returns:
        ``templates`` of shape ``(K, H, H)`` with ``H = 28 + 2*padding``,
        and ``indices`` of shape ``(K,)`` into the MNIST training set.
    """
    if digit not in range(10):
        raise ValueError(f"digit must be in 0..9, got {digit}")
    if n_templates < 2:
        raise ValueError("n_templates must be at least 2.")
    if padding < 0:
        raise ValueError("padding must be nonnegative.")

    data_dir = ensure_mnist(data_dir)
    raw = Path(data_dir) / "MNIST" / "raw"
    images = _read_idx_images(raw / "train-images-idx3-ubyte")
    labels = _read_idx_labels(raw / "train-labels-idx1-ubyte")
    matches = np.flatnonzero(labels == digit)
    if n_templates > len(matches):
        raise ValueError(
            f"Requested {n_templates} templates but only {len(matches)} "
            f"training images labeled {digit}."
        )

    indices = matches[:n_templates].astype(np.int64)
    bank = np.empty(
        (n_templates, NATIVE_IMAGE_SIZE + 2 * padding, NATIVE_IMAGE_SIZE + 2 * padding),
        dtype=float,
    )
    for i, idx in enumerate(indices):
        img = images[idx].astype(np.float64) / 255.0
        aligned = align_intensity_centroid(img, order=order)
        bank[i] = np.pad(aligned, padding, mode="constant", constant_values=0.0)
    return bank, indices


def warp_image(
    template: np.ndarray,
    theta: float,
    h: float,
    q: float,
    order: int = 3,
) -> np.ndarray:
    """Rotate-and-translate warp via inverse mapping (cubic interpolation)."""
    template = np.asarray(template, dtype=float)
    size = template.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    s1 = xx - cx
    s2 = yy - cy
    c, s = np.cos(-theta), np.sin(-theta)
    dx = s1 - h
    dy = s2 - q
    src_x = c * dx - s * dy + cx
    src_y = s * dx + c * dy + cy
    return map_coordinates(
        template,
        [src_y, src_x],
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )


class MNIST:
    """A stable group-informative panel and a transient nuisance panel."""

    def __init__(
        self,
        data_dir: Union[str, Path, None] = None,
        digit: int = 4,
        n_templates: int = DEFAULT_N_TEMPLATES,
        panel_dim: int = 25,
        beta: float = 1.5,
        morph_concentration: float = 8.0,
        morph_amplitude: float = 0.35,
        padding: int = DEFAULT_PADDING,
        interpolation_order: int = 3,
        stable_rotation_amp: float = 0.25,
        stable_horizontal_amp: float = 3.0,
        stable_vertical_amp: float = 1.6,
        stable_scale: Optional[float] = 0.34,
        nuisance_rotation_amp: float = 1.1,
        nuisance_horizontal_amp: float = 5.0,
        nuisance_vertical_amp: float = 5.0,
        pulse_low: float = 0.03,
        pulse_high: float = 3.8,
        pulse_concentration: float = 18.0,
        pulse_phase: float = 0.5,
        projection_seed: int = 20260729,
        permutation_seed: int = 20260730,
        noise_std: Optional[float] = 0.05,
        center_quad_n: int = 16,
    ) -> None:
        if not np.isfinite(beta) or beta < 0.0:
            raise ValueError("beta must be finite and nonnegative.")
        if panel_dim < 1:
            raise ValueError("panel_dim must be a positive integer.")
        if not (0.0 < pulse_low < pulse_high):
            raise ValueError("Require 0 < pulse_low < pulse_high.")
        if pulse_concentration <= 0:
            raise ValueError("pulse_concentration must be positive.")
        if morph_amplitude < 0 or morph_amplitude > 1:
            raise ValueError("morph_amplitude must lie in [0, 1].")
        if stable_scale is None or not np.isfinite(stable_scale) or stable_scale <= 0:
            raise ValueError("stable_scale must be a positive float.")
        if noise_std is None or not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError("noise_std must be a nonnegative float.")
        self.digit = int(digit)
        self.data_dir = Path(default_data_dir() if data_dir is None else data_dir)
        self.n_templates = int(n_templates)
        self.panel_dim = int(panel_dim)
        self.D = 2 * self.panel_dim
        self.beta = float(beta)
        self.morph_concentration = float(morph_concentration)
        self.morph_amplitude = float(morph_amplitude)
        self.padding = int(padding)
        self.padded_size = NATIVE_IMAGE_SIZE + 2 * self.padding
        self.interpolation_order = int(interpolation_order)

        self.stable_rotation_amp = float(stable_rotation_amp)
        self.stable_horizontal_amp = float(stable_horizontal_amp)
        self.stable_vertical_amp = float(stable_vertical_amp)
        self.nuisance_rotation_amp = float(nuisance_rotation_amp)
        self.nuisance_horizontal_amp = float(nuisance_horizontal_amp)
        self.nuisance_vertical_amp = float(nuisance_vertical_amp)

        self.pulse_low = float(pulse_low)
        self.pulse_high = float(pulse_high)
        self.pulse_concentration = float(pulse_concentration)
        self.pulse_phase = float(pulse_phase)

        self.projection_seed = int(projection_seed)
        self.permutation_seed = int(permutation_seed)
        self.center_quad_n = int(center_quad_n)
        self.templates_aligned, self.template_indices = load_aligned_digit_bank(
            digit=self.digit,
            n_templates=self.n_templates,
            data_dir=self.data_dir,
            padding=self.padding,
            order=self.interpolation_order,
        )
        self.template_mean = self.templates_aligned.mean(axis=0)
        self._s_knots = 2.0 * np.pi * np.arange(self.n_templates) / self.n_templates

        proj_rng = np.random.default_rng(self.projection_seed)
        raw = proj_rng.normal(size=(self.padded_size**2, self.panel_dim))
        q, _ = np.linalg.qr(raw, mode="reduced")
        self.panel_projection = q.T.copy()  # (D_p, H^2)

        perm_rng = np.random.default_rng(self.permutation_seed)
        self.coordinate_permutation = perm_rng.permutation(self.D)
        self.nuisance_center = self._compute_nuisance_center(self.center_quad_n)
        self.stable_scale = float(stable_scale)
        self.noise_std = float(noise_std)

    def template_at(self, s: float) -> np.ndarray:
        """Continuous closed template family ``I(s)`` on the padded canvas."""
        s = float(s)
        logits = self.morph_concentration * np.cos(s - self._s_knots)
        logits = logits - logits.max()
        weights = np.exp(logits)
        weights /= weights.sum()
        mixed = np.tensordot(weights, self.templates_aligned, axes=(0, 0))
        return (1.0 - self.morph_amplitude) * self.template_mean + (
            self.morph_amplitude * mixed
        )

    # Pose loops and panel rendering
    def stable_pose(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=float)
        theta = self.stable_rotation_amp * np.sin(2.0 * u)
        h = self.stable_horizontal_amp * np.cos(u)
        q = self.stable_vertical_amp * np.sin(u)
        return theta, h, q

    def nuisance_pose(self, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = np.asarray(v, dtype=float)
        theta = self.nuisance_rotation_amp * np.sin(v)
        h = self.nuisance_horizontal_amp * np.cos(v)
        q = self.nuisance_vertical_amp * np.sin(2.0 * v)
        return theta, h, q

    def render_stable_panel(self, z: np.ndarray) -> np.ndarray:
        """Render ``A(s, u)`` for latent rows ``z = (s, u, v)``."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        n = z.shape[0]
        out = np.empty((n, self.padded_size, self.padded_size), dtype=float)
        theta, h, q = self.stable_pose(z[:, 1])
        for i in range(n):
            tmpl = self.template_at(float(z[i, 0]))
            out[i] = warp_image(
                tmpl,
                float(theta[i]),
                float(h[i]),
                float(q[i]),
                order=self.interpolation_order,
            )
        return out

    def render_nuisance_panel(self, z: np.ndarray) -> np.ndarray:
        """Render ``B(s, v)`` for latent rows ``z = (s, u, v)``."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        n = z.shape[0]
        out = np.empty((n, self.padded_size, self.padded_size), dtype=float)
        theta, h, q = self.nuisance_pose(z[:, 2])
        for i in range(n):
            tmpl = self.template_at(float(z[i, 0]))
            out[i] = warp_image(
                tmpl,
                float(theta[i]),
                float(h[i]),
                float(q[i]),
                order=self.interpolation_order,
            )
        return out

    def project_images(self, images: np.ndarray) -> np.ndarray:
        """Project ``(n, H, H)`` images with the shared panel matrix ``P``."""
        images = np.asarray(images, dtype=float)
        flat = images.reshape(images.shape[0], -1)
        return flat @ self.panel_projection.T

    # Pulse
    def pulse_values(self, t_grid: np.ndarray) -> np.ndarray:
        """Common smooth periodic nuisance contrast ``b(t)``."""
        t = np.asarray(t_grid, dtype=float).reshape(-1)
        r = np.exp(
            self.pulse_concentration
            * (np.cos(2.0 * np.pi * (t - self.pulse_phase)) - 1.0)
        )
        return self.pulse_low + (self.pulse_high - self.pulse_low) * r

    # Latent sampling
    def sample_group_latent(
        self, n: int, group: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample ``n`` latents ``(s, u, v)`` from group ``g``."""
        if group not in (0, 1):
            raise ValueError("group must be 0 or 1.")
        s = rng.uniform(0.0, 2.0 * np.pi, size=n)
        v = rng.uniform(0.0, 2.0 * np.pi, size=n)
        if self.beta == 0.0:
            u = rng.uniform(0.0, 2.0 * np.pi, size=n)
        else:
            mu = 0.0 if group == 1 else np.pi
            u = np.mod(rng.vonmises(mu, self.beta, size=n), 2.0 * np.pi)
        return np.column_stack([s, u, v])

    def sample(self, n0, n1, t_grid, rng):
        """Draw independent subjects, add measurement error and randomize order."""
        n = n0 + n1
        z0 = self.sample_group_latent(n0, group=0, rng=rng)
        z1 = self.sample_group_latent(n1, group=1, rng=rng)
        z = np.concatenate([z0, z1], axis=0)
        group = np.concatenate(
            [
                np.zeros(n0, dtype=np.int64),
                np.ones(n1, dtype=np.int64),
            ]
        )

        A_panel = self.render_stable_panel(z)
        B_panel = self.render_nuisance_panel(z)
        a_proj = self.stable_scale * self.project_images(A_panel)
        b_proj = self.project_images(B_panel)

        b_t = self.pulse_values(t_grid)
        T = t_grid.shape[0]
        X_unperm = np.empty((n, self.D, T), dtype=float)
        for j, b in enumerate(b_t):
            right = self.nuisance_center + b * (b_proj - self.nuisance_center)
            X_unperm[:, :, j] = np.concatenate([a_proj, right], axis=1)
        X = X_unperm[:, self.coordinate_permutation, :]

        Y = X + rng.normal(scale=self.noise_std, size=X.shape)
        perm = rng.permutation(n)
        return Y[perm], group[perm]

    def _compute_nuisance_center(self, m: int) -> np.ndarray:
        """Deterministic tensor-product quadrature for ``c_B``."""
        s_grid = 2.0 * np.pi * np.arange(m) / m
        v_grid = 2.0 * np.pi * np.arange(m) / m
        acc = np.zeros(self.panel_dim, dtype=float)
        count = 0
        for s in s_grid:
            tmpl = self.template_at(float(s))
            for v in v_grid:
                theta, h, q = self.nuisance_pose(np.array([v]))
                img = warp_image(
                    tmpl,
                    float(theta[0]),
                    float(h[0]),
                    float(q[0]),
                    order=self.interpolation_order,
                )
                acc += img.ravel() @ self.panel_projection.T
                count += 1
        return acc / count
