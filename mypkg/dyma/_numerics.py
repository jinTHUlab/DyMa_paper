"""Basis expansion, quadrature and pointwise graph construction."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.special import eval_legendre


@lru_cache(maxsize=1)
def _study_basis():
    path = Path(__file__).resolve().parents[2] / "cfgs" / "cubic_basis.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1)


def basis_matrix(t, m, kind):
    # Reuse the orthonormal B-splines tabulated on the study grids.
    if kind == "bspline" and m == 7:
        table = _study_basis()
        rows = table[table[:, 0] == len(t)]
        if np.array_equal(rows[:, 1], t):
            return np.asfortranarray(rows[:, 2:])
    if kind == "fourier":
        if m % 2 == 0 or m >= len(t):
            raise ValueError(
                "A Fourier basis requires an odd size below the grid size."
            )
        phase = 2 * np.pi * t[:, None] * np.arange(1, (m + 1) // 2)
        basis = np.ones((len(t), m))
        basis[:, 1::2] = np.sqrt(2) * np.cos(phase)
        basis[:, 2::2] = np.sqrt(2) * np.sin(phase)
        return basis
    if kind == "legendre":
        j = np.arange(m)
        return np.sqrt(2 * j + 1) * eval_legendre(j, 2 * t[:, None] - 1)
    if kind != "bspline" or m < 4:
        raise ValueError(
            "Use 'bspline' (at least four functions), 'fourier' or 'legendre'."
        )

    # Four Gauss points per knot interval integrate cubic products exactly.
    breaks = np.linspace(0, 1, m - 2)
    knots = np.r_[np.zeros(3), breaks, np.ones(3)]
    splines = BSpline(knots, np.eye(m), 3)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    half = np.diff(breaks)[:, None] / 2
    points = (breaks[:-1, None] + half * (nodes + 1)).ravel()
    B = splines(points)
    gram = B.T @ ((half * weights).reshape(-1, 1) * B)
    return solve_triangular(cholesky(gram, lower=True), splines(t).T, lower=True).T


def quadrature(size):
    """Simpson weights on [0, 1], with a final 3/8 rule for an odd interval count."""
    q = size - 1
    w = np.ones(size) / (3 * q)
    w[1:-1:2] *= 4
    w[2:-1:2] *= 2
    if q % 2:
        w[-4:] = np.array([3, 9, 9, 3]) / (8 * q)
        if q > 3:
            w[-4] += 1 / (3 * q)
    return w


def penalty(t, B, weights, alpha):
    """Integrate the squared basis differences against the fractional kernel."""
    inner = np.empty((len(t), B.shape[1], B.shape[1]))
    for i, time in enumerate(t):
        delta = B[i] - B
        gap = abs(t - time) ** (1 + alpha)
        gap[i] = 1
        products = delta[:, :, None] * delta[:, None, :]
        inner[i] = ((products / gap[:, None, None]) * weights[:, None, None]).sum(0)
    return (inner * weights[:, None, None]).sum(0)


def graph(X, k, scale, *, dist_sq=None):
    """Union of the symmetric nearest-neighbor graph and a minimum spanning tree."""
    if dist_sq is None:
        dist_sq = np.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
    dist = np.sqrt(dist_sq)
    np.fill_diagonal(dist, np.inf)
    order = np.argsort(dist, axis=1)
    radius = np.take_along_axis(dist, order[:, k - 1 : k], axis=1)
    if np.any(radius <= 0):
        raise ValueError(
            "Local scale is zero. Check repeated observations or increase k."
        )
    lower = dist[np.arange(len(X)), order[:, k - 2]] if k > 1 else np.zeros(len(X))
    np.fill_diagonal(dist, 0)
    edges = minimum_spanning_tree(dist).toarray() > 0
    np.put_along_axis(edges, order[:, :k], True, axis=1)
    W = np.exp(-dist_sq / (radius * radius.T * scale))
    W[~(edges | edges.T)] = 0
    return W, (lower, radius[:, 0])


def affinities(X, new, bounds, k, scale):
    """Insert each held-out subject independently into the training neighborhoods."""
    dist = cdist(new, X)
    keep = np.argsort(dist, axis=1)[:, :k]
    radius = np.take_along_axis(dist, keep[:, -1:], axis=1)
    # After insertion the training kth distance lies between its two old ranks.
    bandwidth = scale * radius * np.clip(dist, *bounds)
    ratio = np.divide(
        dist**2, bandwidth, out=np.zeros_like(dist), where=bandwidth > 0
    )
    W = np.zeros_like(dist)
    np.put_along_axis(W, keep, np.exp(-np.take_along_axis(ratio, keep, axis=1)), axis=1)
    return W


def smooth(X, variance):
    """Local-linear regression with curve-specific plug-in bandwidths (Ruoxu Tan)."""
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("The reference noise variance must be positive.")
    t = np.linspace(0, 1, X.shape[-1])
    flat = X.reshape(-1, len(t))
    c3, c2 = np.polyfit(t, flat.T, 3)[:2]
    curvature = 12 * c3**2 + 12 * c3 * c2 + 4 * c2**2
    h = (
        variance
        / (2 * np.sqrt(np.pi) * len(t) * np.where(curvature > 0, curvature, 1e-8))
    ) ** 0.2
    delta = t[:, None] - t
    result = np.empty_like(flat)
    for i in range(0, len(flat), 128):
        y = flat[i : i + 128]
        bw = h[i : i + 128, None, None]
        kernel = np.exp(-0.5 * (delta / bw) ** 2) / (np.sqrt(2 * np.pi) * bw)
        first = delta * kernel
        s0, s1, s2 = kernel.sum(1), first.sum(1), (delta * first).sum(1)
        r0 = np.einsum("bi,bij->bj", y, kernel)
        r1 = np.einsum("bi,bij->bj", y, first)
        det = s0 * s2 - s1**2
        result[i : i + len(y)] = np.divide(
            r0 * s2 - r1 * s1, det, out=y.copy(), where=det > 0
        )
    return result.reshape(X.shape)


def ranks(X, weights):
    """Rank subjects by integrated squared distance, excluding the subject itself."""
    dist = sum(
        w * cdist(frame, frame, "sqeuclidean")
        for frame, w in zip(X.transpose(2, 0, 1), weights)
    )
    np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, kind="stable", axis=1)


def trustworthiness(high, low, k):
    n = len(high)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < n / 2:
        raise ValueError("Trustworthiness requires 1 <= k < n_samples / 2.")
    rank = np.argsort(high, axis=1) + 1
    neighbors = np.take_along_axis(rank, low[:, :k], axis=1)
    return 1 - 2 * np.maximum(neighbors - k, 0).sum() / (n * k * (2 * n - 3 * k - 1))
