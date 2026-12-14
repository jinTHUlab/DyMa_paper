"""Within-sample estimation and out-of-sample extrapolation, Sections 3.1 and 3.2."""

import numpy as np
from scipy.linalg import block_diag, eigh, solve

from ._numerics import (
    affinities,
    basis_matrix,
    graph,
    penalty,
    quadrature,
    ranks,
    smooth,
    trustworthiness,
)


def _curves(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or min(X.shape) < 1 or X.shape[-1] < 4:
        raise ValueError(
            "Expected (subjects, coordinates, grid points) with at least four points."
        )
    if not np.isfinite(X).all():
        raise ValueError("All observations must be finite.")
    return X


def _individual_components(vectors, n, m, count):
    """Indices of the first components that distinguish training subjects."""
    # Besides the constant, at most m - 1 shared curves can precede a component.
    candidates = vectors[:, 1 : count + m].reshape(n, m, -1)
    centered = candidates - candidates.mean(axis=0, keepdims=True)
    relative = np.linalg.norm(centered, axis=(0, 1)) / np.linalg.norm(
        candidates, axis=(0, 1)
    )
    kept = 1 + np.flatnonzero(relative > 1e-7)
    if len(kept) < count:
        raise ValueError("Too few components vary across training subjects.")
    return kept[:count]


class DyMa:
    """Dynamic manifold learning on a common equally spaced grid.

    normalized=True selects DyMa-N and normalized=False selects DyMa-U.
    n_components counts retained functional components. n_basis is the
    number of coefficients per component. lam is the practical regularization
    parameter. Set noise_variance to presmooth both training and new curves.
    For DyMa-U, exclude_shared also removes curves shared by all subjects.
    """

    def __init__(
        self,
        *,
        normalized=True,
        n_components=6,
        n_basis=7,
        basis="bspline",
        lam=1.0,
        alpha=0.1,
        k=None,
        scale=0.5,
        intrinsic_dim=6,
        noise_variance=None,
        exclude_shared=False,
    ):
        self.normalized = normalized
        self.n_components = n_components
        self.n_basis = n_basis
        self.basis = basis
        self.lam = lam
        self.alpha = alpha
        self.k = k
        self.scale = scale
        self.intrinsic_dim = intrinsic_dim
        self.noise_variance = noise_variance
        self.exclude_shared = exclude_shared

    @staticmethod
    def smooth(X, noise_variance=1e-4):
        """Presmooth each coordinate on [0, 1] using local-linear regression."""
        return smooth(_curves(X), noise_variance)

    def _prepare(self, X):
        X = _curves(X)
        n, _, size = X.shape
        m, d = self.n_basis, self.intrinsic_dim
        if not isinstance(self.normalized, (bool, np.bool_)):
            raise ValueError("normalized must be True (DyMa-N) or False (DyMa-U).")
        if self.normalized and self.exclude_shared:
            raise ValueError("exclude_shared applies only to DyMa-U.")
        if not isinstance(m, (int, np.integer)) or not 1 <= m <= size:
            raise ValueError("n_basis must be between 1 and the grid size.")
        if (
            not isinstance(self.n_components, (int, np.integer))
            or not 1 <= self.n_components < n * m
        ):
            raise ValueError("Require 1 <= n_components < n_samples * n_basis.")
        if n < 2 or not np.isfinite(d) or d <= 0:
            raise ValueError(
                "Use at least two subjects and a positive intrinsic dimension."
            )
        if not 0 < self.alpha < 1 or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Require 0 < alpha < 1 and positive scale.")
        k = self.k
        if k is None:
            k = max(
                1,
                min(
                    n - 1, round(0.42 * n ** (4 / (d + 4)) * np.log(n) ** (d / (d + 4)))
                ),
            )
        if not isinstance(k, (int, np.integer)) or not 1 <= k < n:
            raise ValueError("Require 1 <= k < n_samples.")
        self.k_, self.normalized_, self.scale_ = k, self.normalized, self.scale
        self.noise_variance_ = self.noise_variance
        self.X_ = (
            X.copy(order="K")
            if self.noise_variance_ is None
            else smooth(X, self.noise_variance_)
        )
        self.grid_ = np.linspace(0, 1, size)
        self.basis_ = B = basis_matrix(self.grid_, m, self.basis)
        self._weights = weights = quadrature(size)
        self._phi = penalty(self.grid_, B, weights, self.alpha)
        self._bounds = []
        laplacians = np.empty((size, n, n))
        degrees = np.empty((size, n))
        for j, frame in enumerate(self.X_.transpose(2, 0, 1)):
            W, bounds = graph(frame, k, self.scale_)
            self._bounds.append(bounds)
            degrees[j] = W.sum(1)
            laplacians[j] = np.diag(degrees[j]) - W
        # Integrate before normalizing. The generalized mass matrix is block diagonal.
        outer = B[:, :, None] * B[:, None, :]

        def integrate(rows):
            products = rows[:, :, None, None] * outer[:, None, :, :]
            return (products * weights[:, None, None, None]).sum(0)

        blocks = np.stack([integrate(laplacians[:, i]) for i in range(n)])
        between = blocks.transpose(0, 2, 1, 3).reshape(n * m, n * m)
        mass = block_diag(*integrate(degrees)) if self.normalized_ else None
        self._outer = outer * weights[:, None, None]
        return between, mass

    def _solve(self, system, lam):
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("lam must be finite and positive.")
        between, mass = system
        n, m = len(self.X_), self.basis_.shape[1]
        A = between.copy()
        diagonal = np.arange(n)
        A.reshape(n, m, n, m)[diagonal, :, diagonal, :] += lam * self._phi
        values, vectors = eigh(A, mass)
        # Index zero is the common constant. Recheck the ordering for every fit.
        if self.exclude_shared:
            indices = _individual_components(vectors, n, m, self.n_components)
        else:
            indices = np.arange(1, self.n_components + 1)
        coef = vectors[:, indices].reshape(n, m, -1) * np.sqrt(n)
        curves = coef.transpose(0, 2, 1) @ self.basis_.T
        return values[indices], coef, curves, indices

    def _store(self, lam, solution):
        self.lam_ = float(lam)
        (
            self.eigenvalues_,
            self.coefficients_,
            self.embedding_,
            self.component_indices_,
        ) = solution

    def fit(self, X, *, lam_grid=None, trust_k=10):
        """Fit at lam, or maximize functional trustworthiness over lam_grid."""
        self.__dict__.pop("coefficients_", None)
        system = self._prepare(X)
        self.trust_scores_ = {}
        if lam_grid is None:
            self._store(self.lam, self._solve(system, self.lam))
            return self
        high = ranks(self.X_, self._weights)
        candidates = {}
        for lam in lam_grid:
            solution = self._solve(system, lam)
            low = ranks(solution[2], self._weights)
            self.trust_scores_[lam] = trustworthiness(high, low, trust_k)
            candidates[lam] = solution
        if not candidates:
            raise ValueError("lam_grid must contain at least one value.")
        best = max(self.trust_scores_.values())
        lam = max(
            x for x, score in self.trust_scores_.items() if np.isclose(score, best)
        )
        self._store(lam, candidates[lam])
        return self

    def fit_transform(self, X, *, lam_grid=None, trust_k=10):
        """Fit and return the nontrivial functional components, shape (n, d, T)."""
        return self.fit(X, lam_grid=lam_grid, trust_k=trust_k).embedding_

    def _extension(self, X):
        new = _curves(X)
        if new.shape[1:] != self.X_.shape[1:]:
            raise ValueError("New curves must match the training coordinates and grid.")
        if self.noise_variance_ is not None:
            new = smooth(new, self.noise_variance_)
        W = np.stack(
            [
                affinities(self.X_[..., j], new[..., j], bounds, self.k_, self.scale_)
                for j, bounds in enumerate(self._bounds)
            ]
        )
        degree = np.einsum("ti,tab->iab", W.sum(2), self._outer)
        return W, degree

    def _extend(self, extension, *, first_only=False):
        W, degree = extension
        stop = 1 if first_only else len(self.eigenvalues_)
        eigenvalues = self.eigenvalues_[:stop]
        # Evaluate the weighted training functions first to avoid a four-way tensor.
        rhs = np.einsum(
            "tij,jdt,tm,t->idm",
            W,
            self.embedding_[:, :stop],
            self.basis_,
            self._weights,
            optimize=True,
        )
        result = np.empty((len(degree), self.basis_.shape[1], stop))
        eye = np.eye(self.basis_.shape[1])
        for j, zeta in enumerate(eigenvalues):
            lhs = (1 - zeta) * degree if self.normalized_ else degree - zeta * eye
            lhs = lhs + self.lam_ * self._phi
            for i, matrix in enumerate(lhs):
                result[i, :, j] = solve(matrix, rhs[i, j], assume_a="sym")
        return result

    def extrapolate(self, X, *, return_coefficients=False):
        """Nyström extrapolation with fixed training eigenpairs for DyMa-U and DyMa-N.

        Return curves of shape (n_new, d, T), or coefficients (n_new, m, d)
        when return_coefficients=True. Each subject is extrapolated separately.
        """
        if not hasattr(self, "coefficients_"):
            raise RuntimeError("Fit DyMa before extrapolating.")
        coef = self._extend(self._extension(X))
        return coef if return_coefficients else coef.transpose(0, 2, 1) @ self.basis_.T

    def transform(self, X):
        """Return functional components for new subjects."""
        return self.extrapolate(X)
