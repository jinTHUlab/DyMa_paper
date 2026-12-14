"""Clustering and out-of-sample classification in Sections 5 and 6."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import adjusted_rand_score, pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dyma import DyMa
from .dyma._numerics import graph, affinities

METHODS = ("DyMa-U", "DyMa-N", "mFPCA", "LE", "UMAP")
FACTORS = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])


def mfpca(train, test):
    """Covariance mFPCA with training-fold centering and numerical integration."""
    from FDApy.preprocessing import MFPCA
    from FDApy.preprocessing.dim_reduction.mfpca import (
        _transform_numerical_integration_multivariate,
    )
    from FDApy.representation import (
        DenseArgvals,
        DenseFunctionalData,
        DenseValues,
        MultivariateFunctionalData,
    )

    grid = DenseArgvals({"input_dim_0": np.linspace(0, 1, train.shape[-1])})

    def functional(X):
        return MultivariateFunctionalData(
            [DenseFunctionalData(grid, DenseValues(x)) for x in X.transpose(1, 0, 2)]
        )

    expansions = [
        dict(method="UFPCA", n_components=15, method_smoothing="PS")
        for _ in range(train.shape[1])
    ]
    model = MFPCA(
        n_components=7,
        method="covariance",
        univariate_expansions=expansions,
        normalize=False,
    )
    model.fit(functional(train))
    scores = np.asarray(model.transform(method="NumInt"))[:, :7]
    if test is None:
        return scores, None
    centered = functional(test).center(mean=model.mean, method_smoothing="PS")
    new = _transform_numerical_integration_multivariate(
        centered, model.eigenfunctions.to_grid(), method="trapz"
    )
    return scores, np.asarray(new)[:, :7]


def baseline(method, train, test=None):
    if method == "mFPCA":
        return mfpca(train, test)
    X = train.reshape(len(train), -1)
    new = None if test is None else test.reshape(len(test), -1)
    if method == "UMAP":
        from umap import UMAP

        model = UMAP(
            n_components=7,
            n_neighbors=10,
            min_dist=0.1,
            metric="euclidean",
            random_state=42,
            n_jobs=1,
        )
        scores = model.fit_transform(X)
        return scores, None if test is None else model.transform(new)
    if method != "LE":
        raise ValueError(f"Unknown method {method}")
    W, bounds = graph(X, 10, 0.5, dist_sq=pairwise_distances(X) ** 2)
    scores = SpectralEmbedding(
        n_components=7, affinity="precomputed", random_state=42
    ).fit_transform(W)
    if test is None:
        return scores, None
    # LE uses the generalized eigenvectors with the common constant excluded.
    degree = W.sum(axis=1)
    factors = (scores * (W @ scores)).sum(0) / (degree @ (scores**2))
    weights = affinities(X, new, bounds, 10, 0.5)
    return scores, (weights @ scores) / (weights.sum(1, keepdims=True) * factors)


def cluster(features, y):
    standardized = StandardScaler().fit_transform(features)
    labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(standardized)
    return adjusted_rand_score(y, labels), labels


def clustering(method, X, y, factors=FACTORS, *, exclude_shared=False):
    model = None
    if method.startswith("DyMa"):
        model = DyMa(normalized=method == "DyMa-N", exclude_shared=exclude_shared)
        model.fit(X, lam_grid=factors * len(X) ** 0.2, trust_k=10)
        features = model.coefficients_[:, :, 0]
    else:
        features, _ = baseline(method, X)
    return cluster(features, y)[0], model


def _probabilities(features, new, y, age, new_age):
    if age is not None:
        features = np.column_stack((features, age))
        new = np.column_stack((new, new_age))
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
    )
    return pipe.fit(features, y).predict_proba(new)[:, 1]


def _fold_predictions(method, train, test, y, age, new_age, grid, exclude_shared):
    if not method.startswith("DyMa"):
        features, held = baseline(method, train, test)
        yield _probabilities(features, held, y, age, new_age), None
        return
    model = DyMa(normalized=method == "DyMa-N", exclude_shared=exclude_shared)
    # The graph, integral matrices and held-out affinities are shared across lambda.
    system = model._prepare(train)
    extension = model._extension(test)
    for lam in grid:
        model._store(lam, model._solve(system, lam))
        features = model.coefficients_[:, :, 0]
        held = model._extend(extension, first_only=exclude_shared)[:, :, 0]
        probabilities = _probabilities(features, held, y, age, new_age)
        yield probabilities, model.component_indices_[0]


def classify(
    method,
    X,
    y,
    *,
    age=None,
    prepare=None,
    folds=10,
    factors=FACTORS,
    exclude_shared=False,
    return_tuning=False,
):
    """Pool outer-fold predictions. Fit any age adjustment inside every split."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    predictions = np.empty(len(y))
    tuning = []

    def fold(tr, te, grid):
        train, test = X[tr], X[te]
        a, b = (None, None) if age is None else (age[tr], age[te])
        if prepare is not None:
            train, test = prepare(train, test, a, b)
        return _fold_predictions(method, train, test, y[tr], a, b, grid, exclude_shared)

    for outer, (train, test) in enumerate(splitter.split(X, y), start=1):
        selected = None
        if method.startswith("DyMa"):
            grid = factors * len(train) ** 0.2
            scores = []
            for i, j in splitter.split(X[train], y[train]):
                valid = train[j]
                scores.append(
                    [roc_auc_score(y[valid], p) for p, _ in fold(train[i], valid, grid)]
                )
            selected = max(zip(np.mean(scores, axis=0), grid))[1]
        probabilities, index = next(fold(train, test, [selected]))
        predictions[test] = probabilities
        if selected is not None:
            tuning.append((outer, selected, index + 1))
    auc = roc_auc_score(y, predictions)
    if return_tuning:
        return auc, predictions, tuning
    return auc, predictions
