"""Regional MEG power spectra, age adjustment and DyMa-N inference (Supplement H)."""

import numpy as np
from scipy.integrate import trapezoid
from sklearn.preprocessing import SplineTransformer
from sklearn.metrics import confusion_matrix

from .comparison import cluster, clustering
from .dyma import DyMa

BANDS = (("Delta", 2, 4), ("Theta", 4, 8), ("Alpha", 8, 12), ("Beta", 12, 30))


def read_spectra(path):
    """Read aligned, linear-scale regional PSD, age, diagnosis and atlas labels."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Provide the regional PSD input described in README.md at {path}."
        )
    with np.load(path, allow_pickle=False) as f:
        psd = np.asarray(f["psd"], float)
        freq = np.asarray(f["freqs"], float)
        age = np.asarray(f["age"], float)
        group = np.asarray(f["group"], str)
        regions = np.asarray(f["regions"], str)
    if freq.ndim != 1 or not np.isfinite(freq).all() or np.any(np.diff(freq) <= 0):
        raise ValueError("Frequencies must be a strictly increasing vector in Hz.")
    if (
        age.ndim != 1
        or group.shape != age.shape
        or psd.shape != (len(age), 68, len(freq))
    ):
        raise ValueError(
            "Expected psd (n, 68, T), age (n,), group (n,) and freqs (T,)."
        )
    if regions.shape != (68,) or len(set(regions)) != 68:
        raise ValueError(
            "Provide one distinct Desikan–Killiany region name per PSD channel."
        )
    if not np.isfinite(psd).all() or (psd <= 0).any() or not np.isfinite(age).all():
        raise ValueError("PSD must be positive and finite. Ages must be finite.")
    if set(group) != {"AD", "CN"}:
        raise ValueError("Group labels must be AD and CN.")
    db = 10 * np.log10(psd)
    keep = db.mean(axis=(1, 2)) >= 0
    y = (group[keep] == "AD").astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("Both groups must remain after the mean-power exclusion.")
    return db[keep], freq, age[keep], y, regions


def retained(freq):
    return (freq >= 2) & (freq <= 30)


def prepare(train, test, age, new_age, *, freq):
    """Fit both coefficient functions on the full grid of the training subjects."""
    n, regions, size = train.shape
    mean, sd = age.mean(), age.std()
    if sd < 1e-10:
        raise ValueError("The training ages must vary.")
    z = (age - mean) / sd
    design = np.column_stack([np.ones(n), z])
    B = SplineTransformer(
        n_knots=8,
        degree=3,
        knots="uniform",
        extrapolation="continue",
        include_bias=True,
    ).fit_transform(freq[:, None])
    m = B.shape[1]
    H = np.einsum("ip,tk->itpk", design, B).reshape(n * size, 2 * m)
    response = train.transpose(0, 2, 1).reshape(n * size, regions)
    D = np.diff(np.eye(m), n=2, axis=0)
    penalty = np.zeros((2 * m, 2 * m))
    penalty[m:, m:] = D.T @ D
    coef = np.linalg.solve(
        H.T @ H / (n * size) + 0.01 * penalty + 1e-12 * np.eye(2 * m),
        H.T @ response / (n * size),
    )
    age_curve = coef[m:].T @ B.T

    def adjust(values, ages):
        # Subtract only the age contribution, retaining the fitted intercept.
        adjusted = values - ((ages - mean) / sd)[:, None, None] * age_curve
        X = adjusted[..., retained(freq)]
        centered = X - np.median(X, axis=-1, keepdims=True)
        scale = 1.4826 * np.median(abs(centered), axis=-1, keepdims=True)
        if np.any(scale < 1e-10):
            raise ValueError("A regional curve has zero median absolute deviation.")
        return DyMa.smooth(centered / scale, 3e-5)

    return adjust(train, age), None if test is None else adjust(test, new_age)


def components(model, y, freq):
    """Keep the fitted representation fixed in the six global permutation tests."""
    rows, matrices = [], []
    for j, curves in enumerate(model.embedding_.transpose(1, 0, 2)):
        ad, cn = curves[y == 1], curves[y == 0]
        pooled = np.concatenate([ad, cn])
        n = len(ad)

        def statistic(values):
            delta = values[:n].mean(0) - values[n:].mean(0)
            return trapezoid(delta**2, x=freq)

        observed = statistic(pooled)
        rng = np.random.default_rng(100 + j)
        count = sum(statistic(rng.permutation(pooled)) >= observed for _ in range(2000))
        p = (1 + count) / 2001
        ari, labels = cluster(model.coefficients_[:, :, j], y)
        matrix = confusion_matrix(y, labels, labels=[1, 0])
        if np.trace(matrix[:, ::-1]) > np.trace(matrix):
            matrix = matrix[:, ::-1]
        matrices.append(matrix)
        rows.append([f"C{j+1}", observed, p, p < 0.05 / 6, ari, *matrix.ravel()])
    return rows, matrices


def difference_band(curves, y):
    """Subject-stratified bootstrap and simultaneous 95% band for the C1 contrast."""
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(y == g) for g in (0, 1)]

    def difference(values, labels):
        return values[labels == 1].mean(0) - values[labels == 0].mean(0)

    observed = difference(curves, y)
    draws = []
    for _ in range(2000):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        rng.shuffle(indices)
        draws.append(difference(curves[indices], y[indices]))
    draws = np.asarray(draws)
    se = draws.std(axis=0, ddof=1)
    if np.any(se <= np.finfo(float).eps):
        raise ValueError("Zero bootstrap standard error in the first component.")
    critical = np.quantile(np.max(abs(draws - observed) / se, axis=1), 0.95)
    return observed, observed - critical * se, observed + critical * se


def band_ablation(X, y, freq, full_ari):
    """Delete one band after preprocessing and refit DyMa-N on the remaining grid."""
    rows = []
    for name, low, high in BANDS:
        remove = (freq >= low) & ((freq < high) if high < 30 else (freq <= high))
        if not remove.any() or (~remove).sum() < 7:
            raise ValueError(f"Insufficient grid resolution for {name} ablation.")
        ari, _ = clustering("DyMa-N", X[..., ~remove], y)
        rows.append([name, ari, full_ari - ari])
    return rows


def functional_cca(X, curves, freq):
    """Estimate the regional direction and its global functional correlation."""
    X = X - X.mean(axis=0)
    Z = curves - curves.mean(axis=0)
    w = trapezoid(np.eye(len(freq)), x=freq, axis=1)
    w /= w.sum()
    gram = np.einsum("nrt,nst,t->rs", X, X, w, optimize=True)
    cross = np.einsum("nrt,nt,t->r", X, Z, w, optimize=True)
    a = np.linalg.pinv((gram + gram.T) / 2, rcond=1e-12) @ cross
    norm = np.sqrt(a @ gram @ a)
    if norm <= np.finfo(float).eps:
        raise ValueError("The functional CCA direction is not identifiable.")
    a /= norm
    correlation = (a @ cross) / np.sqrt((Z**2 @ w).sum())
    return a, float(correlation)
