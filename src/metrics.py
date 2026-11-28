"""Métricas de calibração/discriminação e bootstrap estratificado. Todas aceitam arrays (n,) ou (B, n)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

EPS = 1e-6


def clip(p, eps=EPS):
    return np.clip(p, eps, 1 - eps)


def logit(p, eps=EPS):
    p = clip(p, eps)
    return np.log(p) - np.log1p(-p)


def brier(q, y):
    return np.mean((q - y) ** 2, axis=-1)


def nll(q, y):
    q = clip(q)
    return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q), axis=-1)


def auroc(q, y):
    """AUROC via Mann-Whitney com empates. Vetorizado na última dimensão."""
    q = np.atleast_2d(q)
    y = np.atleast_2d(y).astype(float)
    r = rankdata(q, axis=-1)
    n1 = y.sum(-1)
    n0 = y.shape[-1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((r * y).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return a if a.size > 1 else float(a[0])


def ece(q, y, n_bins=15):
    q = np.atleast_2d(q)
    y = np.atleast_2d(y).astype(float)
    b = np.minimum((q * n_bins).astype(int), n_bins - 1)
    n = q.shape[-1]
    out = np.zeros(q.shape[0])
    for k in range(n_bins):
        m = b == k
        cnt = m.sum(-1)
        sq = (q * m).sum(-1)
        sy = (y * m).sum(-1)
        out += np.abs(sq - sy) / n  # = (cnt/n) * |mean q - mean y|
    return out if out.size > 1 else float(out[0])


def spearman(a, b):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    ra = rankdata(a, axis=-1)
    rb = rankdata(b, axis=-1)
    ra = ra - ra.mean(-1, keepdims=True)
    rb = rb - rb.mean(-1, keepdims=True)
    r = (ra * rb).sum(-1) / np.sqrt((ra**2).sum(-1) * (rb**2).sum(-1))
    return r if r.size > 1 else float(r[0])


def reliability_curve(q, y, n_bins=15):
    b = np.minimum((q * n_bins).astype(int), n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        if m.sum():
            rows.append((k, m.sum(), q[m].mean(), y[m].mean()))
    return np.array(rows)


def strat_boot_idx(strata: np.ndarray, B: int, seed: int) -> np.ndarray:
    """(B, n) índices reamostrados com reposição dentro de cada estrato (classe)."""
    rng = np.random.default_rng(seed)
    n = len(strata)
    out = np.empty((B, n), dtype=int)
    for s in np.unique(strata):
        pos = np.flatnonzero(strata == s)
        out[:, pos] = rng.choice(pos, size=(B, len(pos)), replace=True)
    return out


def ci(x, level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))
