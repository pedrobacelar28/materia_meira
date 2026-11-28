"""Passo 8: Rasch. β dos itens pelo painel (JML penalizado); θ dos protagonistas com β fixo."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit_panel(Y: np.ndarray, prior_sd: float = 3.0):
    """Y: J x I (0/1). Maximiza loglik - (θ²+β²)/(2 sd²). Retorna θ (J,), β (I,) com β centrado em 0."""
    J, I = Y.shape
    lam = 1.0 / prior_sd**2

    def f(x):
        th, be = x[:J], x[J:]
        eta = th[:, None] - be[None, :]
        p = expit(eta)
        ll = np.sum(Y * eta - np.logaddexp(0, eta))
        r = Y - p
        g_th = r.sum(1) - lam * th
        g_be = -r.sum(0) - lam * be
        obj = -(ll - 0.5 * lam * (th @ th + be @ be))
        return obj, -np.concatenate([g_th, g_be])

    x0 = np.zeros(J + I)
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-8})
    assert res.success, res.message
    th, be = res.x[:J], res.x[J:]
    shift = be.mean()
    return th - shift, be - shift


def fit_theta(y: np.ndarray, beta: np.ndarray, prior_sd: float = 3.0, iters: int = 50) -> np.ndarray:
    """θ por MAP (prior N(0, sd²) fraco, só para escores extremos) via Newton, vetorizado.
    y, beta: (n,) ou (B, n). Retorna θ escalar ou (B,)."""
    y = np.atleast_2d(y).astype(float)
    beta = np.atleast_2d(beta)
    lam = 1.0 / prior_sd**2
    th = np.zeros(y.shape[0])
    for _ in range(iters):
        p = expit(th[:, None] - beta)
        g = (y - p).sum(1) - lam * th
        h = -(p * (1 - p)).sum(1) - lam
        step = g / h
        th = th - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return th if th.size > 1 else float(th[0])


def p_mm(theta, beta):
    return expit(np.asarray(theta)[..., None] - beta) if np.ndim(theta) else expit(theta - beta)


def fit_stats(Y: np.ndarray, th: np.ndarray, be: np.ndarray):
    """Infit/outfit (MNSQ) de itens e respondentes."""
    P = expit(th[:, None] - be[None, :])
    W = P * (1 - P)
    Z2 = (Y - P) ** 2 / W
    return {
        "item_outfit": Z2.mean(0),
        "item_infit": ((Y - P) ** 2).sum(0) / W.sum(0),
        "resp_outfit": Z2.mean(1),
        "resp_infit": ((Y - P) ** 2).sum(1) / W.sum(1),
    }
