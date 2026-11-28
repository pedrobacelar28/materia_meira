"""Passo 9.4: Teoria G. ANOVA de efeitos aleatórios para desenho totalmente cruzado (1 obs/célula)."""
from __future__ import annotations

import itertools

import numpy as np


def _subsets(F):
    return [s for r in range(1, len(F) + 1) for s in itertools.combinations(F, r)]


def anova_components(X: np.ndarray) -> dict:
    """X: (n_i, n_f1, n_f2, ...). Retorna {efeito(tupla de eixos): {SS, df, MS, sigma2 (bruto)}}.
    O efeito de ordem mais alta é confundido com o resíduo."""
    F = tuple(range(X.ndim))
    n = X.shape
    means = {}
    for r in range(len(F) + 1):
        for s in itertools.combinations(F, r):
            other = tuple(a for a in F if a not in s)
            means[s] = X.mean(axis=other, keepdims=True) if other else X
    subs = _subsets(F)
    out = {}
    for s in subs:
        eff = sum((-1) ** (len(s) - len(b)) * means[b] for r in range(len(s) + 1) for b in itertools.combinations(s, r))
        ss = np.prod([n[a] for a in F if a not in s]) * np.sum(eff**2)
        df = np.prod([n[a] - 1 for a in s])
        out[s] = {"SS": float(ss), "df": int(df), "MS": float(ss / df)}
    coef = lambda b: np.prod([n[f] for f in F if f not in b])
    for s in sorted(subs, key=len, reverse=True):
        higher = [b for b in subs if set(s) < set(b)]
        out[s]["sigma2"] = float((out[s]["MS"] - sum(coef(b) * out[b]["sigma2"] for b in higher)) / coef(s))
    return out


def g_coefficients(comp: dict, nprime: dict, obj: int = 0):
    """nprime: {eixo: n'}. Negativos truncados em 0 só aqui. Retorna (Eρ², Φ)."""
    s2 = {a: max(v["sigma2"], 0.0) for a, v in comp.items()}
    w = lambda a: np.prod([nprime[f] for f in a if f != obj])
    rel = sum(s2[a] / w(a) for a in s2 if obj in a and a != (obj,))
    ab = rel + sum(s2[a] / w(a) for a in s2 if obj not in a)
    vi = s2[(obj,)]
    if vi + ab == 0:
        return np.nan, np.nan
    return vi / (vi + rel), vi / (vi + ab)


def simulate(n: tuple, sig2: dict, rng, mu: float = 0.0) -> np.ndarray:
    """Gera X = mu + soma de efeitos aleatórios independentes. sig2: {efeito: variância}."""
    F = tuple(range(len(n)))
    X = np.full(n, mu, dtype=float)
    for s in _subsets(F):
        v = sig2.get(s, 0.0)
        if v <= 0:
            continue
        shape = [n[a] if a in s else 1 for a in F]
        X = X + rng.normal(0, np.sqrt(v), size=shape)
    return X


def icc_from_ir(X: np.ndarray):
    """X: (n_i, n_r). Retorna σ²(i), σ²(r), σ²(ir,e), ICC(A,1), ICC(C,1), f_rep."""
    comp = anova_components(X)
    si, sr, se = (max(comp[k]["sigma2"], 0.0) for k in [(0,), (1,), (0, 1)])
    tot = si + sr + se
    if tot == 0:
        return dict(s2_i=0, s2_r=0, s2_ire=0, icc_a=1.0, icc_c=1.0, f_rep=0.0)
    return dict(s2_i=si, s2_r=sr, s2_ire=se, icc_a=si / tot, icc_c=si / (si + se) if si + se > 0 else 1.0,
                f_rep=(sr + se) / tot)
