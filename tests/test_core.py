import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import all_conditions, clean_text  # noqa: E402
from gtheory import anova_components, g_coefficients, icc_from_ir, simulate  # noqa: E402
from metrics import auroc, ece, spearman, strat_boot_idx  # noqa: E402
from rasch import fit_panel, fit_theta  # noqa: E402


def test_clean_text():
    assert clean_text("Bush#39;s plan quot;wins quot;") == "Bush's plan \"wins \""
    assert clean_text("dwindling\\band") == "dwindling band"
    assert clean_text("a  &lt;b&gt;bold&lt;/b&gt; b") == "a bold b"


def test_conditions():
    conds = all_conditions()
    assert len(conds) == 16
    for c in conds:
        assert sorted(c.pos_to_class) == [0, 1, 2, 3]
    c = [c for c in conds if c.cond_id == "T1-L1-O2"][0]
    assert c.shown_labels == ["Sci/Tech", "Business", "Sports", "World"]


def test_gstudy_recovers_components():
    rng = np.random.default_rng(0)
    sig = {(0,): 4.0, (1,): 0.5, (0, 1): 1.5, (0, 2): 0.3, (0, 3): 0.5, (3,): 0.3, (0, 1, 2, 3): 0.5}
    ests = []
    for _ in range(60):
        X = simulate((600, 4, 2, 2), sig, rng)
        comp = anova_components(X)
        ests.append({k: v["sigma2"] for k, v in comp.items()})
    for k in [(0,), (0, 1), (0, 2), (0, 3), (0, 1, 2, 3)]:
        m = np.mean([e[k] for e in ests])
        assert abs(m - sig[k]) / sig[k] < 0.05, (k, m)
    # coeficientes: verdade analítica para n'=1
    comp_true = {k: {"sigma2": sig.get(k, 0.0)} for k in ests[0]}
    g, phi = g_coefficients(comp_true, {1: 1, 2: 1, 3: 1})
    rel = 1.5 + 0.3 + 0.5 + 0.5
    assert g == pytest.approx(4 / (4 + rel))
    assert phi == pytest.approx(4 / (4 + rel + 0.5 + 0.3))
    gs = [g_coefficients({k: {"sigma2": v} for k, v in e.items()}, {1: 1, 2: 1, 3: 1})[0] for e in ests]
    assert abs(np.mean(gs) - g) < 0.01


def test_g_geq_phi_and_degenerate():
    rng = np.random.default_rng(1)
    X = simulate((200, 4, 2, 2), {(0,): 1.0, (0, 1, 2, 3): 0.2}, rng)
    g, phi = g_coefficients(anova_components(X), {1: 1, 2: 1, 3: 1})
    assert g >= phi
    r = icc_from_ir(np.repeat(rng.normal(size=(50, 1)), 3, axis=1))
    assert r["icc_a"] == pytest.approx(1.0) and r["f_rep"] == pytest.approx(0.0, abs=1e-12)


def test_rasch_recovery():
    rng = np.random.default_rng(2)
    J, I = 20, 600
    th = np.linspace(-1, 3, J)
    be = rng.normal(0, 1.5, I)
    Y = (rng.random((J, I)) < 1 / (1 + np.exp(-(th[:, None] - be)))).astype(int)
    th_h, be_h = fit_panel(Y)
    assert np.all(np.isfinite(be_h))
    assert np.corrcoef(be_h, be)[0, 1] > 0.9
    # protagonista com θ=2 (na escala do painel centrado)
    be_c = be - be.mean()
    y = (rng.random(I) < 1 / (1 + np.exp(-(2.0 - be_c)))).astype(int)
    assert abs(fit_theta(y, be_h) - 2.0) < 0.4
    # vetorizado = escalar
    Ys = np.stack([y, 1 - y])
    Bs = np.stack([be_h, be_h])
    v = fit_theta(Ys, Bs)
    assert v[0] == pytest.approx(fit_theta(y, be_h))


def test_metrics():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(3)
    q = rng.random(500)
    y = (rng.random(500) < q).astype(int)
    assert auroc(q, y) == pytest.approx(roc_auc_score(y, q))
    assert ece(np.full(100, 0.7), np.r_[np.ones(70), np.zeros(30)]) == pytest.approx(0.0)
    assert ece(np.full(100, 0.9), np.r_[np.ones(70), np.zeros(30)]) == pytest.approx(0.2)
    from scipy.stats import spearmanr

    a, b = rng.random(100), rng.random(100)
    assert spearman(a, b) == pytest.approx(spearmanr(a, b).statistic)


def test_spearman_identity():
    """Dentro de um sistema, Spearman(c, σ(θ-β)) = Spearman(c, -β)."""
    rng = np.random.default_rng(4)
    be = rng.normal(size=300)
    c = rng.random(300)
    pm = 1 / (1 + np.exp(-(1.3 - be)))
    assert spearman(c, pm) == pytest.approx(spearman(c, -be))


def test_strat_boot():
    strata = np.repeat(np.arange(4), 75)
    idx = strat_boot_idx(strata, 10, 0)
    for b in range(10):
        assert np.all(np.bincount(strata[idx[b]], minlength=4) == 75)
