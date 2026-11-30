"""Passos 8-10: Rasch, RQ1, RQ2, RQ3 -> outputs/results e outputs/figures.

Uso: python src/analysis.py  (espera responses_{LLM,LAYA}_main_R{1,2,3}.parquet e outputs/panel/*.parquet)
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

from common import CLASS_COLS, DATA, FIG, PANEL, RES, RESP, all_conditions, load_config  # noqa: E402
from gtheory import anova_components, g_coefficients, icc_from_ir  # noqa: E402
from metrics import auroc, brier, ci, clip, ece, logit, nll, reliability_curve, spearman, strat_boot_idx  # noqa: E402
from rasch import fit_panel, fit_stats, fit_theta  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
SYSTEMS = ["LAYA", "LLM"]
COLOR = {"LAYA": "#2a78d6", "LLM": "#eb6834"}  # slots 1 e 2 da paleta categórica
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150})

CFG = load_config()
A = CFG["analysis"]
B = A["bootstrap_B"]
DEFAULT = CFG["conditions"]["default"]
PRIOR = A["rasch_prior_sd"]
RESULTS: dict = {}


def fmt(est, lo=None, hi=None, d=3):
    return f"{est:.{d}f}" if lo is None else f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def est_ci(point, boots):
    lo, hi = ci(boots)
    return {"est": float(point), "lo": lo, "hi": hi}


def save_table(df: pd.DataFrame, name: str):
    df.to_csv(RES / f"{name}.csv", index=False)
    (RES / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=".3f"))


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- carga
def load():
    items = pd.read_parquet(DATA / "items_main.parquet").set_index("item_id")
    pilot = pd.read_parquet(DATA / "items_pilot.parquet")
    resp = {}
    for s in SYSTEMS:
        resp[s] = {r: pd.read_parquet(RESP / f"responses_{s}_main_{r}.parquet") for r in ["R1", "R2", "R3"]}
    panel = []
    for f in sorted(PANEL.glob("panel_*.parquet")):
        d = pd.read_parquet(f)
        if "respondent" not in d:
            d["respondent"] = d["model_id"].str.split("/").str[-1]
            d["type"] = "llm"
        panel.append(d[["respondent", "type", "item_id", "y", "c"]])
    panel = pd.concat(panel, ignore_index=True)
    return items, pilot, resp, panel


# ---------------------------------------------------------------- Rasch
def rasch_reference(items, pilot, panel):
    acc_pilot = panel[panel.item_id.isin(pilot.item_id)].groupby("respondent").y.mean()
    acc_main = panel[panel.item_id.isin(items.index)].groupby("respondent").y.mean()
    keep = acc_pilot[acc_pilot >= CFG["panel"]["min_accuracy"]].index.tolist()
    ptab = pd.DataFrame({"acc_pilot": acc_pilot, "acc_main": acc_main}).reset_index()
    ptab["type"] = ptab.respondent.map(panel.drop_duplicates("respondent").set_index("respondent")["type"])
    ptab["no_rasch"] = ~ptab.respondent.isin(keep)
    Y = panel[panel.respondent.isin(keep)].pivot(index="respondent", columns="item_id", values="y")[items.index]
    assert not Y.isna().any().any()
    th, be = fit_panel(Y.to_numpy(), PRIOR)
    fs = fit_stats(Y.to_numpy(), th, be)
    ptab = ptab.merge(pd.DataFrame({"respondent": Y.index, "theta": th, "infit": fs["resp_infit"],
                                    "outfit": fs["resp_outfit"]}), how="left")
    save_table(ptab.sort_values("acc_main"), "painel")
    beta = pd.Series(be, index=items.index, name="beta")
    err = 1 - Y.mean(0)
    from scipy.stats import pearsonr

    RESULTS["rasch"] = {
        "n_respondents": len(keep),
        "excluded": ptab.loc[ptab.no_rasch, "respondent"].tolist(),
        "frac_all_correct": float((Y.mean(0) == 1).mean()),
        "frac_all_wrong": float((Y.mean(0) == 0).mean()),
        "corr_beta_error": float(pearsonr(be, err).statistic),
        "beta_sd": float(be.std()),
        "item_outfit_gt2": float((fs["item_outfit"] > 2).mean()),
        "item_outfit_median": float(np.median(fs["item_outfit"])),
    }
    return Y, beta


def lomo_betas(Y):
    out = {}
    for r in Y.index:
        Yr = Y.drop(index=r)
        _, be = fit_panel(Yr.to_numpy(), PRIOR)
        out[r] = pd.Series(be, index=Y.columns)
    return out


# ---------------------------------------------------------------- utilidades por sistema
def sys_cond(resp, s, cond, rep="R1"):
    d = resp[s][rep]
    return d[d.cond_id == cond].set_index("item_id")


def calib_test(items):
    cal = items.index[items.split == "calib"].to_numpy()
    tst = items.index[items.split == "test"].to_numpy()
    return cal, tst


def theta_for(d, beta, cal, idx_cal=None):
    y = d.loc[cal, "y"].to_numpy()
    b = beta.loc[cal].to_numpy()
    if idx_cal is None:
        return fit_theta(y, b)
    return fit_theta(y[idx_cal], b[idx_cal])


# ---------------------------------------------------------------- RQ1 e RQ2
def rq1_rq2(items, resp, beta):
    cal, tst = calib_test(items)
    strata_c = items.loc[cal, "class_idx"].to_numpy()
    strata_t = items.loc[tst, "class_idx"].to_numpy()
    ic = strat_boot_idx(strata_c, B, A["bootstrap_seed"])
    it = strat_boot_idx(strata_t, B, A["bootstrap_seed"] + 1)
    b_t = beta.loc[tst].to_numpy()
    rows, comp_rows, terc_rows, store = [], [], [], {}
    for s in SYSTEMS:
        d = sys_cond(resp, s, DEFAULT)
        th = theta_for(d, beta, cal)
        th_b = theta_for(d, beta, cal, ic)  # (B,)
        c = d.loc[tst, "c"].to_numpy()
        y = d.loc[tst, "y"].to_numpy()
        pm = expit(th - b_t)
        cB, yB = c[it], y[it]
        pmB = expit(th_b[:, None] - b_t[it])
        store[s] = dict(theta=th, theta_b=th_b, c=c, y=y, pm=pm, cB=cB, yB=yB, pmB=pmB, beta=b_t)
        R = {"system": s, "theta": est_ci(th, th_b), "acc_test": est_ci(y.mean(), yB.mean(1)),
             "mean_c": est_ci(c.mean(), cB.mean(1)), "mean_pmm": est_ci(pm.mean(), pmB.mean(1))}
        # RQ1
        R["spearman_c_pmm"] = est_ci(spearman(c, pm), spearman(cB, pmB))
        R["mad_c_pmm"] = est_ci(np.abs(c - pm).mean(), np.abs(cB - pmB).mean(1))
        R["md_c_pmm"] = est_ci((c - pm).mean(), (cB - pmB).mean(1))
        for yy, lab in [(1, "acertos"), (0, "erros")]:
            m = y == yy
            mB = yB == yy
            with np.errstate(invalid="ignore"):
                boot = ((cB - pmB) * mB).sum(1) / mB.sum(1)
            R[f"md_c_pmm_{lab}"] = est_ci((c - pm)[m].mean() if m.any() else np.nan, boot)
            R[f"n_{lab}"] = int(m.sum())
        terc = pd.qcut(b_t, 3, labels=["fácil", "médio", "difícil"])
        for t in ["fácil", "médio", "difícil"]:
            m = np.asarray(terc == t)
            terc_rows.append({"system": s, "tercil_beta": t, "n": int(m.sum()), "acc": y[m].mean(),
                              "mean_c": c[m].mean(), "mean_pmm": pm[m].mean(), "md_c_pmm": (c - pm)[m].mean()})
        # RQ2
        for name, q, qB in [("c", c, cB), ("pmm", pm, pmB)]:
            R[f"brier_{name}"] = est_ci(brier(q, y), brier(qB, yB))
            R[f"nll_{name}"] = est_ci(nll(q, y), nll(qB, yB))
            R[f"auroc_{name}"] = est_ci(auroc(q, y), auroc(qB, yB))
            R[f"ece_{name}"] = est_ci(ece(q, y, A["ece_bins"]), ece(qB, yB, A["ece_bins"]))
        for m_, f in [("brier", brier), ("nll", nll), ("auroc", auroc)]:
            R[f"diff_{m_}_c_minus_pmm"] = est_ci(f(c, y) - f(pm, y), f(cB, yB) - f(pmB, yB))
        R["diff_ece_c_minus_pmm"] = est_ci(ece(c, y) - ece(pm, y), ece(cB, yB) - ece(pmB, yB))
        # complementaridade
        comp_rows += complementarity(s, c, pm, y, it)
        # tercis de divergência
        dv = pd.qcut(np.abs(c - pm), 3, labels=["baixa", "média", "alta"])
        for t in ["baixa", "média", "alta"]:
            m = np.asarray(dv == t)
            terc_rows.append({"system": s, "tercil_div": t, "n": int(m.sum()), "acc": y[m].mean(),
                              "mean_c": c[m].mean(), "mean_pmm": pm[m].mean(),
                              "brier_c": brier(c[m], y[m]), "brier_pmm": brier(pm[m], y[m])})
        rows.append(R)
    # diferenças entre sistemas (pareadas: mesmos índices)
    a, b = store["LAYA"], store["LLM"]
    between = {}
    for m_, f in [("brier", brier), ("auroc", auroc), ("nll", nll)]:
        between[f"{m_}_c_LAYA_minus_LLM"] = est_ci(f(a["c"], a["y"]) - f(b["c"], b["y"]), f(a["cB"], a["yB"]) - f(b["cB"], b["yB"]))
    between["ece_c_LAYA_minus_LLM"] = est_ci(ece(a["c"], a["y"]) - ece(b["c"], b["y"]), ece(a["cB"], a["yB"]) - ece(b["cB"], b["yB"]))
    between["acc_LAYA_minus_LLM"] = est_ci(a["y"].mean() - b["y"].mean(), a["yB"].mean(1) - b["yB"].mean(1))
    between["spearman_c_LAYA_LLM"] = est_ci(spearman(a["c"], b["c"]), spearman(a["cB"], b["cB"]))
    RESULTS["rq1_rq2"] = {r["system"]: {k: v for k, v in r.items() if k != "system"} for r in rows}
    RESULTS["between_systems"] = between
    RESULTS["complementarity"] = comp_rows
    # tabelas
    keys = ["acc_test", "theta", "mean_c", "mean_pmm", "spearman_c_pmm", "mad_c_pmm", "md_c_pmm", "md_c_pmm_acertos",
            "md_c_pmm_erros", "brier_c", "brier_pmm", "diff_brier_c_minus_pmm", "nll_c", "nll_pmm",
            "diff_nll_c_minus_pmm", "auroc_c", "auroc_pmm", "diff_auroc_c_minus_pmm", "ece_c", "ece_pmm",
            "diff_ece_c_minus_pmm"]
    tab = pd.DataFrame({"métrica": keys} | {s: [fmt(r[k]["est"], r[k]["lo"], r[k]["hi"]) for k in keys]
                                            for s, r in zip(SYSTEMS, rows)})
    save_table(tab, "rq1_rq2")
    save_table(pd.DataFrame(comp_rows), "complementaridade")
    save_table(pd.DataFrame(terc_rows), "tercis")
    save_table(pd.DataFrame([{"comparação": k, "estimativa [IC95]": fmt(v["est"], v["lo"], v["hi"])}
                             for k, v in between.items()]), "entre_sistemas")
    divergent_cases(items, resp, store, tst)
    fig_scatter(store)
    fig_reliability(store)
    return store


def complementarity(s, c, pm, y, it):
    from sklearn.linear_model import LogisticRegression

    X = np.c_[logit(c), logit(pm)]

    def fit(Xb, yb):
        if yb.min() == yb.max():
            return np.full(3, np.nan)
        m = LogisticRegression(C=np.inf, max_iter=2000).fit(Xb, yb)
        return np.r_[m.intercept_, m.coef_[0]]

    pt = fit(X, y)
    bs = np.array([fit(X[i], y[i]) for i in it])
    names = ["intercepto", "logit(c)", "logit(p_mm)"]
    out = []
    for k, n in enumerate(names):
        lo, hi = ci(bs[:, k])
        out.append({"system": s, "termo": n, "coef": pt[k], "lo": lo, "hi": hi, "exclui_0": bool(lo > 0 or hi < 0)})
    return out


def divergent_cases(items, resp, store, tst):
    cls = CFG["dataset"]["classes"]
    rows = []
    for s in SYSTEMS:
        st = store[s]
        d = sys_cond(resp, s, DEFAULT).loc[tst]
        div = np.abs(st["c"] - st["pm"])
        for k in np.argsort(-div)[: A["n_divergent"]]:
            iid = tst[k]
            rows.append({"system": s, "item_id": int(iid), "texto": items.loc[iid, "text"],
                         "gabarito": cls[items.loc[iid, "class_idx"]], "escolha": cls[int(d.loc[iid, "chosen_class"])],
                         "acerto": int(st["y"][k]), "c": round(float(st["c"][k]), 4), "p_mm": round(float(st["pm"][k]), 4),
                         "beta": round(float(st["beta"][k]), 3), "c_menos_pmm": round(float(st["c"][k] - st["pm"][k]), 4),
                         })
    df = pd.DataFrame(rows)
    # Classificação manual (C1–C4) feita pelos autores: reaproveitada para não ser apagada ao rodar de novo.
    manual = RES / "casos_divergentes_FS.csv"
    cols = ["categoria_principal (C1-C4)", "categoria_secundaria (C1-C4)", "nota"]
    if manual.exists():
        m = pd.read_csv(manual, keep_default_na=False)[["system", "item_id"] + cols]
        df = df.merge(m, on=["system", "item_id"], how="left").fillna("")
    else:
        df[cols] = ""
    df.to_csv(RES / "casos_divergentes.csv", index=False)


# ---------------------------------------------------------------- RQ3
FACETS = ["template", "labelset", "order"]
COMP_NAMES = {0: "i", 1: "t", 2: "l", 3: "o"}


def g_array(d, items):
    """X[i, t, l, o] = logit(p_gold) na R1."""
    c = CFG["conditions"]
    T, L, O = list(c["templates"]), list(c["labelsets"]), list(c["orders"])
    X = np.full((len(items), 4, 2, 2), np.nan)
    pos = {iid: k for k, iid in enumerate(items.index)}
    lg = logit(d.p_gold.to_numpy(), A["clip_eps"])
    ii = d.item_id.map(pos).to_numpy()
    X[ii, d.template.map(T.index), d.labelset.map(L.index), d.order.map(O.index)] = lg
    assert not np.isnan(X).any()
    return X


def gstudy(items, resp):
    strata = items.class_idx.to_numpy()
    idx = strat_boot_idx(strata, B, A["bootstrap_seed"] + 2)
    np_ = {"1 condição (1,1,1)": {1: 1, 2: 1, 3: 1}, "desenho completo (4,2,2)": {1: 4, 2: 2, 3: 2}}
    comp_rows, coef_rows, dstudy, gb = [], [], [], {}
    for s in SYSTEMS:
        X = g_array(resp[s]["R1"], items)
        comp = anova_components(X)
        tot = sum(max(v["sigma2"], 0) for v in comp.values())
        n_neg = sum(v["sigma2"] < 0 for v in comp.values())
        for k, v in comp.items():
            comp_rows.append({"system": s, "componente": "×".join(COMP_NAMES[a] for a in k) + (",e" if len(k) == 4 else ""),
                              "df": v["df"], "MS": v["MS"], "sigma2": v["sigma2"], "pct": 100 * max(v["sigma2"], 0) / tot})
        boots = {k: [] for k in np_}
        for b in range(B):
            cb = anova_components(X[idx[b]])
            for k, n in np_.items():
                boots[k].append(g_coefficients(cb, n))
        gb[s] = boots
        for k, n in np_.items():
            g, phi = g_coefficients(comp, n)
            arr = np.array(boots[k])
            coef_rows.append({"system": s, "n'": k, "G": g, "G_lo": ci(arr[:, 0])[0], "G_hi": ci(arr[:, 0])[1],
                              "Phi": phi, "Phi_lo": ci(arr[:, 1])[0], "Phi_hi": ci(arr[:, 1])[1], "n_negativos_truncados": n_neg})
        for n_o in (1, 2):
            for n_t in range(1, 21):
                g, phi = g_coefficients(comp, {1: n_t, 2: 1, 3: n_o})
                dstudy.append({"system": s, "n_templates": n_t, "n_ordens": n_o, "G": g, "Phi": phi})
    coef = pd.DataFrame(coef_rows)
    save_table(pd.DataFrame(comp_rows), "gstudy_componentes")
    save_table(coef, "gstudy_coeficientes")
    ds = pd.DataFrame(dstudy)
    save_table(ds, "dstudy")
    diff = {}
    for k in np_:
        g_l = np.array(gb["LLM"][k])
        g_a = np.array(gb["LAYA"][k])
        pt = coef[(coef.system == "LLM") & (coef["n'"] == k)].G.item() - coef[(coef.system == "LAYA") & (coef["n'"] == k)].G.item()
        diff[k] = est_ci(pt, g_l[:, 0] - g_a[:, 0])
        ptp = coef[(coef.system == "LLM") & (coef["n'"] == k)].Phi.item() - coef[(coef.system == "LAYA") & (coef["n'"] == k)].Phi.item()
        diff[k + " Phi"] = est_ci(ptp, g_l[:, 1] - g_a[:, 1])
    target = A["reliability_target"]
    need = {}
    for s in SYSTEMS:
        for n_o in (1, 2):
            for crit in ("G", "Phi"):
                sub = ds[(ds.system == s) & (ds.n_ordens == n_o) & (ds[crit] >= target)]
                need[f"{s}_{crit}_ordens{n_o}"] = int(sub.n_templates.min()) if len(sub) else ">20"
    RESULTS["gstudy"] = {"coef": coef.to_dict("records"), "G_LLM_minus_LAYA": diff, "templates_para_0.80": need}
    fig_components(pd.DataFrame(comp_rows), coef)
    fig_dstudy(ds)


def retest(items, resp):
    rows = []
    for s in SYSTEMS:
        ds = [sys_cond(resp, s, DEFAULT, r).loc[items.index] for r in ["R1", "R2", "R3"]]
        X = np.stack([logit(d.p_gold.to_numpy()) for d in ds], 1)
        icc = icc_from_ir(X)
        ch = np.stack([d.chosen_class.to_numpy() for d in ds], 1)
        P = np.stack([d[CLASS_COLS].to_numpy() for d in ds], 0)
        for a_, b_ in [(0, 1), (0, 2), (1, 2)]:
            rows.append({"system": s, "par": f"R{a_+1}-R{b_+1}",
                         "frac_respostas_identicas": float((ch[:, a_] == ch[:, b_]).mean()),
                         "n_trocas": int((ch[:, a_] != ch[:, b_]).sum()),
                         "max_dif_prob": float(np.abs(P[a_] - P[b_]).max()),
                         "frac_probs_bit_identicas": float((P[a_] == P[b_]).all(1).mean())})
        rows.append({"system": s, "par": "R1-R2-R3", "ICC_A1": icc["icc_a"], "ICC_C1": icc["icc_c"], "f_rep": icc["f_rep"]})
    df = pd.DataFrame(rows)
    save_table(df, "reteste")
    RESULTS["retest"] = df.to_dict("records")


def per_condition(items, resp, beta, lomo):
    cal, tst = calib_test(items)
    ic = strat_boot_idx(items.loc[cal, "class_idx"].to_numpy(), B, A["bootstrap_seed"])
    it = strat_boot_idx(items.loc[tst, "class_idx"].to_numpy(), B, A["bootstrap_seed"] + 1)
    b_t = beta.loc[tst].to_numpy()
    conds = [c.cond_id for c in all_conditions(CFG)]
    mets = ["acc", "ece_c", "brier_c", "auroc_c", "ece_pmm", "brier_pmm"]
    vals = {s: {} for s in SYSTEMS}  # s -> cond -> metric -> (point, boots)
    rows = []
    for s in SYSTEMS:
        for cid in conds:
            d = sys_cond(resp, s, cid)
            th = theta_for(d, beta, cal)
            thB = theta_for(d, beta, cal, ic)
            c, y = d.loc[tst, "c"].to_numpy(), d.loc[tst, "y"].to_numpy()
            pm, pmB = expit(th - b_t), expit(thB[:, None] - b_t[it])
            cB, yB = c[it], y[it]
            v = {"acc": (y.mean(), yB.mean(1)), "ece_c": (ece(c, y), ece(cB, yB)), "brier_c": (brier(c, y), brier(cB, yB)),
                 "auroc_c": (auroc(c, y), auroc(cB, yB)), "ece_pmm": (ece(pm, y), ece(pmB, yB)),
                 "brier_pmm": (brier(pm, y), brier(pmB, yB))}
            vals[s][cid] = v
            r = {"system": s, "cond_id": cid, "theta": th, "mean_c": c.mean()}
            for m in mets:
                r[m] = v[m][0]
                r[m + "_lo"], r[m + "_hi"] = ci(v[m][1])
            rows.append(r)
    df = pd.DataFrame(rows)
    save_table(df, "metricas_por_condicao")
    # taxa de inversão
    inv = {}
    rng = np.random.default_rng(A["bootstrap_seed"] + 3)
    for m in ["ece_c", "brier_c", "auroc_c", "acc"]:
        ref = np.sign(vals["LAYA"][DEFAULT][m][0] - vals["LLM"][DEFAULT][m][0])
        D = np.stack([vals["LAYA"][cid][m][1] - vals["LLM"][cid][m][1] for cid in conds])  # (16, B)
        flip = (np.sign(D) == -ref)
        rate = flip.mean()
        per_cond = flip.mean(1)
        cb = rng.integers(0, len(conds), size=(B, len(conds)))
        rates_b = per_cond[cb].mean(1)  # IC: reamostrando condições
        pt_flip = np.mean([np.sign(vals["LAYA"][cid][m][0] - vals["LLM"][cid][m][0]) == -ref for cid in conds])
        inv[m] = {"ref_sign_LAYA_minus_LLM": float(ref), "rate": float(rate), "lo": ci(rates_b)[0], "hi": ci(rates_b)[1],
                  "frac_condicoes_com_sinal_oposto_amostra_completa": float(pt_flip)}
    RESULTS["inversion"] = inv
    # H3: variação entre condições
    spread = []
    for s in SYSTEMS:
        sub = df[df.system == s]
        for m in ["acc", "ece_c", "brier_c", "auroc_c"]:
            spread.append({"system": s, "métrica": m, "min": sub[m].min(), "max": sub[m].max(), "dp": sub[m].std(),
                           "cv": sub[m].std() / sub[m].mean()})
    save_table(pd.DataFrame(spread), "variacao_entre_condicoes")
    RESULTS["spread"] = spread
    fig_conditions(df, inv)
    # descritivas
    desc_rows = []
    for s in SYSTEMS:
        d = resp[s]["R1"]
        piv = d.pivot(index="item_id", columns="cond_id", values="chosen_class")
        cond_map = {c.cond_id: c for c in all_conditions(CFG)}
        d = d.assign(pos=[cond_map[cid].order_idx.index(ch) for cid, ch in zip(d.cond_id, d.chosen_class)])
        posf = d.groupby("order").pos.value_counts(normalize=True).unstack().reindex(columns=range(4)).fillna(0)
        r = {"system": s, "frac_itens_que_trocam_resposta": float((piv.nunique(1) > 1).mean()),
             "acc_media_16": float(d.y.mean()), "c_medio_16": float(d.c.mean())}
        for o in posf.index:
            for k, L in enumerate("ABCD"):
                r[f"pos_{L}_{o}"] = float(posf.loc[o, k])
        if "raw_mass" in d:
            r["raw_mass_media"] = float(d.raw_mass.mean())
            r["raw_mass_min_por_cond"] = float(d.groupby("cond_id").raw_mass.mean().min())
        desc_rows.append(r)
    save_table(pd.DataFrame(desc_rows), "descritivas")
    RESULTS["descriptives"] = desc_rows
    # leave-one-model-out
    lrows = []
    for r_, be in lomo.items():
        for s in SYSTEMS:
            d = sys_cond(resp, s, DEFAULT)
            th = fit_theta(d.loc[cal, "y"].to_numpy(), be.loc[cal].to_numpy())
            c, y = d.loc[tst, "c"].to_numpy(), d.loc[tst, "y"].to_numpy()
            pm = expit(th - be.loc[tst].to_numpy())
            lrows.append({"removido": r_, "system": s, "spearman_c_pmm": spearman(c, pm), "md_c_pmm": (c - pm).mean(),
                          "brier_pmm": brier(pm, y), "ece_pmm": ece(pm, y), "auroc_pmm": auroc(pm, y),
                          "diff_brier_c_minus_pmm": brier(c, y) - brier(pm, y),
                          "diff_auroc_c_minus_pmm": auroc(c, y) - auroc(pm, y)})
    ld = pd.DataFrame(lrows)
    save_table(ld, "lomo")
    lsum = []
    full = RESULTS["rq1_rq2"]
    for s in SYSTEMS:
        sub = ld[ld.system == s]
        for m in ["spearman_c_pmm", "md_c_pmm", "brier_pmm", "ece_pmm", "auroc_pmm", "diff_brier_c_minus_pmm",
                  "diff_auroc_c_minus_pmm"]:
            ref = full[s][m]["est"] if m in full[s] else np.nan
            lsum.append({"system": s, "métrica": m, "completo": ref, "min": sub[m].min(), "max": sub[m].max(),
                         "muda_de_sinal": bool(np.isfinite(ref) and ((np.sign(sub[m]) != np.sign(ref)).any()))})
    save_table(pd.DataFrame(lsum), "lomo_resumo")
    RESULTS["lomo"] = lsum


# ---------------------------------------------------------------- figuras
def fig_components(comp, coef):
    groups = {"i": "item (i)", "i×t": "i×template", "i×l": "i×rótulos", "i×o": "i×ordem",
              "i×t×l": "outras interações com i", "i×t×o": "outras interações com i", "i×l×o": "outras interações com i",
              "i×t×l×o,e": "resíduo (i×t×l×o,e)"}
    comp = comp.assign(grupo=comp.componente.map(groups).fillna("facetas sem i"))
    order = ["item (i)", "i×template", "i×rótulos", "i×ordem", "outras interações com i", "resíduo (i×t×l×o,e)", "facetas sem i"]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#9a9890"]
    g = comp.groupby(["system", "grupo"]).pct.sum().unstack().reindex(columns=order).fillna(0)
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    left = np.zeros(len(g))
    for k, col in enumerate(order):
        ax.barh(g.index, g[col], left=left, color=cols[k], edgecolor="white", linewidth=1.5, label=col, height=0.55)
        left += g[col].to_numpy()
    for y_, s in enumerate(g.index):
        r = coef[(coef.system == s) & (coef["n'"].str.startswith("1"))].iloc[0]
        r2 = coef[(coef.system == s) & (coef["n'"].str.startswith("desenho"))].iloc[0]
        ax.text(101, y_, f"1 cond.: G={r.G:.2f} Φ={r.Phi:.2f}\n4×2×2: G={r2.G:.2f} Φ={r2.Phi:.2f}", va="center",
                fontsize=8, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% da variância total de logit(p_gold)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.3), frameon=False)
    ax.set_title("Componentes de variância (G-study, R1)", loc="left", color=INK)
    savefig(fig, "fig1_componentes")


def fig_dstudy(ds):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
    for ax, n_o in zip(axes, (1, 2)):
        for s in SYSTEMS:
            sub = ds[(ds.system == s) & (ds.n_ordens == n_o)]
            ax.plot(sub.n_templates, sub.G, color=COLOR[s], lw=2, label=f"{s} G")
            ax.plot(sub.n_templates, sub.Phi, color=COLOR[s], lw=2, ls="--", label=f"{s} Φ")
        ax.axhline(A["reliability_target"], color=INK2, lw=1, ls=":")
        ax.set_title(f"1 conjunto de rótulos, {n_o} ordem(ns)", loc="left", fontsize=9, color=INK)
        ax.set_xlabel("número de templates")
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylabel("coeficiente")
    axes[0].set_ylim(0, 1)
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    savefig(fig, "fig2_dstudy")


def fig_scatter(store):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
    for ax, s in zip(axes, SYSTEMS):
        st = store[s]
        for yy, col, lab, mk in [(1, "#1baf7a", "acerto", "o"), (0, "#e34948", "erro", "x")]:
            m = st["y"] == yy
            ax.scatter(st["pm"][m], st["c"][m], s=14 if mk == "o" else 22, c=col, marker=mk, alpha=0.7,
                       linewidths=1.2 if mk == "x" else 0.3, edgecolors="white" if mk == "o" else None, label=f"{lab} (n={m.sum()})")
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0.2, 1.02)
        ax.set_xlabel("p̂_MM = σ(θ − β)")
        rho = spearman(st["c"], st["pm"])
        ax.set_title(f"{s}  (Spearman = {rho:.2f})", loc="left", fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].set_ylabel("confiança reportada c")
    savefig(fig, "fig3_c_vs_pmm")


def fig_reliability(store):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
    for ax, s in zip(axes, SYSTEMS):
        st = store[s]
        for name, q, col, ls in [("c", st["c"], COLOR[s], "-"), ("p̂_MM", st["pm"], INK2, "--")]:
            rc = reliability_curve(q, st["y"], A["ece_bins"])
            ax.plot(rc[:, 2], rc[:, 3], color=col, lw=2, ls=ls, marker="o", ms=4 + 0 * rc[:, 1].max(),
                    label=f"{name} (ECE={ece(q, st['y']):.3f})")
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("probabilidade prevista (média no bin)")
        ax.set_title(s, loc="left", fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0].set_ylabel("acurácia observada")
    savefig(fig, "fig4_confiabilidade")


def fig_conditions(df, inv):
    mets = [("acc", "acurácia"), ("ece_c", "ECE de c"), ("brier_c", "Brier de c"), ("auroc_c", "AUROC de c")]
    conds = [c.cond_id for c in all_conditions(CFG)]
    fig, axes = plt.subplots(4, 1, figsize=(7.5, 8), sharex=True)
    x = np.arange(len(conds))
    for ax, (m, lab) in zip(axes, mets):
        for k, s in enumerate(SYSTEMS):
            sub = df[df.system == s].set_index("cond_id").loc[conds]
            xx = x + (k - 0.5) * 0.25
            # IC percentil como segmento (no ECE o ponto pode ficar fora do IC: viés do bootstrap)
            ax.vlines(xx, sub[m + "_lo"], sub[m + "_hi"], color=COLOR[s], lw=1)
            ax.plot(xx, sub[m], "o", ms=4, color=COLOR[s], label=s)
        t = f"{lab}" + (f" · taxa de inversão = {inv[m]['rate']:.2f} [{inv[m]['lo']:.2f}, {inv[m]['hi']:.2f}]" if m in inv else "")
        ax.set_title(t, loc="left", fontsize=9, color=INK)
        ax.axvline(conds.index(DEFAULT), color=GRID, lw=6, zorder=0)
    axes[0].legend(fontsize=7, frameon=False, ncol=2, loc="lower right")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(conds, rotation=60, ha="right", fontsize=7)
    savefig(fig, "fig5_por_condicao")


# ---------------------------------------------------------------- hipóteses
def hypotheses():
    ret = pd.DataFrame(RESULTS["retest"])
    icc = ret[ret.par == "R1-R2-R3"].set_index("system")
    g = RESULTS["gstudy"]
    coef = pd.DataFrame(g["coef"]).set_index(["system", "n'"])
    one = "1 condição (1,1,1)"
    d1 = g["G_LLM_minus_LAYA"][one]
    sp = pd.DataFrame(RESULTS["spread"]).set_index(["system", "métrica"])
    inv = RESULTS["inversion"]["ece_c"]
    rows = [
        {"hipótese": "H1: repetir não muda (ICC≈1)",
         "estimativa": f"ICC(A,1) LAYA={icc.loc['LAYA','ICC_A1']:.4f}, LLM={icc.loc['LLM','ICC_A1']:.4f}"},
        {"hipótese": "H2: G_LLM < G_LAYA (1 condição)",
         "estimativa": f"G_LLM−G_LAYA = {fmt(d1['est'], d1['lo'], d1['hi'])}"},
        {"hipótese": "H3a: no LLM, Φ bem abaixo de G",
         "estimativa": "; ".join(f"{s}: G={coef.loc[(s, one),'G']:.3f}, Φ={coef.loc[(s, one),'Phi']:.3f}" for s in SYSTEMS)},
        {"hipótese": "H3b: ECE/Brier variam mais entre condições que AUROC (CV)",
         "estimativa": "; ".join(f"{s}: CV ECE={sp.loc[(s,'ece_c'),'cv']:.3f}, Brier={sp.loc[(s,'brier_c'),'cv']:.3f}, AUROC={sp.loc[(s,'auroc_c'),'cv']:.3f}" for s in SYSTEMS)},
        {"hipótese": "H4: taxa de inversão (ECE de c)",
         "estimativa": f"{fmt(inv['rate'], inv['lo'], inv['hi'])} (sinal de ref. LAYA−LLM = {inv['ref_sign_LAYA_minus_LLM']:+.0f})"},
    ]
    save_table(pd.DataFrame(rows), "hipoteses")


def main():
    items, pilot, resp, panel = load()
    Y, beta = rasch_reference(items, pilot, panel)
    beta.to_frame().to_parquet(RES / "beta.parquet")
    print("Rasch:", RESULTS["rasch"])
    rq1_rq2(items, resp, beta)
    print("RQ1/RQ2 ok")
    gstudy(items, resp)
    print("G-study ok")
    retest(items, resp)
    lomo = lomo_betas(Y)
    per_condition(items, resp, beta, lomo)
    print("por condição / LOMO ok")
    hypotheses()
    (RES / "results.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=float))
    print("feito")


if __name__ == "__main__":
    main()
