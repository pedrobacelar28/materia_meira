"""Passo 4.2: confiança do Laya (checkpoint clássico ModernBERT, 421M).

Uso: python src/score_laya.py --set main --reps R1,R2,R3
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from common import CLASS_COLS, RESP, all_conditions, finalize_probs, get_condition, load_config, set_seed
from score_llm import load_items

CKPT = "convaiinnovations/laya"


def load_agent():
    import laya
    import laya.agent as _A

    # o pacote arredonda as probabilidades para 4 casas; desligamos o arredondamento (D-Laya-2)
    _A.round = lambda x, nd=None: float(x)
    agent = laya.load(CKPT, device="cuda")
    assert getattr(agent, "binning_map", None) is None  # answer_confidence == max(probabilities)
    # nunca laya.Agent() sem argumento (carrega outro motor)
    return agent


def make_question(cond):
    # sem descrição das classes: opções como lista, na ordem da condição
    return {"topic": {"type": "choice", "instructions": cond.instruction, "criteria": cond.shown_labels}}


def run(agent, items, conds, rep, rep_cfg, set_name):
    rows = []
    t0 = time.time()
    order = items.index.to_numpy()
    if rep_cfg.get("shuffle_seed") is not None:
        order = np.random.default_rng(rep_cfg["shuffle_seed"]).permutation(order)
    its = items.loc[order]
    for cond in conds:
        q = make_question(cond)
        outs = agent.predict_batch(list(its["text"]), q, batch_size=rep_cfg["batch_size"])
        for (_, it), o in zip(its.iterrows(), outs):
            ans = o["answers"]["topic"]
            probs = ans["probabilities"]
            assert set(probs) == set(cond.shown_labels), probs
            tot = sum(probs.values())
            assert abs(tot - 1) < 1e-3, tot
            pc = [probs[cond.labels_canonical[c]] / tot for c in range(4)]
            row = {
                "system": "LAYA",
                "model_id": CKPT,
                "rep": rep,
                "cond_id": cond.cond_id,
                "template": cond.template,
                "labelset": cond.labelset,
                "order": cond.order,
                "item_id": int(it["item_id"]),
                "gold_class": int(it["class_idx"]),
                "laya_choice": ans.get("choice"),
                "laya_answer_confidence": ans.get("answer_confidence"),
                "laya_confidence": ans.get("confidence"),
                "truncated": bool((o.get("usage") or {}).get("truncated", False)),
                "batch_size": rep_cfg["batch_size"],
            }
            row.update(dict(zip(CLASS_COLS, pc)))
            rows.append(row)
    rows = finalize_probs(rows)
    df = pd.DataFrame(rows)
    # checagens: answer_confidence = max das probabilidades; choice = argmax
    if df["laya_answer_confidence"].notna().all():
        assert (df["laya_answer_confidence"] - df["c"]).abs().max() < 1e-3
    out = RESP / f"responses_LAYA_{set_name}_{rep}.parquet"
    df.to_parquet(out)
    print(f"[LAYA {rep}] {len(df)} linhas em {time.time()-t0:.0f}s; acc={df.y.mean():.3f}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main", choices=["pilot", "main"])
    ap.add_argument("--reps", default="R1")
    a = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    items = load_items(a.set)
    agent = load_agent()
    for rep in a.reps.split(","):
        conds = all_conditions(cfg) if rep == "R1" else [get_condition(cfg["conditions"]["default"], cfg)]
        run(agent, items, conds, rep, cfg["repetitions"][rep], a.set)


if __name__ == "__main__":
    main()
