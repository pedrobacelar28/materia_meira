"""Passo 5: respondentes não-LLM do painel (NLI zero-shot, TF-IDF+LR, NB, embeddings+LR).

Os LLMs do painel usam score_llm.py com --system panel. Aqui só o acerto importa para o Rasch.
Uso: python src/score_panel.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from common import CLASS_COLS, DATA, PANEL, finalize_probs, load_config, set_seed
from score_llm import load_items


def save(name, kind, items, P):
    rows = []
    for (_, it), p in zip(items.iterrows(), P):
        r = {"respondent": name, "type": kind, "item_id": int(it["item_id"]), "gold_class": int(it["class_idx"])}
        r.update(dict(zip(CLASS_COLS, map(float, p))))
        rows.append(r)
    df = pd.DataFrame(finalize_probs(rows))
    df.to_parquet(PANEL / f"panel_{name.replace('/', '__')}.parquet")
    print(f"[panel] {name}: acc={df.y.mean():.3f}")


def train_sample(train, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(train.class_idx.values == c), per_class, replace=False) for c in range(4)])
    return train.iloc[idx]


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    items = load_items("all")
    train = pd.read_parquet(DATA / "train_clean.parquet")
    pc = cfg["panel"]

    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    for n in pc["tfidf_lr_per_class"]:
        tr = train_sample(train, n, cfg["seed"] + n)
        m = make_pipeline(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2)), LogisticRegression(C=1.0, max_iter=5000))
        m.fit(tr.text, tr.class_idx)
        save(f"tfidf_lr_{n}", "tfidf", items, m.predict_proba(items.text))
    for n in pc["nb_per_class"]:
        tr = train_sample(train, n, cfg["seed"] + 7 * n)
        m = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
        m.fit(tr.text, tr.class_idx)
        save(f"nb_{n}", "nb", items, m.predict_proba(items.text))

    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(pc["emb_lr"]["model"], device="cuda")
    E_items = st.encode(list(items.text), normalize_embeddings=True, batch_size=128)
    for n in pc["emb_lr"]["per_class"]:
        tr = train_sample(train, n, cfg["seed"] + 13 * n)
        E_tr = st.encode(list(tr.text), normalize_embeddings=True, batch_size=128)
        m = LogisticRegression(C=1.0, max_iter=5000).fit(E_tr, tr.class_idx)
        save(f"minilm_lr_{n}", "emb", items, m.predict_proba(E_items))
    del st

    from transformers import pipeline

    labels = cfg["conditions"]["labelsets"]["L1"]
    for mid in pc["nli"]:
        t0 = time.time()
        clf = pipeline("zero-shot-classification", model=mid, device=0)
        outs = clf(list(items.text), candidate_labels=labels, hypothesis_template="This text is about {}.",
                   multi_label=False, batch_size=32)
        P = np.array([[dict(zip(o["labels"], o["scores"]))[l] for l in labels] for o in outs])
        save(mid, "nli", items, P)
        print(f"  {time.time()-t0:.0f}s")
        del clf


if __name__ == "__main__":
    main()
