"""Passo 2: carrega o AG News, limpa, remove duplicatas, amostra piloto/principal e divide calib/teste."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from common import DATA, clean_text, load_config, norm_for_dedup


def load_agnews(cfg):
    from datasets import load_dataset

    ds = load_dataset(cfg["dataset"]["hf_id"])
    test = ds["test"].to_pandas().reset_index().rename(columns={"index": "item_id", "label": "class_idx"})
    train = ds["train"].to_pandas().reset_index().rename(columns={"index": "train_id", "label": "class_idx"})
    return train, test


def main():
    cfg = load_config()
    train, test = load_agnews(cfg)
    assert len(test) == 7600 and test["class_idx"].value_counts().eq(1900).all()
    for df in (train, test):
        df["text_raw"] = df["text"]
        df["text"] = df["text_raw"].map(clean_text)
        df["norm"] = df["text"].map(norm_for_dedup)
    n_changed = int((test["text"] != test["text_raw"]).sum())

    train_norms = set(train["norm"])
    test = test.sort_values("item_id")
    test["dup_in_test"] = test.duplicated("norm", keep="first")
    test["in_train"] = test["norm"].isin(train_norms)
    elig = test[~test["dup_in_test"] & ~test["in_train"]].copy()

    rng = np.random.default_rng(cfg["seed"])
    n_pi, n_ma = cfg["dataset"]["pilot_per_class"], cfg["dataset"]["main_per_class"]
    parts = []
    for c in range(4):
        sub = elig[elig["class_idx"] == c].sort_values("item_id")
        perm = rng.permutation(len(sub))
        sub = sub.iloc[perm].reset_index(drop=True)
        sub["perm_rank"] = np.arange(len(sub))
        pilot = sub.iloc[:n_pi].assign(set="pilot", split="pilot")
        main_ = sub.iloc[n_pi : n_pi + n_ma].assign(set="main")
        # alterna calib/teste ao longo da permutação -> 75/75 por classe
        main_["split"] = np.where(np.arange(len(main_)) % 2 == 0, "calib", "test")
        parts += [pilot, main_]
    items = pd.concat(parts, ignore_index=True)
    items["class_name"] = items["class_idx"].map(dict(enumerate(cfg["dataset"]["classes"])))
    cols = ["item_id", "class_idx", "class_name", "text_raw", "text", "set", "split", "perm_rank"]
    items = items[cols]
    assert items["item_id"].is_unique
    pilot = items[items["set"] == "pilot"].reset_index(drop=True)
    main_ = items[items["set"] == "main"].reset_index(drop=True)
    pilot.to_parquet(DATA / "items_pilot.parquet")
    main_.to_parquet(DATA / "items_main.parquet")

    # treino limpo (sem textos que aparecem no teste) para os respondentes clássicos do painel
    test_norms = set(test["norm"])
    tr = train[~train["norm"].isin(test_norms)][["train_id", "class_idx", "text"]]
    tr.to_parquet(DATA / "train_clean.parquet")

    info = {
        "test_rows": len(test),
        "test_modified_by_cleaning": n_changed,
        "dup_in_test": int(test["dup_in_test"].sum()),
        "test_in_train": int(test["in_train"].sum()),
        "eligible": len(elig),
        "pilot": len(pilot),
        "main": len(main_),
        "main_split": main_["split"].value_counts().to_dict(),
        "train_clean": len(tr),
        "sha256_main": hashlib.sha256(main_["item_id"].to_numpy().tobytes()).hexdigest()[:16],
    }
    (DATA / "data_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
