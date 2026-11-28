"""Passo 4.1 e 5: lê a probabilidade das letras A-D no 1º token de um LLM de chat.

Uso:
  python src/score_llm.py --model Qwen/Qwen3-32B-AWQ --system LLM --set main --conds all --rep R1
  python src/score_llm.py --model HuggingFaceTB/SmolLM2-360M-Instruct --system panel --set all --conds default
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import purge_model_cache, CLASS_COLS, DATA, PANEL, RESP, all_conditions, finalize_probs, get_condition, llm_prompt, load_config, set_seed

LETTERS = ["A", "B", "C", "D"]
ALLOW = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.jinja", "*.py", "*.tiktoken"]


def download(model_id: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, allow_patterns=ALLOW, ignore_patterns=["consolidated*", "original/*"])


def letter_token_ids(tok) -> dict[str, list[int]]:
    """Para cada letra, os ids de tokens únicos que a representam ('A', ' A', 'ĠA', '▁A')."""
    out = {}
    vocab = tok.get_vocab()
    for L in LETTERS:
        ids = set()
        for v in (L, " " + L):
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        for v in (L, "Ġ" + L, "▁" + L):
            if v in vocab:
                ids.add(vocab[v])
        out[L] = sorted(ids)
    flat = [i for v in out.values() for i in v]
    assert len(flat) == len(set(flat)) and all(out.values()), out
    return out


class LLMScorer:
    def __init__(self, model_id: str, quant: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        path = download(model_id)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(dtype=torch.bfloat16, device_map="cuda:0")
        if quant == "8bit":
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quant == "4bit":
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(path, **kw).eval()
        self.quant = quant
        self.letter_ids = letter_token_ids(self.tok)
        self.path = path

    def render(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        kw = dict(tokenize=False, add_generation_prompt=True)
        if "qwen3" in self.model_id.lower():
            kw["enable_thinking"] = False
        return self.tok.apply_chat_template(msgs, **kw)

    def score(self, rendered: list[str], batch_size: int) -> list[dict]:
        torch = self.torch
        res = []
        for s in range(0, len(rendered), batch_size):
            chunk = rendered[s : s + batch_size]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            # padding à esquerda: posições contadas só sobre tokens reais
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                try:
                    out = self.model(**enc, position_ids=pos, logits_to_keep=1)
                except TypeError:
                    out = self.model(**enc, position_ids=pos)
                logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            p = logp.exp()
            for b in range(len(chunk)):
                lp = {L: float(p[b, ids].sum()) for L, ids in self.letter_ids.items()}
                top = torch.topk(p[b], 5)
                res.append(
                    {
                        "letter_probs_raw": lp,
                        "raw_mass": sum(lp.values()),
                        "top5": [(self.tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(top.values, top.indices)],
                    }
                )
        return res


def run(scorer: LLMScorer, cfg, items: pd.DataFrame, conds, rep: str, system: str, out_path: Path, rep_cfg: dict):
    bs = rep_cfg["batch_size"]
    rows = []
    t0 = time.time()
    order = items.index.to_numpy()
    if rep_cfg.get("shuffle_seed") is not None:
        order = np.random.default_rng(rep_cfg["shuffle_seed"]).permutation(order)
    for cond in conds:
        its = items.loc[order]
        rendered = [scorer.render(llm_prompt(cfg, cond, t)) for t in its["text"]]
        scores = scorer.score(rendered, bs)
        for (_, it), r_txt, sc in zip(its.iterrows(), rendered, scores):
            raw = np.array([sc["letter_probs_raw"][L] for L in LETTERS])
            pos = raw / raw.sum()
            pc = np.zeros(4)
            for k, cls in enumerate(cond.pos_to_class):
                pc[cls] = pos[k]
            row = {
                "system": system,
                "model_id": scorer.model_id,
                "rep": rep,
                "cond_id": cond.cond_id,
                "template": cond.template,
                "labelset": cond.labelset,
                "order": cond.order,
                "item_id": int(it["item_id"]),
                "gold_class": int(it["class_idx"]),
                "raw_mass": float(sc["raw_mass"]),
                "letter_probs_raw": json.dumps(sc["letter_probs_raw"]),
                "top5": json.dumps(sc["top5"]),
                "batch_size": bs,
                "quant": scorer.quant,
                "prompt_hash": hashlib.sha256(r_txt.encode()).hexdigest()[:16],
            }
            row.update(dict(zip(CLASS_COLS, pc.tolist())))
            rows.append(row)
    rows = finalize_probs(rows)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path)
    print(f"[{system} {scorer.model_id} {rep}] {len(df)} linhas em {time.time()-t0:.0f}s -> {out_path.name}; "
          f"acc={df.y.mean():.3f} massa={df.raw_mass.mean():.3f}")
    return df


def load_items(which: str) -> pd.DataFrame:
    if which == "pilot":
        return pd.read_parquet(DATA / "items_pilot.parquet")
    if which == "main":
        return pd.read_parquet(DATA / "items_main.parquet")
    return pd.concat([pd.read_parquet(DATA / "items_pilot.parquet"), pd.read_parquet(DATA / "items_main.parquet")],
                     ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", required=True, help="LLM ou panel")
    ap.add_argument("--set", default="main", choices=["pilot", "main", "all"])
    ap.add_argument("--conds", default="all", choices=["all", "default"])
    ap.add_argument("--reps", default="R1")
    ap.add_argument("--quant", default="none")
    ap.add_argument("--delete-after", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    items = load_items(a.set)
    scorer = LLMScorer(a.model, a.quant)
    print("letter ids:", scorer.letter_ids)
    print("exemplo de prompt:\n" + scorer.render(llm_prompt(cfg, get_condition(cfg["conditions"]["default"], cfg), items.text[0])))
    for rep in a.reps.split(","):
        conds = all_conditions(cfg) if (a.conds == "all" and rep == "R1") else [get_condition(cfg["conditions"]["default"], cfg)]
        if a.system == "panel":
            out = PANEL / f"panel_{a.model.replace('/', '__')}.parquet"
        else:
            out = RESP / f"responses_{a.system}_{a.set}_{rep}.parquet"
        run(scorer, cfg, items, conds, rep, a.system, out, cfg["repetitions"][rep])
    if a.delete_after:  # disco apertado: apaga o modelo do cache depois de usar
        del scorer
        purge_model_cache(a.model)


if __name__ == "__main__":
    main()
