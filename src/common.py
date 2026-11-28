"""Utilidades compartilhadas: caminhos, config, seeds, limpeza de texto, condições."""
from __future__ import annotations

import html
import itertools
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
RESP = OUT / "responses"
PANEL = OUT / "panel"
RES = OUT / "results"
FIG = OUT / "figures"
for _d in (DATA, RESP, PANEL, RES, FIG):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", "/scratch/pedrobacelar/hf_cache")

CLASS_COLS = ["p_World", "p_Sports", "p_Business", "p_SciTech"]


def purge_model_cache(model_id: str) -> None:
    """Apaga um modelo do cache HF. Nesta versão do hub os pesos ficam em hub/blobs e o
    diretório do modelo só tem links; por isso apagamos também os alvos dos links."""
    import shutil

    d = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model_id.replace("/", "--"))
    if not d.exists():
        return
    for p in d.rglob("*"):
        if p.is_symlink():
            t = p.resolve()
            if t.is_file():
                t.unlink()
    shutil.rmtree(d, ignore_errors=True)


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except ImportError:
        pass


_BACKSLASH = re.compile(r"\\+")
_SPACES = re.compile(r"\s+")


def clean_text(t: str) -> str:
    t = t.replace("#39;", "'").replace("#36;", "$").replace("quot;", '"')
    t = t.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    t = _BACKSLASH.sub(" ", t)
    t = html.unescape(t)
    t = re.sub(r"<[^>]{1,20}>", " ", t)  # restos de tags HTML como <b>
    return _SPACES.sub(" ", t).strip()


def norm_for_dedup(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return _SPACES.sub(" ", t).strip()


@dataclass(frozen=True)
class Condition:
    cond_id: str
    template: str
    labelset: str
    order: str
    instruction: str
    labels_canonical: tuple  # nomes na ordem canônica das classes
    order_idx: tuple  # classe canônica exibida em A, B, C, D

    @property
    def shown_labels(self) -> list[str]:
        return [self.labels_canonical[c] for c in self.order_idx]

    @property
    def pos_to_class(self) -> list[int]:
        return list(self.order_idx)


def all_conditions(cfg: dict | None = None) -> list[Condition]:
    cfg = cfg or load_config()
    c = cfg["conditions"]
    out = []
    for t, l, o in itertools.product(c["templates"], c["labelsets"], c["orders"]):
        out.append(
            Condition(
                cond_id=f"{t}-{l}-{o}",
                template=t,
                labelset=l,
                order=o,
                instruction=c["templates"][t],
                labels_canonical=tuple(c["labelsets"][l]),
                order_idx=tuple(c["orders"][o]),
            )
        )
    return out


def get_condition(cond_id: str, cfg: dict | None = None) -> Condition:
    return {c.cond_id: c for c in all_conditions(cfg)}[cond_id]


def llm_prompt(cfg: dict, cond: Condition, text: str) -> str:
    opts = cond.shown_labels
    return cfg["llm_prompt"].format(
        instruction=cond.instruction, text=text, opt_A=opts[0], opt_B=opts[1], opt_C=opts[2], opt_D=opts[3]
    )


def finalize_probs(df_rows: list[dict]) -> list[dict]:
    """Recebe linhas com p_<classe> e gold_class; adiciona p_gold, c, chosen_class, y."""
    for r in df_rows:
        p = np.array([r[k] for k in CLASS_COLS], dtype=float)
        ch = int(np.argmax(p))  # empate -> menor índice canônico
        r["p_gold"] = float(p[r["gold_class"]])
        r["c"] = float(p[ch])
        r["chosen_class"] = ch
        r["y"] = int(ch == r["gold_class"])
    return df_rows
