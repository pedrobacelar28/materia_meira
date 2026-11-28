"""Teste de fumaça do scorer de LLM em itens do train (nunca do piloto/principal).

Checa: ids das letras, massa em A-D, mesmo argmax sozinho x em batch, acurácia grosseira.
Uso: python src/smoke_llm.py MODEL_ID [quant] [n]
"""
import sys

import numpy as np
import pandas as pd

from common import DATA, all_conditions, llm_prompt, load_config
from score_llm import LETTERS, LLMScorer

model_id = sys.argv[1]
quant = sys.argv[2] if len(sys.argv) > 2 else "none"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
cfg = load_config()
tr = pd.read_parquet(DATA / "train_clean.parquet").sample(n, random_state=7)
sc = LLMScorer(model_id, quant)
print("letter ids:", sc.letter_ids)
for cond in [c for c in all_conditions(cfg) if c.cond_id in ("T1-L1-O1", "T4-L2-O2")]:
    r = [sc.render(llm_prompt(cfg, cond, t)) for t in tr.text]
    b = sc.score(r, 8)
    s1 = sc.score(r[:6], 1)
    am_b = [int(np.argmax([x["letter_probs_raw"][L] for L in LETTERS])) for x in b[:6]]
    am_1 = [int(np.argmax([x["letter_probs_raw"][L] for L in LETTERS])) for x in s1]
    dmax = max(abs(x["letter_probs_raw"][L] - y["letter_probs_raw"][L]) for x, y in zip(b[:6], s1) for L in LETTERS)
    pred = [cond.pos_to_class[int(np.argmax([x["letter_probs_raw"][L] for L in LETTERS]))] for x in b]
    mass = np.array([x["raw_mass"] for x in b])
    print(f"{cond.cond_id}: massa média={mass.mean():.3f} min={mass.min():.3f} acc={np.mean(np.array(pred)==tr.class_idx.values):.2f} "
          f"argmax lote==sozinho: {am_b==am_1} (máx |Δp|={dmax:.2e}); top5 ex.: {b[0]['top5']}")
