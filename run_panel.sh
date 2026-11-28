#!/bin/bash
# Roda os respondentes do painel (condição padrão, piloto+principal). Continua se um falhar.
cd "$(dirname "$0")/src"
export HF_HOME=/scratch/pedrobacelar/hf_cache
P=/scratch/pedrobacelar/miniconda3/envs/tpconf/bin/python
LOG=../outputs/logs; mkdir -p $LOG
$P - <<'PY' > $LOG/panel_list.txt
from common import load_config
for m, q in load_config()["panel"]["llms"]: print(m, q)
PY
while read m q; do
  out=../outputs/panel/panel_${m//\//__}.parquet
  [ -f "$out" ] && { echo "pula $m"; continue; }
  echo "== $m ($q) $(date +%T)"
  $P score_llm.py --model "$m" --system panel --set all --conds default --quant "$q" --delete-after > $LOG/panel_${m//\//__}.log 2>&1 \
    && grep -E "^\[panel" $LOG/panel_${m//\//__}.log || { echo "FALHOU $m"; grep -E "Error" $LOG/panel_${m//\//__}.log | tail -1 | cut -c1-200; }
  $P -c "from common import purge_model_cache as p; p('$m')"   # disco cheio: apaga mesmo se falhar
done < $LOG/panel_list.txt
echo "== não-LLM $(date +%T)"
$P score_panel.py > $LOG/panel_classicos.log 2>&1 && grep -E "^\[panel" $LOG/panel_classicos.log || tail -5 $LOG/panel_classicos.log
echo FIM
