#!/bin/bash
# Depois do LLM principal: Laya principal -> painel -> análise. Um job de GPU por vez.
cd "$(dirname "$0")"
export HF_HOME=/scratch/pedrobacelar/hf_cache
P=/scratch/pedrobacelar/miniconda3/envs/tpconf/bin/python
while pgrep -u $(whoami) -f "score_llm[.]py --model Qwen" > /dev/null; do sleep 30; done
echo "== LAYA main $(date +%T)"
(cd src && $P score_laya.py --set main --reps R1,R2,R3 > ../outputs/logs/laya_main.log 2>&1); grep -E "^\[LAYA|Error" outputs/logs/laya_main.log
echo "== painel $(date +%T)"
./run_panel.sh
echo "== FIM $(date +%T)"
