# NOTAS — registro de execução

## 2026-11-26

**Passo 1 (setup).** Env conda `tpconf` (Py 3.12.16), torch 2.11.0+cu128, transformers 5.24.1, laya 0.5.5. `requirements.txt` com `pip freeze`. Sem `HF_TOKEN`. GPU RTX 4090 compartilhada: ~11 GB ocupados por outro usuário. `/scratch` a 98%.

**Passo 2 (dados).** Ver `data/data_info.json`: 7.569 elegíveis (1 duplicata interna, 30 no train), piloto 100, principal 600 (300 calib / 300 teste). Decisão: limpeza também remove restos de tags HTML curtas (`<[^>]{1,20}>`).

**Testes.** `pytest tests/` → 8 passaram (limpeza, condições, G-study em simulação, Rasch em simulação, métricas contra sklearn/scipy, identidade de Spearman, bootstrap estratificado).

**Passo 4.2 (Laya, teste em 20 itens do train).** Formato que funcionou: `{"topic": {"type": "choice", "instructions": <template>, "criteria": [rótulos na ordem]}}`; saída em `answers.topic.probabilities` (dict rótulo→prob). Acurácia 0,95 em T1-L1-O1 e T1-L1-O2. Checkpoint: 421M parâmetros, bf16, temperatura `choice:3-5` = 1,76, sem `binning_map`. O pacote arredonda probabilidades para 4 casas; `score_laya.py` desliga isso (D3, aprovado).

**Passo 4.1 (LLM).** Primeira tentativa (Qwen3-32B-AWQ) interrompida; ver D1 e X1–X2 abaixo.

**Decisões dos autores (26/11, ~18h).** D1 Qwen 14B; D2 painel aprovado; D3 Laya sem arredondamento; D4 aceitar teto de acurácia como limitação. Execução autônoma até o fim (seção E do `PLANO_TP_v2.md`).

## Desvios (resolvidos pelo agente, seção E)

- **X1 — Quantização do LLM.** `Qwen3-14B-AWQ` exige `gptqmodel`; a versão atual pede torch ≥ 2.15 e compilação (o pip começou a trocar o torch 2.11 do ambiente; interrompido, torch intacto). Usado o **mesmo modelo, `Qwen/Qwen3-14B`, quantizado em 4-bit NF4 pelo bitsandbytes** (double quant, cômputo em bf16), ~10 GB. Efeito: quantização diferente da AWQ; ambas são 4-bit pós-treino. O download do AWQ foi apagado.
- **X2 — Download parcial do Qwen3-32B-AWQ apagado** (13 GB) com o disco `/scratch` a 100% (33 GB livres e caindo; disco compartilhado).
- **X3 — Cache do HF.** Nesta versão do `huggingface_hub` os pesos ficam em `hub/blobs/` e o diretório do modelo só tem links; apagar o diretório não liberava espaço (chegou a 6 GB livres). Criado `purge_model_cache` (apaga também os alvos) e removidos os blobs órfãos (~48 GB).
- **X4 — OOM no painel.** A primeira rodada do painel coincidiu com o Qwen na GPU (compartilhada com outro usuário, ~11 GB): 6 respondentes deram OOM. Passou-se a usar **um job de GPU por vez**; o painel é refeito depois da coleta dos protagonistas (resultados não mudam, só a ordem de execução).
- **X5 — Padding.** Adicionados `position_ids` explícitos com padding à esquerda. Teste: em fp32 lote × sozinho dá |Δp| ≤ 2e-6; em bf16 (SmolLM2-360M) até 0,03 por arredondamento numérico — é a variação que a R3 mede. No Qwen NF4, lote × sozinho: |Δp| ≤ 7e-12 no teste de fumaça.
- **X6 — `tabulate`** instalado para as tabelas Markdown.

## Piloto (100 itens)

| Checagem | LLM (Qwen3-14B NF4) | Laya | Esperado |
|---|---|---|---|
| Massa em A–D | 1,000 em todas as 16 condições | — | ≥ 0,90 ✓ |
| Acurácia, 16 condições | 0,86–0,90 (padrão 0,86) | 0,95–0,97 (padrão 0,96) | 0,60–0,90: Laya acima → D4 (aceito) |
| R1 × R2 | idênticas (Δp = 0) | idênticas | ✓ |
| R1 × R3 | 0 trocas; máx \|Δp_gold\| = 0,17 | 0 trocas; máx 0,025 | — |

Observação: o Qwen é quase binário — 95,5% das respostas com `c` > 0,999 e 73% dos erros com `p_gold` < 1e-6. Com o recorte em [1e-6, 1−1e-6] do plano, `logit(p_gold)` fica concentrado em ±13,8 para o LLM; isso pesa no G-study e será discutido no relatório. Nenhum prompt foi alterado.
Painel: checagem de itens que todos acertam/erram feita após a rodada do painel (abaixo).
- **X7 — Figura 5.** No ECE o IC percentil às vezes não contém a estimativa pontual (viés positivo do ECE no bootstrap); o gráfico passou a desenhar o IC como segmento. Anotado no relatório.
- **X8 — D-study estendido.** O plano pedia só templates (1 conjunto de rótulos); como o gargalo do LLM é i × rótulos, o relatório também traz G com 2–4 conjuntos de rótulos (conta feita sobre os mesmos componentes; não é nova coleta).
- **X9 — Taxa de inversão.** O IC da taxa vem de reamostrar as 16 condições (a taxa já agrega as 1.000 reamostragens de itens). Na RQ1/RQ2, θ é reestimado em cada réplica com itens de calibração reamostrados; β fica fixo (a incerteza de β é avaliada pelo leave-one-model-out).
- **X10 — Classificação dos casos divergentes.** O plano previa uma categoria C1–C4 por caso, dada pelos autores. Na execução (30/11), cada caso recebeu uma categoria principal e uma secundária opcional. Dois ajustes de coerência foram feitos depois da passada (item 1513 e C1 nos erros do LLM 3422, 5127 e 1226). `analysis.py` agora reaproveita essa classificação ao regenerar `casos_divergentes.csv`.

## Coleta principal e análise (26/11, 18:40–19:35)

- LLM: R1 9.600 linhas (acc 0,863 média das 16 condições), R2 = R1 padrão bit a bit, R3 1 troca. Laya: R1 9.600 (acc 0,922), R2 = R1, R3 1 troca.
- Painel: 20 respondentes rodaram sem falha na segunda rodada; SmolLM2-360M excluído do Rasch (acc 0,19 no piloto) → 19. Itens que todo o painel acerta: 27% no piloto, 24,8% no principal (≤ 40% ✓); que todos erram: 1% / 0,8%.
- `analysis.py` completo (~1,5 min). Resultados em `RELATORIO.md`.
- Cache do `Qwen/Qwen3-14B` (~29 GB) mantido para eventual nova rodada; pode ser apagado com `purge_model_cache('Qwen/Qwen3-14B')`.
