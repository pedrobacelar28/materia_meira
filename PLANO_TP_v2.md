# Plano do TP — v2 (From Confidence Agreement to Reliable Measurement)

**Disciplina:** AI Measurement Science (DCC/UFMG) · **Autores:** Flávio Soriano, Pedro Bacelar Rigueira

> Revisão do `PLANO_TP.md` (v1, mantido intacto). Mesmo desenho científico (RQ1–RQ3, 16 condições, Rasch, Teoria G). Muda o que a máquina real e os testes impuseram, e o que já está implementado vira referência ao código. Decisões dos autores na seção **D**; política de execução e erros na seção **E**.

---

## 0. Ideia em 5 linhas (inalterada)

Comparamos a **confiança reportada** `c` de um **Jev-like (Laya)** e de um **LLM** no AG News (4 classes) com o **acerto** `y` e com uma **estimativa externa** `p̂ᴹᴹ = σ(θ − β)` de um Rasch cujos β vêm de um painel de outros modelos.
RQ1: `c` concorda com `p̂ᴹᴹ`? · RQ2: quem prevê melhor acertos/erros, são complementares? · **RQ3 (foco):** isso se mantém entre repetições e formas de perguntar?

## Mudanças em relação à v1

| # | v1 | v2 | Motivo |
|---|---|---|---|
| M1 | LLM = Llama-3.1-8B-Instruct (bf16) | LLM = **Qwen3-14B em NF4**, modo *thinking* desligado | Sem `HF_TOKEN` (Llama/Gemma são *gated*); decisão anterior de usar o maior Qwen que couber |
| M2 | GPU de 24 GB livre | GPU **compartilhada**: outro usuário ocupa ~11 GB (12 processos), sobram ~13 GB | Medido em 26/11 18h. Limita LLM e painel |
| M3 | Painel com gemma-2-2b/9b | gemma sai; entram **Falcon3-1B, Falcon3-7B, Phi-4-mini**; 7–8B em **8-bit** (bitsandbytes) | Sem token + memória (D2) |
| M4 | Laya: usar `probabilities` | Mesma coisa, mas **sem o arredondamento para 4 casas** que o pacote faz (patch em `round` no carregamento) | Com 4 casas, `p_gold` de erros confiantes vira 0 → `logit(p_gold)` satura em −13,8 e contamina o G-study (D3) |
| M5 | Limpeza de texto | + remoção de restos de tag HTML curtos (`<b>`) | Aparecem após `html.unescape` |
| M6 | `conditions.py` separado | Condições em `src/common.py` (`all_conditions`) | Simplificação |

O resto da v1 vale como está: piloto disjunto, não ajustar prompts olhando os 600 itens, IC 95% por bootstrap estratificado pareado, parar para os autores após o piloto.

---

## 1. Setup — **feito**

- Ambiente conda `tpconf` (Python 3.12.16) em `/scratch/pedrobacelar/miniconda3/envs/tpconf`; torch 2.11.0+cu128, transformers 5.24.1, laya 0.5.5, bitsandbytes 0.50.2. Versões em `requirements.txt`.
- Cache HF em `/scratch/pedrobacelar/hf_cache`. **Disco `/scratch` com 98% de uso (74 GB livres)**: modelos do painel são apagados do cache após uso (`--delete-after`).
- Quantização do LLM via bitsandbytes (NF4); AWQ descartado (X1).

## 2. Dados — **feito** (`src/data.py`, `data/data_info.json`)

7.600 itens de teste; limpeza alterou 3.966; 1 duplicata interna e 30 textos presentes no `train` removidos → 7.569 elegíveis. Piloto 100 (25/classe), principal 600 (150/classe), calib/teste 300/300 (75/75 por classe, alternando na permutação). `train_clean.parquet` (119.970, sem textos do teste) alimenta os respondentes clássicos.

## 3. Condições (16) — **feito** (`config.yaml`, `src/common.py`)

Inalteradas: T1–T4 × L1/L2 × O1/O2, padrão `T1-L1-O1`, mesmo prompt de múltipla escolha.

## 4. Confiança dos protagonistas

Por resposta: `p_World…p_SciTech` (já na ordem canônica), `p_gold`, `c = max`, `y`, `chosen_class` (empate → menor índice), `raw_mass` (LLM), `prompt_hash`.

### 4.1 LLM — `src/score_llm.py` (escrito, ainda não rodado)

- `apply_chat_template(add_generation_prompt=True, enable_thinking=False)`; Qwen3 não insere data, então o prompt é estável.
- Um *forward*, logits da última posição em fp32, `P(letra)` = soma dos tokens de 1 posição que representam a letra (`A`, ` A`, `ĠA`, `▁A`), `raw_mass`, renormalização, letra → classe.
- *Padding* à esquerda. **A fazer:** teste "sozinho × em batch dá o mesmo argmax" e massa A–D ≥ 0,90 em itens do `train`.
- **Reserva:** `Qwen/Qwen3-8B` em 8-bit (D1).

### 4.2 Laya — `src/score_laya.py` (testado em 20 itens do `train`)

- `laya.load("convaiinnovations/laya")` (421M parâmetros, ModernBERT). Pergunta `choice` com `instructions` = template e `criteria` = rótulos na ordem da condição (lista funciona; dict com descrições vazias também).
- Resultado do teste: acurácia 0,95 (19/20) em T1-L1-O1 e T1-L1-O2; ~0,07 s por 20 itens.
- O checkpoint aplica **temperatura própria** (`choice:3-5`, T = 1,76) e não tem `binning_map`, logo `answer_confidence = max(probabilities)`. Essa é a confiança "reportada" do sistema e é a que usamos.
- O pacote reordena opções internamente e desfaz a permutação (`unpermute_probs`); a ordem exibida ainda muda levemente as probabilidades (0,9894 × 0,9908 no teste), então a faceta *ordem* continua fazendo sentido para o Laya.

### 4.3 Repetições

R1 e R2 idênticas (batch 16); R3 com batch 7 e itens embaralhados (seed 31). Só na condição padrão.

## 5. Painel (~20 respondentes) — `src/score_panel.py` + `score_llm.py --system panel`

| Tipo | Respondentes |
|---|---|
| LLMs ≤ 4B (bf16) | SmolLM2-360M, SmolLM2-1.7B, OLMo-2-1B, Falcon3-1B, granite-3.3-2b, Falcon3-3B, Phi-3.5-mini, Phi-4-mini |
| LLMs 7–8B (8-bit) | Mistral-7B-v0.3, OLMo-2-7B, Falcon3-7B, granite-3.3-8b |
| NLI zero-shot | bart-large-mnli, deberta-v3-base-zeroshot-v2.0 |
| Clássicos | TF-IDF+LR com 10/50/200/1.000 por classe; NB com 50; MiniLM+LR com 50 |

20 respondentes. Nenhum Qwen nem ModernBERT. Exclusão do Rasch: acurácia < 0,35 no piloto.

## 6. Piloto (100 itens) — inalterado

Mesmas checagens da v1 (massa A–D ≥ 0,90; acurácia padrão entre ~0,60 e ~0,90; ≤ 40% de itens que todo o painel acerta/erra). **Alerta antecipado:** o Laya já deu 0,95 no `train`; se o LLM também passar de 0,90, cai no caso "teto" da v1 a decisão é aceitar e discutir como limitação (D4). Resumo em `NOTAS.md`; **sem parada** (seção E).

## 7. Coleta principal — inalterada

## 8. Rasch — **implementado e testado** (`src/rasch.py`)

JML com L2 (prior N(0, 3²)) via L-BFGS com gradiente analítico, β centrado; θ do protagonista por MAP com o mesmo prior fraco (necessário se o protagonista acertar os 300 itens de calibração). Teste em dados simulados: corr(β̂, β) > 0,9 e θ recuperado com erro < 0,4. Infit/outfit como diagnóstico.

## 9. Análises — núcleo **implementado e testado** (`src/metrics.py`, `src/gtheory.py`)

- Métricas vetorizadas sobre réplicas (Brier, NLL, AUROC com empates, ECE 15 bins, Spearman) conferidas contra sklearn/scipy; bootstrap estratificado por classe com índices compartilhados entre sistemas.
- G-study: ANOVA de efeitos aleatórios para `i × t × l × o` com 1 obs/célula; recupera componentes conhecidos em simulação (erro relativo < 5%); G ≥ Φ verificado; ICC/teste–reteste via `icc_from_ir`.
- Identidade usada no relatório (testada): dentro de um sistema, Spearman(`c`, `p̂ᴹᴹ`) = Spearman(`c`, −β).
- **Falta:** `analysis.py` (RQ1, RQ2, RQ3 a–d, taxa de inversão, *leave-one-model-out*), figuras e `RELATORIO.md`. Seções 9–10 da v1 valem sem mudança.

## 11. Checklist

- [x] 1. Setup (sem `HF_TOKEN`; GPU compartilhada)
- [x] 2. Dados
- [x] 3–4. Scorers do Laya e do LLM (Qwen3-14B NF4, ver X1 em NOTAS)
- [x] 5. Painel (20 respondentes, 19 no Rasch)
- [x] 6. Piloto → resumo em NOTAS.md
- [x] 7. Coleta principal
- [x] 8. Rasch (código + teste em simulação)
- [x] 9. Análises (`analysis.py`)
- [x] 10. Figuras, tabelas, `RELATORIO.md`
- [x] Autores classificam os casos divergentes (30/11; principal + secundária, X10)

---

## D. Decisões (respondidas pelos autores em 26/11)

| # | Decisão |
|---|---|
| **D1** | LLM protagonista = Qwen3 14B, *thinking* desligado. Executado como **`Qwen/Qwen3-14B` em 4-bit NF4** (bitsandbytes), porque o AWQ exigia trocar o torch (X1 em `NOTAS.md`). |
| **D2** | Painel da seção 5 aprovado (sem gemma; 7–8B em 8-bit). |
| **D3** | Laya com probabilidades **sem** o arredondamento de 4 casas. |
| **D4** | Teto de acurácia: **aceitar e discutir como limitação** (não sobre-amostrar itens difíceis; a população de itens não muda). |

## E. Execução autônoma e política de erros

Os autores autorizaram rodar tudo de ponta a ponta (piloto → coleta principal → Rasch → análises → relatório) **sem parar** após o piloto. Regras:

1. O resumo do piloto vai para `NOTAS.md`; se uma checagem falhar, aplica-se a ação já prevista na tabela da seção 6 (ajuste da última linha do prompt, LLM reserva, mais respondentes) **antes** de olhar os 600 itens principais.
2. Qualquer erro (OOM, modelo indisponível, API diferente, falha de convergência) é resolvido pelo agente com a alternativa mais próxima do desenho original e registrado em `NOTAS.md` na seção **Desvios**, com: o que falhou, o que foi feito, e se afeta a interpretação.
3. Respondente do painel que não carregar/rodar é substituído por outro de porte parecido e fora das famílias Qwen/ModernBERT; se não houver, segue sem ele (mínimo de 15 respondentes no Rasch).
4. GPU compartilhada: em OOM, reduzir o batch (o resultado não muda, só o tempo); R3 continua com batch 7.
5. Os autores só são avisados no fim, com a lista de desvios.
