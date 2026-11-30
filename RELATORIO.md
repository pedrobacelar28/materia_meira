# From Confidence Agreement to Reliable Measurement — Relatório

**AI Measurement Science (DCC/UFMG)** · Flávio Soriano, Pedro Bacelar Rigueira · execução de 26/11/2026

Sistemas: **Laya** (`convaiinnovations/laya`, ModernBERT-large + cabeça, 421M, *Jev-like*) e **LLM** (`Qwen/Qwen3-14B`, 4-bit NF4, sem *thinking*). AG News, 600 itens principais (300 calibração / 300 teste), 16 condições (4 templates × 2 rótulos × 2 ordens), 3 repetições na condição padrão `T1-L1-O1`. Referência externa: Rasch com β calibrado por um painel de 19 respondentes. Todo intervalo é IC 95% por bootstrap percentil (1.000 réplicas, itens reamostrados dentro da classe, mesmas réplicas para os dois sistemas). Desenho em `PLANO_TP_v2.md`; desvios em `NOTAS.md`.

## Resumo

- **RQ1.** As duas confianças ordenam os itens de forma parecida com a dificuldade do painel (Spearman 0,63 Laya; 0,60 LLM). No **nível**, o Laya concorda com a referência (diferença média −0,006 [−0,037; 0,028]); o LLM fica **+0,143 [0,112; 0,176] acima**, e +0,49 nos erros.
- **RQ2.** No Laya, `c` e `p̂ᴹᴹ` preveem acertos igualmente bem (diferenças de Brier e AUROC com IC contendo 0) e são **complementares** na regressão. No LLM, `c` é quase binária (`c` médio 0,992) e **`p̂ᴹᴹ` é muito melhor** (Brier 0,060 × 0,150; AUROC 0,965 × 0,806); `c` não acrescenta informação a `p̂ᴹᴹ`.
- **RQ3.** Repetir a execução quase não muda nada (ICC ≥ 0,9998). Variar a forma de perguntar muda bem mais o LLM: **G = 0,66 (LLM) × 0,91 (Laya) numa condição**, diferença −0,245 [−0,313; −0,183]. A fonte é a **interação item × conjunto de rótulos** (20% da variância no LLM), não o template (≈1%). As conclusões sobre calibração (ECE, Brier) e acurácia **não se invertem** entre condições (taxa ≤ 0,002); a de AUROC é **frágil** (taxa 0,22 [0,14; 0,30]).

## 1. Descritivas

| | Laya | LLM |
|---|---|---|
| Acurácia, padrão (300 itens de teste) | 0,920 [0,890; 0,950] | 0,843 [0,807; 0,883] |
| Acurácia nas 16 condições (600 itens) | 0,920–0,933 | 0,793–0,883 |
| `c` médio (16 condições) | 0,908 | 0,995 |
| Itens que trocam de resposta entre as 16 condições | 7,2% | 22,5% |
| Massa do LLM em A–D | — | 1,000 em todas as condições |

**Posição × classe.** O LLM escolhe a posição D em 20,7% das vezes na ordem O1 e a posição A em 19,6% em O2; nos dois casos, é a opção *Sci/Tech*. *Business* recebe 28,7% (C, O1) e 30,6% (B, O2). O desvio acompanha a **classe**, não a posição. O Laya fica entre 24% e 26% em todas as posições. Tabela: `outputs/results/descritivas.md`.

**Painel / Rasch** (`painel.md`). 20 respondentes. O SmolLM2-360M foi excluído por acurácia de 0,19 no piloto, deixando 19 no Rasch, com acurácia de 0,60 a 0,89 nos itens principais. Dos 600 itens, 24,8% são acertados por todos (critério ≤ 40% ✓) e 0,8% são errados por todos. A correlação entre β e a taxa de erro do painel é 0,95. *Outfit* dos itens: mediana 0,55, com 2% acima de 2. O respondente de pior ajuste é o TF-IDF com 10 exemplos por classe (outfit 1,65). θ do Laya = 3,59 [3,14; 4,18]; θ do LLM = 2,64 [2,36; 2,95].

## 2. RQ1 — `c` concorda com `p̂ᴹᴹ`?

300 itens de teste, condição padrão (`rq1_rq2.md`, `tercis.md`, Figura 3).

| | Laya | LLM |
|---|---|---|
| Spearman(`c`, `p̂ᴹᴹ`) | 0,628 [0,550; 0,698] | 0,604 [0,526; 0,662] |
| mean \|`c` − `p̂ᴹᴹ`\| | 0,085 [0,071; 0,103] | 0,146 [0,117; 0,178] |
| mean(`c` − `p̂ᴹᴹ`) | −0,006 [−0,037; 0,028] | **0,143 [0,112; 0,176]** |
| … só acertos | −0,008 [−0,033; 0,020] | 0,079 [0,058; 0,101] |
| … só erros | 0,017 [−0,157; 0,213] (n = 24) | **0,492 [0,389; 0,584]** (n = 47) |
| … tercil fácil / médio / difícil de β | −0,03 / −0,03 / +0,04 | +0,02 / +0,07 / **+0,35** |

Como `p̂ᴹᴹ` depende só de β dentro de um sistema, o Spearman diz que os dois sistemas ordenam os itens de forma semelhante à ordenação do painel por dificuldade. A diferença está no nível. A confiança do Laya coincide, em média, com a chance de acerto prevista pelo Rasch. O LLM é excessivamente confiante, sobretudo nos itens difíceis, onde acerta 54% com `c` médio de 0,98. Parte do excesso em itens difíceis é mecânica, porque com 4 classes `c` ≥ 0,25. No LLM, porém, o efeito é muito maior que esse piso.

![c vs p̂MM](outputs/figures/fig3_c_vs_pmm.png)

## 3. RQ2 — quem prevê melhor acertos e erros

| | Laya `c` | Laya `p̂ᴹᴹ` | LLM `c` | LLM `p̂ᴹᴹ` |
|---|---|---|---|---|
| Brier | 0,055 [0,038; 0,074] | 0,059 [0,040; 0,079] | 0,150 [0,113; 0,187] | 0,060 [0,045; 0,078] |
| NLL | 0,194 [0,144; 0,252] | 0,213 [0,147; 0,293] | 1,714 [1,268; 2,171] | 0,203 [0,167; 0,248] |
| AUROC | 0,883 [0,816; 0,940] | 0,848 [0,738; 0,936] | 0,806 [0,749; 0,859] | 0,965 [0,942; 0,983] |
| ECE | 0,028 [0,026; 0,062]* | 0,025 [0,027; 0,072]* | 0,152 [0,116; 0,189] | 0,070 [0,056; 0,101] |

\* No ECE, o bootstrap tende a dar valores maiores que o da amostra original, então o IC percentil pode não conter a estimativa pontual.

**Diferenças pareadas `c` − `p̂ᴹᴹ`:**
- **Laya:** Brier −0,004 [−0,022; 0,013]; AUROC +0,036 [−0,095; 0,174]. Os dois preditores são equivalentes.
- **LLM:** Brier +0,089 [0,061; 0,119]; NLL +1,51 [1,07; 1,95]; AUROC −0,159 [−0,225; −0,097]. `p̂ᴹᴹ` é melhor em todas as métricas.

**Entre sistemas** (`c` do Laya − `c` do LLM; `entre_sistemas.md`):
- ECE −0,124 [−0,149; −0,068];
- Brier −0,095 [−0,126; −0,064];
- AUROC +0,077 [0,003; 0,152];
- acurácia +0,077 [0,040; 0,110].

**Complementaridade** (`y ~ logit(c) + logit(p̂ᴹᴹ)`; `complementaridade.md`):
- **Laya:** os dois coeficientes são diferentes de 0: `c` 1,05 [0,53; 1,80] e `p̂ᴹᴹ` 0,53 [0,13; 1,08]. Cada sinal traz informação que o outro não tem.
- **LLM:** só `p̂ᴹᴹ` conta (1,94 [1,47; 2,93]). `c` fica em 0,07 [−0,13; 0,24], porque está quase sempre saturada em 1 (95% das respostas com `c` > 0,999).

**Tercis de divergência** \|`c` − `p̂ᴹᴹ`\|. No tercil de maior divergência, o Laya acerta 76%, com Brier de `c` 0,157 × 0,170 de `p̂ᴹᴹ`. O LLM acerta 57%, com Brier de `c` 0,423 × 0,150 de `p̂ᴹᴹ`. É nesse tercil que a confiança do LLM falha.

**Casos divergentes.** `outputs/results/casos_divergentes.csv` traz os 20 itens de maior divergência por sistema, classificados manualmente em categoria principal e secundária (C1 confiança inadequada · C2 limite da referência · C3 item ambíguo · C4 gabarito provavelmente errado). A causa principal está no item (C3/C4) em 16 dos 20 casos do Laya e em 18 dos 20 do LLM; C2 é principal num único caso. Os 19 erros do LLM nessa lista levam C1: o Qwen erra itens ambíguos ou mal rotulados com `c` ≈ 1. Isso confirma a leitura do AUROC de 0,965 de `p̂ᴹᴹ`: os erros do Qwen se concentram em itens que o painel também erra, e o que falha é a confiança, não a referência. Detalhes em `RESULTADOS_E_CONCLUSOES.md`, seção 6.

![confiabilidade](outputs/figures/fig4_confiabilidade.png)

## 4. RQ3 — Confiabilidade

### (a) G-study

Escore `logit(p_gold)` na R1, desenho cruzado `i × t × l × o` com 600 × 4 × 2 × 2 células. Em cada sistema, 1 componente negativo foi truncado em 0. Tabelas: `gstudy_componentes.md`, `gstudy_coeficientes.md`.

| % da variância | Laya | LLM |
|---|---|---|
| item (i) | 89,3 | 66,1 |
| i × template | 0,7 | 1,0 |
| **i × rótulos** | 6,0 | **19,6** |
| i × ordem | 0,8 | 3,0 |
| outras interações com i | 1,2 | 5,7 |
| resíduo (i×t×l×o, e) | 0,2 | 4,2 |
| facetas sem i | 1,8 | 0,4 |

| | G (1 condição) | Φ (1 condição) | G (4×2×2) | Φ (4×2×2) |
|---|---|---|---|---|
| Laya | 0,909 [0,890; 0,924] | 0,893 [0,871; 0,910] | 0,959 [0,949; 0,966] | 0,950 [0,939; 0,959] |
| LLM | 0,664 [0,596; 0,726] | 0,661 [0,592; 0,722] | 0,836 [0,788; 0,877] | 0,835 [0,786; 0,876] |
| LLM − Laya | −0,245 [−0,313; −0,183] | −0,232 [−0,300; −0,169] | −0,122 [−0,170; −0,081] | −0,115 [−0,164; −0,073] |

Nota de interpretação: no LLM, `logit(p_gold)` está concentrado nos extremos do recorte (±13,8) porque `p_gold` fica abaixo de 1e-6 ou acima de 1 − 1e-6 na maioria das respostas. O G-study do LLM mede, na prática, a estabilidade do **acerto** entre condições, mais do que a de uma confiança graduada.

![componentes](outputs/figures/fig1_componentes.png)

### (b) D-study

Pergunta do plano: quantos templates são necessários, com 1 conjunto de rótulos, para chegar a 0,80?
- **Laya:** 1 template já passa de 0,80 (G = 0,909).
- **LLM:** nenhum número de 1 a 20 chega a 0,80. A curva satura perto de 0,70 com 1 ordem e de 0,73 com 2 ordens. Template quase não contribui variância; o gargalo é i × rótulos, que mais templates não reduzem.

Extensão (não prevista no plano, motivada pelo resultado acima), com **2 conjuntos de rótulos**:
- o LLM chega a 0,80 com 3 templates e 1 ordem, ou com 1 template e 2 ordens;
- só variando rótulos (1 template, 1 ordem), G = 0,66 / 0,78 / 0,82 com 1 / 2 / 3 conjuntos.

![D-study](outputs/figures/fig2_dstudy.png)

### (c) Teste–reteste (`reteste.md`)

R1 e R2 são **bit a bit idênticas** nos dois sistemas. A R3 (lote 7, itens embaralhados) troca **1 resposta em 600** em cada sistema. A maior diferença de probabilidade é 0,055 no Laya e 0,354 no LLM (NF4 em bf16 é sensível ao formato do lote). ICC(A,1) = 0,9999 (Laya) e 0,9998 (LLM).

### (d) Nível das conclusões

As métricas foram recalculadas em cada condição (θ reestimado, β fixo) × 1.000 reamostragens. Arquivos: `metricas_por_condicao.md`, `variacao_entre_condicoes.md`, Figura 5.

| Métrica (`c`) | Sinal de referência | Taxa de inversão | Condições invertidas na amostra completa |
|---|---|---|---|
| ECE | Laya melhor | **0,001 [0,000; 0,002]** | 0/16 |
| Brier | Laya melhor | 0,000 [0,000; 0,000] | 0/16 |
| Acurácia | Laya melhor | 0,002 [0,001; 0,003] | 0/16 |
| AUROC | Laya melhor | **0,22 [0,14; 0,30]** | 2/16 |

O IC da taxa vem da reamostragem das 16 condições.

**Variação entre condições** (coeficiente de variação):
- **LLM:** ECE 0,158 e Brier 0,164, contra AUROC 0,032.
- **Laya:** ECE 0,283, mas com valores absolutos pequenos (0,015–0,055); Brier 0,040; AUROC 0,015.

**Estabilidade da referência** (*leave-one-model-out*, 19 refits; `lomo_resumo.md`): nenhuma métrica de RQ1/RQ2 muda de sinal. As faixas são estreitas; por exemplo, o Spearman do LLM vai de 0,54 a 0,64, e o Brier de `p̂ᴹᴹ` de 0,058 a 0,063.

![por condição](outputs/figures/fig5_por_condicao.png)

## 5. Hipóteses

| Hipótese | Estimativa [IC 95%] | Leitura |
|---|---|---|
| H1: repetir quase não muda (ICC ≈ 1) | ICC(A,1) 0,9999 Laya; 0,9998 LLM; R1 = R2 bit a bit | **Confirmada** |
| H2: G_LLM < G_Laya | −0,245 [−0,313; −0,183] (1 condição) | **Confirmada**; vem da interação item × rótulos, não do template |
| H3a: no LLM, Φ bem abaixo de G | Φ 0,661 × G 0,664 | **Não confirmada**: efeitos principais das facetas são desprezíveis |
| H3b: ECE/Brier variam mais que AUROC entre condições | CV no LLM: ECE 0,16, Brier 0,16, AUROC 0,03 | **Confirmada no LLM**; no Laya só o ECE varia, em valores pequenos |
| H4: taxa de inversão | ECE 0,001 [0,000; 0,002]; AUROC 0,22 [0,14; 0,30] | "Laya mais calibrado" é **robusta**; "Laya discrimina melhor" é **frágil** |

## 6. Limitações

- **Um dataset**, quatro classes, notícias em inglês. **Teto de acurácia** do Laya (0,92) deixa só 24 erros no teste; os ICs das métricas dele, em erros, são largos (decisão D4).
- **LLM quantizado** (NF4, não AWQ; X1 em `NOTAS.md`) e **sem *thinking***. Outro tamanho ou outra quantização pode mudar o nível de confiança.
- A confiança do LLM é a **probabilidade do 1º token**, quase binária. Isso domina RQ2 e o G-study do LLM.
- **Rasch supõe unidimensionalidade**. O painel não é amostra aleatória de modelos e é dominado por LLMs pequenos e classificadores clássicos. β incorpora o que esse painel acha difícil. A incerteza de β não entra nos ICs (θ é reamostrado; β fica fixo), mas o *leave-one-model-out* mostra que ela é pequena.
- **Possível contaminação** do AG News no pré-treino dos LLMs. **Laya ≠ Jev**.
- ECE com 15 bins e 300 itens: estimativa com viés positivo no bootstrap.

## 7. Como reproduzir

```bash
conda activate tpconf                              # Python 3.12; versões em requirements.txt
export HF_HOME=/scratch/pedrobacelar/hf_cache
pytest tests                                       # 8 testes (simulação de G-study e Rasch, métricas)
cd src && python data.py                           # itens (seed 2026)
python score_laya.py --set main --reps R1,R2,R3
python score_llm.py --model Qwen/Qwen3-14B --system LLM --set main --conds all --reps R1,R2,R3 --quant 4bit
cd .. && ./run_panel.sh                            # 12 LLMs + 8 respondentes clássicos
cd src && python analysis.py                       # tabelas em outputs/results, figuras em outputs/figures
```
