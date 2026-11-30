# Resultados e conclusões — From Confidence Agreement to Reliable Measurement

**AI Measurement Science (DCC/UFMG)** · Flávio Soriano, Pedro Bacelar Rigueira · execução de 26/11/2026

Este arquivo reúne num só lugar todos os resultados, as conclusões e o que falta. O relatório técnico continua em [`RELATORIO.md`](RELATORIO.md), com figuras e instruções de reprodução. O desenho está em [`PLANO_TP_v2.md`](PLANO_TP_v2.md) e o diário de execução e os desvios em [`NOTAS.md`](NOTAS.md). As tabelas completas ficam em `outputs/results/` e as figuras em `outputs/figures/`.

---

## 0. O que falta para o trabalho ficar pronto

O pipeline do plano está completo: dados, coletas, painel, Rasch, RQ1–RQ3, figuras, tabelas, relatório e testes (8/8). Falta:

| # | Item | Quem | Observação |
|---|---|---|---|
| 1 | ~~Classificar os 40 casos divergentes em C1–C4~~ | Feito por FS em 30/11/2026 | Resultado na seção 6; arquivo `outputs/results/casos_divergentes.csv`. |
| 2 | **Texto final no formato que a disciplina pede** (artigo, PDF ou LaTeX) e, se houver, **apresentação** | Autores, com minha ajuda se quiserem | O plano só previa `RELATORIO.md`. Introdução, trabalhos relacionados e discussão ainda não existem como prosa de artigo; as referências estão na lista do `PLANO_TP.md`. |
| 3 | Ler e revisar `RELATORIO.md` e este arquivo | Autores | Conferir se a leitura dos resultados bate com a de vocês, principalmente H2 e H3a (seção 4). |
| 4 | Versionar o trabalho (`git commit`) | Autores decidem | Nada foi commitado. `.pip_torch.log` é lixo da tentativa do AWQ e pode ser apagado. O `README.md` está vazio. |
| 5 | Decidir se apagam o cache do Qwen3-14B (~28 GB em `/scratch`) | Autores decidem | Só faz falta se for preciso coletar de novo. |

Nenhuma análise obrigatória ficou pendente. Fica como opcional uma análise de sensibilidade do G-study do LLM com outro recorte (ver 4.3), já que o recorte de `p_gold` domina o escore dele.

---

## 1. O que foi feito, em uma tabela

| | |
|---|---|
| **Sistemas** | **Laya** (`convaiinnovations/laya`, ModernBERT-large com cabeça de 2 camadas, 421M, *Jev-like*, probabilidades sem arredondamento) · **LLM** (`Qwen/Qwen3-14B`, 4-bit NF4, sem *thinking*, probabilidade do 1º token em A–D) |
| **Dados** | AG News (teste): 7.569 itens elegíveis; piloto de 100; principal de 600 estratificado (150 por classe), dividido em 300 de calibração e 300 de teste |
| **Condições** | 4 templates × 2 conjuntos de rótulos × 2 ordens = 16 condições; repetições R1/R2 (lote 16) e R3 (lote 7, itens embaralhados) na condição padrão `T1-L1-O1` |
| **Referência externa** | Rasch (JML com prior N(0, 3²)); β calibrado por um painel de 19 respondentes (11 LLMs pequenos e médios, 2 NLI zero-shot, TF-IDF+LR, NB, MiniLM+LR); θ de cada sistema estimado nos itens de calibração; `p̂ᴹᴹ = σ(θ − β)` |
| **Incerteza** | IC 95% por bootstrap percentil, 1.000 réplicas, estratificado por classe, com as mesmas réplicas para os dois sistemas; θ reestimado em cada réplica |

---

## 2. Resultados descritivos

| | Laya | LLM |
|---|---|---|
| Acurácia, condição padrão (300 de teste) | **0,920** [0,890; 0,950] | **0,843** [0,807; 0,883] |
| Acurácia nas 16 condições (600 itens) | 0,920–0,933 (média 0,922) | 0,793–0,883 (média 0,863) |
| `c` médio (16 condições) | 0,908 | **0,995** |
| Itens que mudam de resposta entre as 16 condições | 7,2% | **22,5%** |
| Massa do LLM em A–D | — | 1,000 em todas as condições |
| θ (habilidade Rasch) | 3,59 [3,14; 4,18] | 2,64 [2,36; 2,95] |

- **A confiança do LLM é quase binária.** 95% das respostas têm `c` > 0,999, e 73% dos erros têm `p_gold` < 1e-6.
- **Viés de posição do LLM.** Ele acompanha a classe, não a letra. *Sci/Tech* é subescolhida nas duas ordens (20,7% em D na O1; 19,6% em A na O2) e *Business* é sobre-escolhida (28,7% e 30,6%). O Laya fica entre 24% e 26% em todas as posições.

### Painel e Rasch

- 20 respondentes rodaram. O SmolLM2-360M foi excluído por acurácia de 0,19 no piloto, ficando 19 no Rasch, com acurácia de 0,60 a 0,89 nos itens principais.
- 24,8% dos itens são acertados por todos (critério ≤ 40% ✓) e 0,8% são errados por todos.
- corr(β, taxa de erro do painel) = 0,95.
- *Outfit* dos itens: mediana 0,55, com 2% acima de 2. O respondente de pior ajuste é o TF-IDF com 10 exemplos por classe (outfit 1,65); os LLMs ajustam bem (outfit 0,25–0,94).
- **Estabilidade da referência:** no *leave-one-model-out* (19 reajustes), nenhuma métrica de RQ1/RQ2 muda de sinal. Faixas: Spearman do LLM 0,54–0,64; Brier de `p̂ᴹᴹ` do LLM 0,058–0,063; diferença de AUROC `c` − `p̂ᴹᴹ` no LLM de −0,162 a −0,150.

---

## 3. RQ1 e RQ2 — concordância e previsão de acertos

Base: 300 itens de teste, condição padrão.

### 3.1 RQ1 — `c` concorda com `p̂ᴹᴹ`?

| | Laya | LLM |
|---|---|---|
| Spearman(`c`, `p̂ᴹᴹ`) | 0,628 [0,550; 0,698] | 0,604 [0,526; 0,662] |
| mean \|`c` − `p̂ᴹᴹ`\| | 0,085 [0,071; 0,103] | 0,146 [0,117; 0,178] |
| mean(`c` − `p̂ᴹᴹ`) | **−0,006** [−0,037; 0,028] | **+0,143** [0,112; 0,176] |
| … só acertos | −0,008 [−0,033; 0,020] | +0,079 [0,058; 0,101] |
| … só erros | +0,017 [−0,157; 0,213] (n = 24) | **+0,492** [0,389; 0,584] (n = 47) |
| … tercil fácil / médio / difícil de β | −0,03 / −0,03 / +0,04 | +0,02 / +0,07 / **+0,35** |
| Acurácia no tercil difícil de β | 0,80 | 0,54 (com `c` médio 0,98) |

Spearman(`c` Laya, `c` LLM) = 0,54 [0,46; 0,61].

### 3.2 RQ2 — quem prevê melhor acertos e erros

| | Laya `c` | Laya `p̂ᴹᴹ` | LLM `c` | LLM `p̂ᴹᴹ` |
|---|---|---|---|---|
| Brier | 0,055 [0,038; 0,074] | 0,059 [0,040; 0,079] | 0,150 [0,113; 0,187] | **0,060** [0,045; 0,078] |
| NLL | 0,194 [0,144; 0,252] | 0,213 [0,147; 0,293] | 1,714 [1,268; 2,171] | **0,203** [0,167; 0,248] |
| AUROC | 0,883 [0,816; 0,940] | 0,848 [0,738; 0,936] | 0,806 [0,749; 0,859] | **0,965** [0,942; 0,983] |
| ECE (15 bins) | 0,028 [0,026; 0,062]* | 0,025 [0,027; 0,072]* | 0,152 [0,116; 0,189] | 0,070 [0,056; 0,101] |

\* O ECE tem viés positivo no bootstrap, então o IC percentil pode não conter a estimativa pontual.

**Diferenças pareadas `c` − `p̂ᴹᴹ`:**
- Laya: Brier −0,004 [−0,022; 0,013]; AUROC +0,036 [−0,095; 0,174]. Os dois são **equivalentes**.
- LLM: Brier +0,089 [0,061; 0,119]; NLL +1,51 [1,07; 1,95]; AUROC −0,159 [−0,225; −0,097]. **`p̂ᴹᴹ` é melhor em todas as métricas.**

**Entre sistemas** (`c` do Laya − `c` do LLM):

| Métrica | Diferença |
|---|---|
| ECE | −0,124 [−0,149; −0,068] |
| Brier | −0,095 [−0,126; −0,064] |
| NLL | −1,52 [−1,94; −1,10] |
| AUROC | +0,077 [0,003; 0,152] |
| Acurácia | +0,077 [0,040; 0,110] |

**Complementaridade** (`y ~ logit(c) + logit(p̂ᴹᴹ)`):

| | coef. `logit(c)` | coef. `logit(p̂ᴹᴹ)` | Leitura |
|---|---|---|---|
| Laya | **1,05** [0,53; 1,80] | **0,53** [0,13; 1,08] | Os dois são diferentes de 0, então os sinais são **complementares** |
| LLM | 0,07 [−0,13; 0,24] | **1,94** [1,47; 2,93] | Só `p̂ᴹᴹ` conta; `c` saturada não acrescenta nada |

**Tercis de divergência \|`c` − `p̂ᴹᴹ`\|.** No tercil de maior divergência, o Laya acerta 76%, com Brier de `c` 0,157 e de `p̂ᴹᴹ` 0,170. O LLM acerta 57%, com Brier de `c` **0,423** e de `p̂ᴹᴹ` 0,150. Nos tercis baixo e médio os dois preditores empatam nos dois sistemas.

---

## 4. RQ3 — Confiabilidade

### 4.1 Teste–reteste

| | R1 × R2 | R1 × R3 | ICC(A,1) |
|---|---|---|---|
| Laya | bit a bit idênticas | 1 troca em 600; máx \|Δp\| 0,055 | 0,9999 |
| LLM | bit a bit idênticas | 1 troca em 600; máx \|Δp\| 0,354 | 0,9998 |

Só o formato do lote (R3) introduz variação: o NF4 em bf16 é sensível ao lote. A repetição não é fonte relevante de erro de medida.

### 4.2 G-study (escore `logit(p_gold)`, desenho i × t × l × o)

| % da variância | Laya | LLM |
|---|---|---|
| item (i) | 89,3 | 66,1 |
| i × template | 0,7 | 1,0 |
| **i × rótulos** | 6,0 | **19,6** |
| i × ordem | 0,8 | 3,0 |
| i × l × o | 0,8 | 3,3 |
| i × t × l + i × t × o | 0,4 | 2,4 |
| resíduo (i × t × l × o, e) | 0,2 | 4,2 |
| efeitos sem i (t, l, o e interações) | 1,8 | 0,4 |

| | G (1 condição) | Φ (1 condição) | G (4 × 2 × 2) | Φ (4 × 2 × 2) |
|---|---|---|---|---|
| Laya | 0,909 [0,890; 0,924] | 0,893 [0,871; 0,910] | 0,959 [0,949; 0,966] | 0,950 [0,939; 0,959] |
| LLM | 0,664 [0,596; 0,726] | 0,661 [0,592; 0,722] | 0,836 [0,788; 0,877] | 0,835 [0,786; 0,876] |
| LLM − Laya | **−0,245** [−0,313; −0,183] | −0,232 [−0,300; −0,169] | −0,122 [−0,170; −0,081] | −0,115 [−0,164; −0,073] |

Em cada sistema, um componente negativo foi truncado em 0.

### 4.3 D-study (meta G ≥ 0,80)

| Desenho | Laya | LLM |
|---|---|---|
| 1 rótulo, 1 ordem, n templates | já 0,909 com 1 template | **nunca** chega: 0,664 (1) → 0,704 (4) → 0,715 (20) |
| 1 rótulo, 2 ordens, n templates | 0,918 com 1 | **nunca** chega: 0,703 (1) → 0,742 (20) |
| **2 rótulos** (extensão, X8) | — | 0,80 com **3 templates e 1 ordem** ou **1 template e 2 ordens** |
| Só rótulos (1 template, 1 ordem): 1 / 2 / 3 conjuntos | — | 0,66 / 0,78 / 0,82 |

**Ressalva de interpretação.** O escore do LLM fica concentrado nos extremos do recorte (±13,8), porque a maioria das respostas tem `p_gold` < 1e-6 ou > 1 − 1e-6. O G-study do LLM mede, na prática, a estabilidade do **acerto** entre condições, mais do que a de uma confiança graduada. Um recorte menos extremo (por exemplo, 1e-3) é uma checagem de sensibilidade possível, mas não foi feita.

### 4.4 As conclusões do estudo se mantêm entre condições?

Cada métrica foi recalculada nas 16 condições (θ reestimado, β fixo) × 1.000 reamostragens.

| Métrica (`c`) | Sinal de referência | Taxa de inversão [IC 95%] | Condições invertidas na amostra completa |
|---|---|---|---|
| ECE | Laya melhor | **0,001** [0,000; 0,002] | 0/16 |
| Brier | Laya melhor | 0,000 [0,000; 0,000] | 0/16 |
| Acurácia | Laya melhor | 0,002 [0,001; 0,003] | 0/16 |
| AUROC | Laya melhor | **0,22** [0,14; 0,30] | 2/16 (T4-L1-O2, T3-L2-O2) |

**Faixas entre as 16 condições:**

| | Acurácia | ECE de `c` | Brier de `c` | AUROC de `c` |
|---|---|---|---|---|
| Laya | 0,920–0,933 (CV 0,005) | 0,015–0,055 (CV 0,28) | 0,052–0,060 (CV 0,04) | 0,838–0,883 (CV 0,015) |
| LLM | 0,793–0,883 (CV 0,027) | 0,115–0,202 (CV 0,16) | 0,114–0,202 (CV 0,16) | 0,784–0,869 (CV 0,032) |

No LLM, o conjunto de rótulos L2 dá acurácia maior que L1 em todos os templates, e θ sobe de 2,4–3,0 (L1) para 2,9–3,4 (L2).

### 4.5 Hipóteses

| Hipótese | Estimativa | Resultado |
|---|---|---|
| **H1** — repetir quase não muda (ICC ≈ 1) | ICC 0,9999 (Laya), 0,9998 (LLM); R1 = R2 bit a bit | **Confirmada** |
| **H2** — a interação item × template pesa mais no LLM, então G_LLM < G_Laya | G_LLM − G_Laya = −0,245 [−0,313; −0,183] | **Confirmada quanto a G**, mas o **mecanismo é outro**: a fonte é item × **rótulos** (19,6%), não item × template (1,0%) |
| **H3a** — no LLM, Φ bem abaixo de G | Φ 0,661 × G 0,664 | **Não confirmada**: os efeitos principais das facetas são desprezíveis |
| **H3b** — ECE/Brier variam mais entre condições que AUROC | CV no LLM: ECE 0,16, Brier 0,16, AUROC 0,03 | **Confirmada no LLM**; no Laya só o ECE varia, e em valores pequenos |
| **H4** — taxa de inversão, sem direção pressuposta | ECE 0,001; Brier 0,000; acurácia 0,002; AUROC 0,22 | "Laya mais calibrado e mais acurado" é **robusta**; "Laya discrimina melhor" é **frágil** (perto do limiar de 0,25) |

---

## 5. Conclusões

1. **A ordem concorda; o nível só no Laya.** Os dois sistemas ordenam os itens de forma parecida com a dificuldade do painel (Spearman ≈ 0,6). A confiança do Laya bate em média com a chance de acerto prevista pelo Rasch (diferença −0,006). O LLM é sistematicamente excessivamente confiante: +0,14 no geral, +0,35 nos itens difíceis e +0,49 nos erros.

2. **No LLM, a referência externa supera a confiança do próprio modelo.** Sobre os mesmos itens, `p̂ᴹᴹ`, que só usa a dificuldade do item e uma habilidade global, prevê os acertos do Qwen muito melhor que a confiança do 1º token: Brier 0,060 × 0,150 e AUROC 0,965 × 0,806. A confiança do LLM, saturada em 1, não acrescenta informação. No Laya, a confiança é tão boa quanto a referência e complementar a ela, então vale combinar os dois sinais.

3. **Os erros do LLM caem em itens que o painel também acha difíceis.** O AUROC de 0,965 de `p̂ᴹᴹ` mostra que os erros do Qwen se concentram em itens de β alto. Na classificação manual dos casos divergentes (seção 6), a causa está no item (ambíguo ou com gabarito provavelmente errado) em 18 dos 20 casos do LLM, muitos na fronteira *Business* × *Sci/Tech*, e só um aponta limite da referência. O problema do LLM não é errar esses itens, é **errá-los com `c` ≈ 1**.

4. **A forma de perguntar importa muito mais para o LLM, e o que importa são os rótulos.** Numa única condição, a confiabilidade do escore do item é 0,66 no LLM contra 0,91 no Laya. Quase toda a diferença vem de como os itens reagem à troca do **conjunto de rótulos**; o template quase não pesa (1%) e a ordem pesa pouco (3%). Para medir o LLM com G ≥ 0,80, **variar rótulos rende mais que variar templates**: com 1 conjunto de rótulos, nenhum número de templates chega lá; com 2 conjuntos, bastam 3 templates.

5. **Repetir a execução não é problema.** Com decodificação determinística, R1 = R2 bit a bit; só a mudança do formato do lote troca 1 resposta em 600. Nesse cenário, o erro de medida vem das escolhas de apresentação, não da execução.

6. **Nem toda conclusão é igualmente estável.** "Laya é mais calibrado, tem Brier menor e é mais acurado que o LLM" vale em todas as 16 condições (taxa de inversão ≤ 0,002). "Laya discrimina melhor" (AUROC) se inverte em 22% das combinações de condição × reamostragem e não deve ser afirmada a partir de um único prompt. É exatamente a lacuna que o TP queria expor: avaliar com um template e uma execução teria dado uma conclusão de AUROC que não se sustenta.

7. **Resumo em uma frase:** a confiança do Laya é uma medida razoável e estável da chance de acerto; a do Qwen3-14B (1º token) é saturada, excessivamente confiante e sensível aos rótulos, e uma referência psicométrica externa barata (Rasch + painel) a supera.

---

## 6. Casos divergentes: classificação manual

Categorias do plano: **C1** confiança inadequada do sistema · **C2** limite da referência (item difícil para o painel e não para o sistema, ou vice-versa) · **C3** item ambíguo ou mal formado · **C4** gabarito provavelmente errado.

**Como foi feito.** Flávio Soriano (FS) classificou os 40 casos (20 por sistema; 11 itens aparecem nas duas listas) em 30/11/2026, numa página que mostrava um caso por vez com texto, gabarito, escolha, `c`, `p̂ᴹᴹ` e β. Regras:

- cada caso tem uma categoria **principal** (a causa da divergência) e, se preciso, uma **secundária**;
- um item que aparece nas duas listas tem a mesma principal nas duas quando a causa está no item (C3/C4);
- todo erro do LLM com `c` ≈ 1 leva **C1**, como principal ou secundária.

Depois da primeira passada, foram feitos dois ajustes de coerência com as regras acima: o item 1513 passou de C4 para C3 na lista do Laya, e os erros do LLM 3422, 5127 e 1226 ganharam C1 como secundária. Arquivos: `outputs/results/casos_divergentes.csv` (colunas `categoria_principal`, `categoria_secundaria`, `nota`) e `outputs/results/casos_divergentes_FS.csv`.

| | Laya | LLM |
|---|---|---|
| Principal C1 | 4 | 1 |
| Principal C2 | 0 | 1 |
| Principal C3 | 11 | 12 |
| Principal C4 | 5 | 6 |
| C1 como principal ou secundária | 7 | **19** |
| C2 como principal ou secundária | 3 | 1 |

**Leitura.**
- **A causa das divergências está quase sempre no item.** A principal é C3 ou C4 em 16 dos 20 casos do Laya e em 18 dos 20 do LLM. C2 é principal em um único caso (LLM 6794, um texto que não é notícia). A referência quase nunca é o problema: β captura a ambiguidade do item.
- **No LLM, o que falha é a confiança.** Os 19 erros do LLM nos casos divergentes levam C1: o Qwen erra itens ambíguos ou mal rotulados com `c` ≈ 1. Dos 19, 11 são confusões *Business* ↔ *Sci/Tech* (lucros da Intel, da Apple e da UMC; CEO da Broadcom; compra da AT&T Wireless).
- **No Laya, a divergência vai nos dois sentidos.** Há itens difíceis em que o Laya tem `c` alta (os mesmos C3/C4 do LLM) e 4 casos C1 em itens fáceis ou claros, em que ele erra com `c` moderada (5672, 689, 2036) ou acerta com subconfiança (2243).

| item | texto (início) | gabarito | β | Laya: escolha, `c` | Laya: categoria | LLM: escolha, `c` | LLM: categoria |
|---|---|---|---|---|---|---|---|
| 2828 | IBM Claims Its BlueGene Supercomputer Is the… | Business | 5,82 | Sci/Tech 0,88 ✗ | **C4** | Sci/Tech 1,00 ✗ | **C4** + C1 |
| 2333 | Rumours surround Google browser The search giant… | Business | 4,88 | Sci/Tech 0,88 ✗ | **C4** | Sci/Tech 1,00 ✗ | **C4** + C1 |
| 3708 | Thailand Shows No Easy War Against Wildlife… | Sci/Tech | 4,88 | Sci/Tech 0,82 ✓ | **C4** + C1 | World 1,00 ✗ | **C4** + C1 |
| 5685 | Safety Group Closely Echoes Rail Industry Documents… | World | 4,88 | Business 0,76 ✗ | **C3** | Business 1,00 ✗ | **C3** + C1 |
| 3422 | Woman's death probed Public health officials are… | Business | 4,88 | — | — | World 1,00 ✗ | **C4** + C1 |
| 5127 | Another homicide in Holland It is a… | Sci/Tech | 4,33 | World 0,98 ✗ | **C4** | World 1,00 ✗ | **C4** + C1 |
| 4441 | Approval Expected for Big Cellphone Deal Federal… | Sci/Tech | 4,33 | Business 0,69 ✗ | **C3** | Business 1,00 ✗ | **C3** + C1 |
| 4169 | Bookies take bets on new Band Aid… | World | 3,92 | World 0,87 ✓ | **C4** + C1 | — | — |
| 1513 | California group sues Albertson's over privacy concerns… | Sci/Tech | 3,92 | Sci/Tech 0,79 ✓ | **C3** | Business 1,00 ✗ | **C3** + C1 |
| 4641 | Chip Giant UMC Reports Higher Profits (AP)… | Sci/Tech | 3,92 | — | — | Business 1,00 ✗ | **C3** + C1 |
| 1831 | Shareholders Approve Aether Changeover Shareholders approved Aether… | Sci/Tech | 3,59 | Sci/Tech 0,93 ✓ | **C3** + C1 | Business 1,00 ✗ | **C3** + C1 |
| 5884 | Argentina gets China investment China is to… | World | 3,59 | Business 0,91 ✗ | **C3** | Business 1,00 ✗ | **C3** + C1 |
| 6512 | SAY NEIGHBORS ' WEAPONS LEAVE THEM VULNERABLE… | World | 3,59 | — | — | Sci/Tech 1,00 ✗ | **C1** |
| 6794 | HAYLEY MICK: Hayley Mick is a journalist… | World | 3,59 | — | — | World 0,99 ✓ | **C2** |
| 3702 | Intel Posts Higher Profit, Sales Computer-chip maker… | Sci/Tech | 3,31 | Business 0,97 ✗ | **C3** | Business 1,00 ✗ | **C3** + C1 |
| 53 | Vodafone hires Citi for Cesky bid (TheDeal.com)… | Sci/Tech | 3,31 | — | — | Business 1,00 ✗ | **C3** + C1 |
| 3757 | IPod Helps Lift Apple's Fourth-Quarter Profit The… | Sci/Tech | 3,04 | Sci/Tech 0,98 ✓ | **C3** + C2 | Business 1,00 ✗ | **C3** + C1 |
| 1226 | Pornsters face life in China smut crackdown… | Sci/Tech | 3,04 | — | — | World 1,00 ✗ | **C4** + C1 |
| 4584 | Broadcom taps ex-Philips executive as CEO Scott… | Sci/Tech | 3,04 | — | — | Business 1,00 ✗ | **C3** + C1 |
| 3797 | Transport strike hits Netherlands Public transport grinds… | Business | 3,04 | — | — | World 1,00 ✗ | **C3** + C1 |
| 441 | Record biz hammers 'ostrich ' downloaders The… | Sci/Tech | 3,04 | — | — | Business 1,00 ✗ | **C3** + C1 |
| 5024 | FleetCenter to be reunion arena It has… | Sports | 2,33 | Business 0,40 ✗ | **C3** + C2 | — | — |
| 689 | Vote 2004 - a guide to the… | World | 1,87 | Business 0,37 ✗ | **C1** + C2 | — | — |
| 5293 | Flat-screen TV But the booming demand isn… | Sci/Tech | 1,62 | Sci/Tech 0,51 ✓ | **C3** | — | — |
| 2873 | August chip sales up Global semiconductor sales… | Business | 1,36 | Sci/Tech 0,51 ✗ | **C3** | — | — |
| 2036 | Pitchers finally getting job done? At least… | Sports | 0,76 | Sci/Tech 0,56 ✗ | **C1** | — | — |
| 5672 | Panama Assures Rumsfeld on Canal Security PANAMA… | World | −2,31 | Sci/Tech 0,51 ✗ | **C1** | — | — |
| 4337 | China 's economy still sizzling, with GDP… | Business | −2,31 | World 0,62 ✗ | **C3** | — | — |
| 2243 | Lab test puts Hamilton 's gold at… | Sports | −2,31 | Sports 0,63 ✓ | **C1** | — | — |

---

## 7. Limitações

- **Um dataset**, quatro classes, notícias em inglês. O **teto de acurácia** do Laya (0,92) deixa só 24 erros no teste, então os ICs dele em erros são largos (D4).
- **LLM quantizado** (NF4, não AWQ; X1) e **sem *thinking***. Outro tamanho ou outra quantização podem mudar o nível de confiança.
- A confiança do LLM é a **probabilidade do 1º token**, quase binária. Isso domina RQ2 e o G-study do LLM (ver 4.3).
- **Rasch supõe unidimensionalidade.** O painel não é amostra aleatória de modelos e é dominado por LLMs pequenos e classificadores clássicos. A incerteza de β não entra nos ICs; o *leave-one-model-out* mostra que é pequena.
- **Possível contaminação** do AG News no pré-treino dos LLMs. **Laya ≠ Jev.**
- O ECE com 15 bins e 300 itens tem viés positivo no bootstrap.
- **Ruído do AG News:** 24 dos 600 itens (4%) mantêm restos de HTML (`<A HREF=…>`, `#151;`, `amp;`) que a limpeza não pegou. Eles foram apresentados igualmente aos dois sistemas e ao painel. Corrigir agora exigiria refazer todas as coletas e violaria a regra de não mexer nos dados depois de ver os resultados, então fica registrado como limitação.

---

## 8. Desvios em relação ao plano (detalhes em `NOTAS.md`)

| # | Desvio | Afeta a interpretação? |
|---|---|---|
| D1 | LLM = Qwen3-14B (decisão dos autores), no lugar do Llama-3.1-8B do plano original | Sim, é outro protagonista |
| X1 | Quantização NF4 (bitsandbytes) no lugar de AWQ | Pouco; ambas são 4-bit pós-treino |
| X2–X3 | Limpeza de disco (download parcial do Qwen3-32B, blobs órfãos do cache HF) | Não |
| X4 | Painel refeito com um job de GPU por vez, após OOM | Não |
| X5 | `position_ids` explícitos no padding à esquerda | Não (lote = sozinho em fp32) |
| X6 | `tabulate` instalado | Não |
| X7 | IC do ECE desenhado como segmento na Fig. 5 | Não |
| X8 | D-study estendido para 2–4 conjuntos de rótulos | Acrescenta um resultado; não muda os demais |
| X9 | IC da taxa de inversão pela reamostragem das 16 condições; β fixo nas réplicas | Não |
| X10 | Casos divergentes com categoria principal e secundária | Não muda números |

---

## 9. Onde está cada coisa

| Conteúdo | Arquivo |
|---|---|
| Relatório técnico com figuras | `RELATORIO.md` |
| Todos os números | `outputs/results/results.json` e `outputs/results/*.md` / `*.csv` |
| Figuras (PNG e PDF) | `outputs/figures/fig1_componentes`, `fig2_dstudy`, `fig3_c_vs_pmm`, `fig4_confiabilidade`, `fig5_por_condicao` |
| Casos divergentes classificados | `outputs/results/casos_divergentes.csv` (e `casos_divergentes_FS.csv`) |
| Respostas brutas | `outputs/responses/`, `outputs/panel/` |
| Código | `src/` (análise em `src/analysis.py`); testes em `tests/` |
