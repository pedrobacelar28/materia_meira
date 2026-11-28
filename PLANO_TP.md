# Plano do TP — From Confidence Agreement to Reliable Measurement

**Disciplina:** AI Measurement Science (DCC/UFMG) · **Autores:** Flávio Soriano, Pedro Bacelar Rigueira

> Passo a passo enxuto para um agente executar. É um trabalho de disciplina: priorize fazer o desenho abaixo funcionar de ponta a ponta, com código simples e resultados com incerteza. Nada de infraestrutura além do necessário.

---

## 0. Ideia em 5 linhas

Comparamos a **confiança reportada** de dois classificadores, um **Jev-like (Laya)** e um **LLM (Llama-3.1-8B-Instruct)**, no AG News (4 classes), com duas coisas: o **acerto real** (`y`) e uma **estimativa externa de chance de acerto** vinda de um modelo Rasch (`p̂ᴹᴹ = σ(θ − β)`), cuja dificuldade dos itens (β) é calibrada por um painel de outros modelos.

- **RQ1:** `c` concorda com `p̂ᴹᴹ`?
- **RQ2:** qual dos dois prevê melhor acertos e erros? São complementares?
- **RQ3 (foco):** essas relações se mantêm quando repetimos e variamos a forma de perguntar (template, rótulos, ordem)?

Nenhum vencedor é pressuposto.

## Regras para o agente

1. Siga os passos na ordem; ao fim de cada passo, anote em `NOTAS.md` o que foi feito e qualquer decisão tomada que não esteja aqui.
2. Toda aleatoriedade com seed fixa (padrão `2026`). Fixe as versões dos pacotes em `requirements.txt`.
3. **Piloto e principal são disjuntos.** O piloto só serve para checar se o pipeline funciona.
4. **Não ajuste prompts, templates ou rótulos olhando os resultados** dos 600 itens principais.
5. Se uma API/biblioteca não funcionar como descrito aqui, leia a doc real, faça um teste mínimo, adapte e registre em `NOTAS.md`.
6. Todo número reportado vem com IC de 95% (bootstrap), exceto contagens.

---

## 1. Setup

**Máquina:** RTX 4090 (24 GB), 32 núcleos, 62 GB RAM. Modelos até ~9B cabem em bf16.

**Ambiente:** Python 3.12 (conda ou venv). Pacotes: `torch`, `transformers`, `accelerate`, `datasets`, `scikit-learn`, `sentence-transformers`, `numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`, `tqdm`, `laya`. Se `laya` conflitar com a versão de `transformers` dos LLMs, crie um segundo ambiente só para ele.

**Acesso:** precisa de `HF_TOKEN` com a licença do Llama 3.1 (e do Gemma, se usado no painel) aceita.

**Estrutura:**

```
materia_meira/
├── PLANO_TP.md  NOTAS.md  README.md  requirements.txt
├── config.yaml              # seeds, templates, rótulos, ordens, lista do painel
├── src/
│   ├── data.py              # carrega, limpa, amostra, divide calib/teste
│   ├── conditions.py        # monta as 16 apresentações
│   ├── score_llm.py         # LLM protagonista e LLMs do painel
│   ├── score_laya.py
│   ├── score_panel.py       # NLI, TF-IDF etc.
│   ├── rasch.py
│   ├── gtheory.py
│   ├── metrics.py           # Brier, NLL, AUROC, ECE, bootstrap
│   └── analysis.py          # RQ1, RQ2, RQ3 -> outputs/
├── tests/                   # pytest dos pontos críticos
├── data/                    # itens amostrados (parquet)
└── outputs/{responses,panel,results,figures}/
```

---

## 2. Dados

1. Carregar `fancyzhx/ag_news`, split `test` (7.600 itens, 1.900 por classe; rótulos 0–3 = World, Sports, Business, Sci/Tech). Usar o campo `text` (já é título + descrição).
2. Limpeza leve e igual para todos: `#39;`→`'`, `quot;`→`"`, `#36;`→`$`, `\`→espaço, `html.unescape`, colapsar espaços.
3. Remover duplicatas exatas (texto normalizado) dentro do teste e itens cujo texto aparece no `train`.
4. Amostragem estratificada com seed 2026, por classe: **25 para o piloto** (100 no total) e os **150 seguintes para o principal** (600 no total), sem sobreposição.
5. Dividir o principal em **calibração (300)** e **teste (300)**, estratificado por classe (75/75 por classe).

**Saída:** `data/items_pilot.parquet`, `data/items_main.parquet` (com coluna `split` = calib/test).

---

## 3. Condições de medição (16)

**4 templates × 2 conjuntos de rótulos × 2 ordens.** Condição padrão: `T1-L1-O1`.

| Templates | |
|---|---|
| T1 | Classify the topic of this news article. |
| T2 | What is the main subject of the following news story? |
| T3 | You are a news editor. Assign this article to one section of the newspaper. |
| T4 | Topic of this text? |

| Rótulos (ordem canônica World, Sports, Business, Sci/Tech) | |
|---|---|
| L1 | World · Sports · Business · Sci/Tech |
| L2 | International news · Sport · Economy and finance · Science and technology |

| Ordens (classe exibida em A, B, C, D) | |
|---|---|
| O1 | canônica: World, Sports, Business, Sci/Tech |
| O2 | invertida: Sci/Tech, Business, Sports, World |

**Prompt do LLM** (fixo; só mudam instrução, rótulos e ordem):

```
{instruction}

Text: {text}

Options:
A. {opt_A}
B. {opt_B}
C. {opt_C}
D. {opt_D}

Answer with the letter of the correct option only.
```

Os dois sistemas recebem o mesmo texto, a mesma instrução e os mesmos rótulos, sem descrição das classes.

---

## 4. Ler a confiança dos protagonistas

De **cada resposta** guardar: as 4 probabilidades já mapeadas para as classes canônicas (`p_World`, `p_Sports`, `p_Business`, `p_SciTech`), e os três escores:

- `p_gold` = probabilidade da classe correta;
- `c` = probabilidade da opção escolhida (= máximo das 4);
- `y` = 1 se o argmax é a classe correta.

Mais: `system`, `item_id`, `cond_id`, `rep`, `gold_class`, `chosen_class`.

### 4.1 LLM — `meta-llama/Llama-3.1-8B-Instruct` (bf16)

- Montar a mensagem de usuário com o prompt acima, aplicar `apply_chat_template(..., add_generation_prompt=True)`. Fixar a data que o template do Llama insere, para o prompt ser idêntico entre execuções.
- Um *forward pass*; pegar os logits da última posição; `log_softmax` em **fp32**.
- `P(letra)` = soma das probabilidades dos tokens `"A"` e `" A"` (idem B, C, D). Guardar `raw_mass` = soma das 4 letras; renormalizar para somar 1; mapear letra → classe pela ordem da condição.
- *Padding* à esquerda no batch. Teste: o mesmo prompt sozinho e em batch dá o mesmo argmax.
- **Reserva**, se o acesso ao Llama falhar ou a massa em A–D for baixa: `Qwen/Qwen2.5-7B-Instruct`.

### 4.2 Jev-like — Laya

- Carregar explicitamente o checkpoint clássico: `laya.load("convaiinnovations/laya")` (ou `laya.Agent("convaiinnovations/laya")`). **Nunca `laya.Agent()` sem argumento**, que carrega outro motor.
- Pergunta do tipo `choice`: estado = texto; `instructions` = template; opções = rótulos **na ordem da condição**.
- Usar as `probabilities` por opção. `c` = máximo delas (= `answer_confidence`). **Não** usar o campo `confidence` (é 1 − entropia, não uma probabilidade).
- Checagens: probabilidades somam 1; 4 opções devolvidas.
- Antes de rodar o estudo, testar a API em 5 itens do `train` e registrar o formato que funcionou.

### 4.3 Repetições (teste–reteste)

Na condição padrão, cada sistema roda **3 vezes**: R1 e R2 idênticas; R3 com outro tamanho de batch (ex.: 7) e itens embaralhados. É esperado que R1 = R2; R3 mostra a variação numérica realista.

---

## 5. Painel auxiliar (~20 respondentes)

Respondem aos itens do piloto e do principal, **só na condição padrão**. Só o **acerto binário** entra no Rasch. Não incluir modelos da mesma família dos protagonistas (Llama, Qwen, Laya/ModernBERT).

| Tipo | Respondentes |
|---|---|
| LLMs pequenos (mesmo `score_llm.py`) | SmolLM2-360M-Instruct, SmolLM2-1.7B-Instruct, gemma-2-2b-it, Phi-3.5-mini-instruct, granite-3.3-2b-instruct, Falcon3-3B-Instruct, OLMo-2-1B-Instruct |
| LLMs médios | Mistral-7B-Instruct-v0.3, OLMo-2-7B-Instruct, granite-3.3-8b-instruct, gemma-2-9b-it |
| NLI zero-shot | `facebook/bart-large-mnli`, `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` (template `"This text is about {}."`, rótulos L1) |
| TF-IDF + regressão logística | treinada no `train` com 10, 50, 200 e 1.000 exemplos por classe (4 modelos) |
| Naive Bayes | 50 exemplos por classe |
| Embeddings + LR | `all-MiniLM-L6-v2` + LR, 50 exemplos por classe |

Se algum modelo não estiver disponível, trocar por outro de porte parecido e anotar. **Excluir do Rasch** respondentes com acurácia < 0,35 no piloto (quase acaso).

---

## 6. Piloto (100 itens)

Rodar os protagonistas nas 16 condições e o painel na condição padrão. Verificar:

| Checagem | Esperado | Se falhar |
|---|---|---|
| Massa do LLM em A–D | ≥ 0,90 em média | Ajustar a última linha do prompt (igual em todas as condições) e rodar de novo; se persistir, LLM reserva |
| Acurácia dos protagonistas (condição padrão) | entre ~0,60 e ~0,90 | Muito alta nos dois: discutir com os autores (teto reduz erros para analisar) |
| Itens que todo o painel acerta (ou erra) | ≤ 40% | Incluir respondentes mais fracos/fortes |

Escrever um resumo curto em `NOTAS.md` e **parar para os autores confirmarem** antes da coleta principal.

---

## 7. Coleta principal

- Painel: 600 itens, condição padrão.
- Laya e LLM: 600 itens × 16 condições (R1) + R2 e R3 na condição padrão.
- Salvar um parquet por (sistema, repetição) em `outputs/responses/`. Checar: nenhuma linha faltando, probabilidades somam 1.

Custo: ~10 mil *forward passes* por sistema; minutos na 4090. O painel domina o tempo (carregar modelos).

---

## 8. Referência externa: Rasch

1. **β dos itens:** matriz painel (J respondentes) × 600 itens, acerto 0/1. Ajustar Rasch `P(y=1) = σ(θ_j − β_i)` por máxima verossimilhança **com penalização L2 leve** em θ e β (ex.: prior N(0, 3²)), para que itens que todos acertam ou todos erram tenham β finito. Centrar β em média 0. Implementação simples com `scipy.optimize` (gradiente analítico) ou regressão logística com variáveis indicadoras.
2. **θ dos protagonistas:** com β fixo, estimar θ_m por ML (1 parâmetro) usando os acertos do protagonista nos **300 itens de calibração**, na condição padrão.
3. **p̂ᴹᴹ:** para os **300 itens de teste**, `p̂ᴹᴹ = σ(θ_m − β_i)`. As respostas de teste dos protagonistas nunca entram em nenhum ajuste.
4. Checagem rápida: correlação entre β e a taxa de erro do painel por item; *outfit* dos itens, só como diagnóstico.

> **Nota de interpretação (pôr no relatório):** dentro de um sistema, `p̂ᴹᴹ` só depende de β_i. Então o Spearman entre `c` e `p̂ᴹᴹ` mede se o sistema ordena os itens como o painel ordena por dificuldade; θ só afeta o **nível** (diferença média, Brier, ECE).

---

## 9. Análises

Bootstrap padrão: **1.000 réplicas, reamostrando itens com reposição, estratificado por classe**, IC percentil 95%. Usar as **mesmas** reamostragens para os dois sistemas, assim as comparações são pareadas. Recortar probabilidades em [1e-6, 1 − 1e-6] antes de logit/log.

### 9.1 Descritivas
Acurácia por sistema e condição; média de `c`; fração de itens que trocam de resposta entre condições; frequência de escolha de cada posição A–D (viés de posição); `raw_mass` do LLM por condição.

### 9.2 RQ1 — Concordância (300 itens de teste, condição padrão)
Por sistema: **Spearman(c, p̂ᴹᴹ)**, **diferença absoluta média** `mean|c − p̂ᴹᴹ|`, **diferença média** `mean(c − p̂ᴹᴹ)` (positivo = sistema mais confiante que a referência). Repetir a diferença média separando acertos × erros e por tercil de β. Lembrar: com 4 classes `c ≥ 0,25`, então parte do excesso de confiança em itens difíceis é mecânica.

### 9.3 RQ2 — Quem prevê melhor os acertos
Para cada preditor `q ∈ {c, p̂ᴹᴹ}` e cada sistema, contra `y`:
- **Brier**, **NLL binária**, **AUROC**, **ECE** (15 bins de largura igual);
- **diagramas de confiabilidade** de `c` e `p̂ᴹᴹ`;
- diferenças pareadas (`c` − `p̂ᴹᴹ`) em Brier, NLL e AUROC com IC bootstrap.

**Tercis de divergência:** dividir os itens por `|c − p̂ᴹᴹ|`; em cada tercil reportar acurácia, média de `c` e de `p̂ᴹᴹ`, e Brier de cada um.

**Complementaridade:** regressão logística `y ~ logit(c) + logit(p̂ᴹᴹ)` por sistema, com coeficientes e IC bootstrap. Se os dois coeficientes forem diferentes de 0, cada sinal traz informação que o outro não tem.

**Casos divergentes:** os 20 itens de maior `|c − p̂ᴹᴹ|` por sistema. Os autores leem e classificam em: **C1** confiança inadequada do sistema · **C2** limite da referência (item difícil para o painel e não para o sistema, ou vice-versa) · **C3** item ambíguo/mal formado · **C4** gabarito provavelmente errado. O agente gera a planilha `outputs/results/casos_divergentes.csv` com texto, gabarito, escolha, `c`, `p̂ᴹᴹ`, β e uma coluna vazia para a categoria.

### 9.4 RQ3 — Confiabilidade (foco)

**(a) Nível do item: G-study.** Por sistema, escore `X = logit(p_gold)` em R1, arranjo 600 itens × 4 templates × 2 rótulos × 2 ordens (uma observação por célula). Desenho cruzado `i × t × l × o`, todas as facetas aleatórias. Estimar os 15 componentes de variância por ANOVA de efeitos aleatórios (quadrados médios esperados, desenho balanceado; Brennan 2001). Componentes negativos: truncar em 0 só ao calcular os coeficientes, e contar quantos foram truncados.

Com `n'` = número de templates, rótulos e ordens que se usaria na prática:

- `σ²(δ)` = soma dos componentes que **contêm i** (exceto σ²(i)), cada um dividido pelo produto dos `n'` das facetas nele;
- `σ²(Δ)` = `σ²(δ)` + soma dos componentes que **não contêm i**, divididos do mesmo jeito;
- **G = Eρ² = σ²(i) / (σ²(i) + σ²(δ))** → a ordenação dos itens se mantém?
- **Φ = σ²(i) / (σ²(i) + σ²(Δ))** → o nível da confiança também se mantém?

Reportar G e Φ para **uma condição** (`n'` = 1,1,1) e para o desenho completo (4,2,2), com IC bootstrap sobre itens. Reportar a diferença G_LLM − G_Laya com IC pareado. Testar o código antes em dados simulados com componentes conhecidos (devem ser recuperados).

**(b) D-study.** Curvas de G e Φ versus número de templates (1 a 20), com 1 conjunto de rótulos e 1 ou 2 ordens. Responder: **quantos templates são necessários para chegar a 0,80?**

**(c) Teste–reteste.** Com R1, R2 e R3 na condição padrão: ICC entre execuções, fração de respostas idênticas, número de trocas de resposta, máxima diferença de probabilidade.

**(d) Nível das conclusões.**
- Recalcular as métricas da RQ1/RQ2 (acurácia, ECE, Brier, AUROC de `c`) **em cada uma das 16 condições** (θ reestimado em cada condição, β fixo) e em cada uma das 1.000 reamostragens de itens.
- **Taxa de inversão:** seja `Δ = métrica_Laya − métrica_LLM`, e o sinal de referência o da condição padrão com a amostra completa. A taxa é a fração dos pares (condição, reamostragem), 16 × 1.000, em que `Δ` tem o sinal oposto. Ela mede com que frequência "o Laya é mais calibrado que o LLM" (ou o contrário) se inverte. Calcular para ECE (principal), Brier e AUROC.
- **Estabilidade da referência:** refazer o Rasch **tirando um modelo do painel de cada vez** (*leave-one-model-out*) e recalcular RQ1/RQ2. Reportar a faixa de cada métrica e se alguma conclusão muda de sinal.

**Leitura das hipóteses (sem regra rígida, só guia):**
- **H1:** repetir a execução quase não muda nada (ICC ≈ 1).
- **H2:** a interação item × template pesa mais no LLM → G_LLM < G_Laya.
- **H3:** no LLM, Φ fica bem abaixo de G, e ECE/Brier variam mais entre condições que AUROC.
- **H4:** a taxa de inversão é reportada com IC, sem direção pressuposta (perto de 0 = conclusão robusta; ≥ 0,25 = frágil).

---

## 10. Saídas

**Figuras** (`outputs/figures/`, PNG e PDF):
1. Proporção dos componentes de variância por sistema (barras empilhadas), com G e Φ anotados.
2. D-study: G e Φ versus número de templates, linha em 0,80.
3. `c` versus `p̂ᴹᴹ` por sistema (pontos coloridos por acerto/erro).
4. Diagramas de confiabilidade de `c` e `p̂ᴹᴹ`.
5. Métricas por condição (ECE, Brier, AUROC, acurácia) para os dois sistemas, com as taxas de inversão.

**Tabelas** (`outputs/results/`, CSV + Markdown):
1. G-study: componentes, %, G e Φ, ICC.
2. RQ1 e RQ2: Spearman, diferenças, Brier, NLL, AUROC, ECE, regressão de complementaridade.
3. Hipóteses: estimativa, IC e leitura.

**`RELATORIO.md`:** resumo dos resultados por RQ, figuras, tabela das hipóteses, limitações (um dataset, Rasch supõe unidimensionalidade, painel não é amostra aleatória, possível contaminação do AG News nos LLMs, Laya ≠ Jev) e como reproduzir.

---

## 11. Ordem de execução (checklist)

- [ ] 1. Setup + `HF_TOKEN` + teste da GPU
- [ ] 2. Dados amostrados e divididos
- [ ] 3–4. Scorers do LLM e do Laya + testes (`pytest`) em itens do `train`
- [ ] 5. Scorers do painel
- [ ] 6. Piloto → **parar para os autores confirmarem**
- [ ] 7. Coleta principal
- [ ] 8. Rasch (β, θ, p̂ᴹᴹ)
- [ ] 9. Análises RQ1, RQ2, RQ3 (G-study testado em dados simulados antes)
- [ ] 10. Figuras, tabelas e `RELATORIO.md`
- [ ] Autores classificam os 20 casos divergentes por sistema

---

## Referências principais

- Zhang, Zhao & LeCun (2015) — AG News.
- Rasch (1960); Embretson & Reise (2000) — Rasch/IRT.
- Cronbach et al. (1972); Brennan (2001); Shavelson & Webb (1991) — Teoria da Generalizabilidade.
- Guo et al. (2017); Brier (1950); Naeini et al. (2015) — calibração, Brier, ECE.
- Shrout & Fleiss (1979) — ICC.
- Zheng et al. (2024); Pezeshkpour & Hruschka (2024); Sclar et al. (2024) — sensibilidade a prompt e ordem de opções.
- Wang et al. (2024) — probabilidade do 1º token × resposta gerada.
- Deußer et al. (2026) — avaliação independente do Jev (um template, uma execução: a lacuna que o TP explora).
- Documentação do pacote `laya` (PyPI/GitHub) e do Jev (TypeSafe).
