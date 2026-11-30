# Relatório Técnico e Matemático — Do Vale ao Modelo: Gradiente Descendente na Progressão da Diabetes

Projeto acadêmico de **Cálculo Diferencial de Várias Variáveis (Cálculo 2 — MATA95)** que implementa, integralmente do zero em Python e NumPy, um modelo de **regressão linear múltipla** treinado via **Gradiente Descendente**, sem recorrer a métodos prontos de ajuste (como `.fit()`).

Este documento está dividido em **duas partes independentes**:
- **[Parte I — Funcionamento do Projeto, Arquitetura e Interface](#parte-i--funcionamento-do-projeto-arquitetura-e-interface)**: explica passo a passo como o software é estruturado, o que cada módulo faz, como os dados fluem e o significado de cada valor, controle, tabela e gráfico da aplicação.
- **[Parte II — Fundamentação Puramente Matemática](#parte-ii--fundamentação-puramente-matemática)**: desenvolve com rigor toda a teoria matemática por trás do projeto (álgebra matricial, derivadas parciais, regra da cadeia, vetor gradiente, derivadas direcionais, ortogonalidade às curvas de nível, matriz Hessiana, convexidade estrita, equações normais, estabilidade espectral e diferenças finitas).

---

## Sumário

1. [Contexto do Problema e Conjunto de Dados](#contexto-do-problema-e-conjunto-de-dados)
2. [Parte I — Funcionamento do Projeto, Arquitetura e Interface](#parte-i--funcionamento-do-projeto-arquitetura-e-interface)
   - [1.1 Arquitetura de Diretórios e Módulos](#11-arquitetura-de-diretórios-e-módulos)
   - [1.2 Fluxo de Execução Passo a Passo](#12-fluxo-de-execução-passo-a-passo)
   - [1.3 Guia Detalhado da Interface Web (`app.py`)](#13-guia-detalhado-da-interface-web-apppy)
   - [1.4 Explicação de Todos os Gráficos e Resultados](#14-explicação-de-todos-os-gráficos-e-resultados)
   - [1.5 Validação Automatizada (`pytest`) e Infraestrutura Docker](#15-validação-automatizada-pytest-e-infraestrutura-docker)
3. [Parte II — Fundamentação Puramente Matemática](#parte-ii--fundamentação-puramente-matemática)
   - [2.1 Formulação Vetorial e Padronização do Espaço de Entrada](#21-formulação-vetorial-e-padronização-do-espaço-de-entrada)
   - [2.2 A Função de Custo como Campo Escalar em $\mathbb{R}^{n+1}$](#22-a-função-de-custo-como-campo-escalar-em-mathbbrn1)
   - [2.3 Derivadas Parciais, Regra da Cadeia e Vetor Gradiente](#23-derivadas-parciais-regra-da-cadeia-e-vetor-gradiente)
   - [2.4 Derivada Direcional, Máxima Descida e Ortogonalidade às Curvas de Nível](#24-derivada-direcional-máxima-descida-e-ortogonalidade-às-curvas-de-nível)
   - [2.5 Algoritmo do Gradiente Descendente e Condição de Ponto Crítico](#25-algoritmo-do-gradiente-descendente-e-condição-de-ponto-crítico)
   - [2.6 Derivadas de Segunda Ordem, Matriz Hessiana e Convexidade Estrita](#26-derivadas-de-segunda-ordem-matriz-hessiana-e-convexidade-estrita)
   - [2.7 Solução Analítica Exata (Equações Normais)](#27-solução-analítica-exata-equações-normais)
   - [2.8 Estabilidade, Convergência Linear e Número de Condicionamento](#28-estabilidade-convergência-linear-e-número-de-condicionamento)
   - [2.9 Verificação por Diferenças Finitas Centradas e Série de Taylor](#29-verificação-por-diferenças-finitas-centradas-e-série-de-taylor)
   - [2.10 Formulação Matemática das Métricas de Avaliação](#210-formulação-matemática-das-métricas-de-avaliação)

---

## Contexto do Problema e Conjunto de Dados

O modelo utiliza o conjunto de dados clássico **Diabetes Progression** (`sklearn.datasets.load_diabetes`, empregado exclusivamente para o carregamento da tabela bruta), composto por **$442$ pacientes** e **$10$ variáveis explicativas numéricas** medidas na linha de base:

| Código | Variável Clínica |
| :--- | :--- |
| `age` | Idade do paciente |
| `sex` | Sexo biológico |
| `bmi` | Índice de Massa Corporal (IMC) |
| `bp` | Pressão arterial média |
| `s1` | Colesterol sérico total (`tc`) |
| `s2` | Lipoproteínas de baixa densidade (`ldl`) |
| `s3` | Lipoproteínas de alta densidade (`hdl`) |
| `s4` | Razão colesterol total / HDL (`tch`) |
| `s5` | Logaritmo da concentração sérica de triglicerídeos (`ltg`) |
| `s6` | Nível sérico de glicose (`glu`) |

A variável alvo ($y$) é um **índice quantitativo contínuo da progressão da diabetes um ano após a linha de base** (valores maiores representam maior avanço da condição).

> **Nota metodológica:** O projeto tem finalidade estritamente didática e matemática. O modelo linear não realiza diagnóstico nem prognóstico médico, e seus coeficientes expressam associações estatísticas marginais em variáveis padronizadas, não relações de causa e efeito.

---

# Parte I — Funcionamento do Projeto, Arquitetura e Interface

## 1.1 Arquitetura de Diretórios e Módulos

O código é organizado de forma modular, separando processamento de dados, cálculo numérico, métricas, geração gráfica e camadas de execução:

- **[`src/dados.py`](src/dados.py)** — Responsável pela leitura do dataset bruto (`carregar_dados`), divisão reprodutível em treino e teste, padronização estatística (*z-score*) livre de vazamento de dados e adição da coluna de viés (`preparar_dados`).
- **[`src/gradiente.py`](src/gradiente.py)** — Núcleo matemático em NumPy puro: implementa a função de custo (`custo`), o vetor gradiente analítico (`gradiente`), o laço iterativo de otimização (`descida_gradiente`), a aproximação por diferenças finitas (`gradiente_numerico`), o gabarito via equações normais (`solucao_fechada`) e a matriz de segundas derivadas com autovalores (`hessiana`).
- **[`src/metricas.py`](src/metricas.py)** — Calcula os indicadores de qualidade preditiva (`MSE`, `RMSE`, `MAE` e `R2`) comparando valores reais e previstos.
- **[`src/graficos.py`](src/graficos.py)** — Constrói todas as $9$ visualizações científicas em Matplotlib e Seaborn, incluindo a malha de corte bidimensional (`_grade_corte_2d`) para projetar o espaço de $11$ dimensões em superfícies e mapas de contorno 2D/3D.
- **[`main.py`](main.py)** — Orquestrador de linha de comando: executa o experimento reduzido (2 variáveis) e o experimento completo (10 variáveis), imprime relatórios numéricos no terminal e exporta todas as figuras estáticas em [`figuras/`](figuras/).
- **[`app.py`](app.py)** — Aplicação web interativa construída com **Streamlit**, permitindo alterar hiperparâmetros em tempo real e inspecionar métricas, gráficos e coeficientes organizados em abas.
- **[`notebooks/01_exploracao.ipynb`](notebooks/01_exploracao.ipynb)** — Notebook Jupyter voltado à análise exploratória inicial (estatísticas descritivas, correlações de Pearson com o alvo e verificação do pré-processamento).
- **[`tests/test_gradiente.py`](tests/test_gradiente.py)** — Suíte de testes automatizados em `pytest` que valida a exatidão matemática de cada componente.

---

## 1.2 Fluxo de Execução Passo a Passo

Quando o pipeline é executado (seja via `python main.py` ou interativamente pelo `app.py`), o sistema percorre cinco estágios sequenciais:

### Passo 1 — Carregamento e Divisão Treino/Teste (80/20)
A função `carregar_dados()` extrai a matriz de atributos (`442 × 10`) e o vetor alvo (`442,`). Em seguida, `preparar_dados()` embaralha os índices com gerador pseudoaleatório fixo (`semente=42`) e separa:
- **Conjunto de Treino (80%):** $354$ pacientes, usados para ajustar os parâmetros $\theta$.
- **Conjunto de Teste (20%):** $88$ pacientes, retidos exclusivamente para medir a capacidade de generalização em dados inéditos.

### Passo 2 — Padronização Z-Score Sem Vazamento (*Data Leakage*) e Coluna de Viés
A média e o desvio padrão de cada característica são calculados **exclusivamente sobre as 354 amostras de treino**. Tanto o treino quanto o teste são transformados usando essas mesmas estatísticas do treino. Por fim, insere-se uma coluna de valores `1.0` na posição $0$ da matriz $X$, correspondente ao termo de intercepto (`bias`, $\theta_0$):
- No **modelo reduzido** (2 características): $X_{\text{treino}} \in \mathbb{R}^{354 \times 3}$ e $\theta \in \mathbb{R}^3$.
- No **modelo completo** (10 características): $X_{\text{treino}} \in \mathbb{R}^{354 \times 11}$ e $\theta \in \mathbb{R}^{11}$.

### Passo 3 — Otimização via Gradiente Descendente
Partindo de $\theta^{(0)} = \vec{0}$, a função `descida_gradiente()` avalia iterativamente o custo $J(\theta^{(t)})$ e o vetor gradiente $\nabla J(\theta^{(t)})$, atualizando o vetor de parâmetros no sentido oposto ao gradiente ($\theta \leftarrow \theta - \alpha \nabla J(\theta)$).
O laço armazena todo o histórico de custos, normas de gradiente e posições $\theta^{(t)}$, encerrando quando:
1. A norma euclidiana do gradiente cai abaixo da tolerância ($\|\nabla J(\theta)\| < \text{tol}$), caracterizando convergência numérica ao ponto crítico;
2. O número máximo de iterações (`n_iter`) é atingido; ou
3. Surge instabilidade numérica (`NaN` ou `Inf`), caso a taxa $\alpha$ seja divergente.

### Passo 4 — Verificação Matemática Cruzada
Após o treino, o sistema executa três auditorias matemáticas independentes:
1. Compara o $\theta$ obtido pelo gradiente descendente com a **solução fechada** $\theta^*$ das equações normais (`np.linalg.solve`).
2. Compara o **gradiente analítico** com o **gradiente numérico** por diferenças finitas centradas no ponto de teste $\theta = (5, 5, \dots, 5)^T$.
3. Calcula a **matriz Hessiana** $H$ e seus autovalores para atestar convexidade estrita e determinar o limite crítico da taxa de aprendizado ($2 / \lambda_{\max}$).

### Passo 5 — Predição no Teste e Visualização
Com o vetor ótimo ajustado, calcula-se $\hat{y}_{\text{teste}} = X_{\text{teste}}\theta$, apuram-se `MSE`, `RMSE`, `MAE` e `R²`, e geram-se as visualizações geométricas e estatísticas.

---

## 1.3 Guia Detalhado da Interface Web (`app.py`)

A interface Streamlit divide-se na **barra lateral de controle**, na **faixa superior de indicadores** e em **quatro abas temáticas**.

### Barra Lateral — *Parâmetros do Gradiente Descendente*
Qualquer alteração nos controles abaixo dispara o retreinamento imediato do modelo:
1. **Conjunto de características:** alterna entre o **Modelo completo (10 variáveis)** ($\theta \in \mathbb{R}^{11}$) e o **Modelo reduzido (2 variáveis)** ($\theta \in \mathbb{R}^3$).
2. **Seletores de Eixo X e Eixo Y:**
   - No *modelo reduzido*, definem quais 2 variáveis efetivamente compõem o modelo.
   - No *modelo completo*, todas as 10 variáveis continuam sendo usadas no treino, mas os seletores escolhem quais 2 parâmetros ($\theta_i, \theta_j$) serão exibidos nos gráficos 2D/3D de corte no ponto ótimo (padrão: `bmi` e `s5`).
3. **Taxa de aprendizado ($\alpha$)** (`0.01` a `0.45`, padrão `0.25`): controla o tamanho do passo a cada iteração. Valores baixos tornam a descida lenta; valores próximos de $2/\lambda_{\max} \approx 0.4921$ geram oscilações.
4. **Máximo de iterações** (`200` a `15000`, padrão `6500`): limite superior de passos permitidos.
5. **Tolerância $\|\nabla J\| < \text{tol}$** (`1e-3` a `1e-6`, padrão `1e-6`): rigor exigido para declarar chegada ao ponto crítico $\nabla J(\theta^*) \approx \vec{0}$.

### Faixa Superior — Cards de Métricas e Linha de Diagnóstico
Na configuração padrão do modelo completo ($\alpha = 0.25$, `n_iter = 6500`, `tol = 1e-6`), os indicadores exibem:

| Indicador | Valor Padrão | O que significa |
| :--- | :---: | :--- |
| **Iterações** | `6041` | Quantidade exata de passos até atingir $\|\nabla J\| < 10^{-6}$ (o custo cai de $14150.34$ para $1355.59$). |
| **Convergiu?** | `Sim` | Indica se o critério $\|\nabla J(\theta)\| < \text{tol}$ foi cumprido antes de esgotar `n_iter`. |
| **RMSE (Teste)** | `59.18` | Raiz do erro quadrático médio nas 88 amostras de teste (na mesma escala do índice de progressão; penaliza mais erros grandes). |
| **MAE (Teste)** | `50.71` | Erro absoluto médio no teste: desvio médio em pontos (para mais ou para menos) entre previsão e valor real. |
| **R² (Teste)** | `0.3851` | Coeficiente de determinação: o modelo linear explica cerca de **38,51%** da variância do índice no conjunto de teste. |
| **$\|\theta_{\text{GD}} - \theta^*\|_\infty$** | `8.263e-05` | Maior diferença absoluta entre qualquer coordenada de $\theta_{\text{GD}}$ e a solução analítica exata $\theta^*$. |
| **Autovalores de $H$** | `min=0.0086`, `max=4.0638` | Menor e maior curvaturas principais da superfície de custo; ambos positivos confirmam convexidade estrita. |
| **Limite $\alpha < 2/\lambda_{\max}$** | `0.4921` | Teto teórico de estabilidade: qualquer $\alpha > 0.4921$ faz o gradiente descendente divergir no modelo completo. |

*(No modelo reduzido padrão com `bmi` e `s5` e $\alpha = 0.1$, a convergência ocorre em apenas **250 iterações**, com `RMSE = 59.60`, `MAE = 49.89` e `R² = 0.3764`.)*

---

## 1.4 Explicação de Todos os Gráficos e Resultados

### Estratégia do Corte 2D em Espaço de 11 Dimensões
Como o vetor $\theta \in \mathbb{R}^{11}$ possui $11$ coordenadas, o gráfico completo de $J(\theta)$ seria uma hipersuperfície em $\mathbb{R}^{12}$. Para visualizá-la fielmente sem perder o contexto multivariado, a função `_grade_corte_2d` constrói uma fatia bidimensional passando exatamente pelo ponto ótimo $\theta^*$: variam-se apenas dois parâmetros $(\theta_i, \theta_j)$ em uma grade regular, mantendo os outros $9$ parâmetros fixados em seus valores ótimos $\theta^*_k$.

*(No `main.py`, gera-se também a figura preliminar do modelo reduzido de 2 características:)*

![Curvas de nível no modelo reduzido de 2 características](figuras/00_curvas_nivel_2_features.png)

---

### Aba 1 — Superfície, Contornos e Campo

#### a) Superfície de Custo 3D (`plotar_superficie_custo_3d`)
![Superfície de Custo 3D](figuras/a_superficie_3d.png)
- **O que exibe:** o parabolóide elíptico ("vale") da função $J(\theta_{\text{bmi}}, \theta_{\text{s5}})$.
- **Elementos visuais:** cores frias (roxo/azul) representam regiões de menor erro; cores quentes (verde/amarelo) indicam erro elevado. A **linha vermelha** mostra a trajetória $\theta^{(t)}$ descendo a encosta desde a origem até a **estrela/ponto dourado**, que marca o ponto crítico $\theta^*$.

#### b) Curvas de Nível, Trajetória e Direção $-\nabla J$ (`plotar_curvas_nivel_trajetoria`)
![Curvas de Nível e Trajetória](figuras/b_curvas_nivel_trajetoria.png)
- **O que exibe:** projeção das curvas de nível $J(\theta_{\text{bmi}}, \theta_{\text{s5}}) = c$ no plano (em espaçamento geométrico para destacar os níveis próximos ao fundo do vale).
- **Elementos visuais:** além da trajetória vermelha até o ótimo dourado, **setas azul-marinho** indicam a direção instantânea de máxima descida ($-\nabla J$) em pontos amostrais da trajetória, evidenciando geometricamente que **o vetor gradiente cruza cada curva de nível formando um ângulo reto ($90^\circ$)**.

#### c) Campo Vetorial de Máxima Descida (`plotar_campo_vetorial`)
![Campo Vetorial de Máxima Descida](figuras/c_campo_vetorial.png)
- **O que exibe:** mapa de calor contínuo do custo coberto por uma grade $16 \times 16$ de vetores unitários $-\nabla J / \|\nabla J\|$ (setas brancas de comprimento uniforme).
- **Interpretação:** demonstra a propriedade global de uma função estritamente convexa — qualquer que seja o ponto de partida no plano, o fluxo do gradiente negativo converge inequivocamente para o único mínimo global (ponto vermelho central onde $\nabla J = \vec{0}$).

---

### Aba 2 — Convergência e Sensibilidade $\alpha$

#### d) Convergência do Custo e Decaimento da Norma do Gradiente (`plotar_convergencia`)
![Convergência do Custo e Norma do Gradiente](figuras/d_convergencia.png)
- **Painel esquerdo (`Convergência da Função de Custo`):** mostra $J(\theta^{(t)})$ em escala logarítmica caindo rapidamente nas primeiras dezenas de iterações (quando está longe do fundo do vale) e estabilizando assintoticamente em $J(\theta^*) \approx 1355.59$ (erro irredutível do ajuste linear).
- **Painel direito (`Decaimento da Norma do Gradiente`):** mostra $\|\nabla J(\theta^{(t)})\|_2$ em escala logarítmica caindo continuamente até atingir $10^{-6}$ na iteração $6041$. O comportamento retilíneo em escala logarítmica caracteriza a taxa de convergência linear (exponencial no tempo discreto) do método.

#### g) Sensibilidade à Taxa de Aprendizado $\alpha$ (`plotar_sensibilidade_alpha`)
![Sensibilidade à Taxa de Aprendizado](figuras/g_sensibilidade_alpha.png)
- **O que exibe:** evolução de $J(\theta)$ nas primeiras $120$ iterações para múltiplas escolhas de $\alpha$.
- **Interpretação:**
  - $\alpha = 0.01$: passos curtos demais; o custo reduz de forma excessivamente lenta.
  - $\alpha = 0.1$ e $\alpha = 0.3$: queda rápida, suave e monotônica até o patamar ótimo.
  - $\alpha = 0.65$ (ou $> 2/\lambda_{\max} \approx 0.4921$): ultrapassa o limite de estabilidade; cada passo atravessa o vale para uma cota superior à anterior e o custo explode exponencialmente (`diverge`).

---

### Aba 3 — Gradiente, Derivadas e Hessiana

#### e) Derivadas Parciais no Ponto Crítico (`plotar_derivadas_parciais_otimo`)
![Derivadas Parciais no Ponto Crítico](figuras/e_derivadas_parciais_otimo.png)
- **O que exibe:** módulo de cada componente individual $\left|\frac{\partial J}{\partial \theta_j}\right|$ avaliada no final do treinamento.
- **Cores:** barras **verde-azuladas (`teal`)** indicam derivadas parciais inferiores a $10^{-3}$ (todas na ordem de $10^{-7}$ após convergir com `tol = 1e-6`); caso o usuário configure poucas iterações e o algoritmo pare longe do ótimo, as componentes pendentes aparecem destacadas em **vermelho (`crimson`)**.

#### f) Verificação do Gradiente: Analítico vs. Diferenças Finitas (`plotar_verificacao_gradiente`)
![Verificação do Gradiente](figuras/f_verificacao_gradiente.png)
- **O que exibe:** erro absoluto $|\nabla J_{\text{analítico}} - \nabla J_{\text{numérico}}|$ em escala logarítmica para cada uma das $11$ coordenadas em $\theta = (5, 5, \dots, 5)^T$.
- **Interpretação:** discrepâncias na faixa de $10^{-11}$ a $10^{-9}$ (resíduo puramente de truncamento numérico de ponto flutuante) comprovam que a dedução analítica e sua implementação matricial estão isentas de erros.

#### h) Matriz Hessiana e Espectro de Autovalores (`plotar_hessiana`)
![Matriz Hessiana e Autovalores](figuras/h_hessiana.png)
- **Painel esquerdo (Mapa de Calor de $H = \frac{1}{m}X^T X$):** exibe todas as derivadas de segunda ordem $\frac{\partial^2 J}{\partial \theta_i \partial \theta_j}$. Como as variáveis foram padronizadas com média $0$ e variância $1$, a diagonal principal possui valor `1.0` e os termos fora da diagonal correspondem exatamente à **matriz de correlação amostral** do treino (destacando a altíssima correlação positiva entre `s1` e `s2` em vermelho intenso e correlações negativas com `s3` em azul).
- **Painel direito (Autovalores $\lambda_k$ e Condicionamento $\kappa$):** exibe os $11$ autovalores ordenados ($\lambda_1 = 0.0086$ até $\lambda_{11} = 4.0638$). Todos serem estritamente positivos prova que $H$ é definida positiva ($J$ estritamente convexa). A razão $\kappa = \lambda_{\max}/\lambda_{\min} \approx 471.70$ revela um vale alongado devido à quase-colinearidade entre as medidas lipídicas (`s1`–`s4`), explicando por que são necessárias $\sim 6000$ iterações para convergir totalmente nos últimos decimais.

---

### Aba 4 — Desempenho no Teste e Coeficientes

#### i) Previsto $\times$ Real e Distribuição dos Resíduos (`plotar_previsto_vs_real`)
![Previsto vs Real e Resíduos](figuras/i_previsto_vs_real.png)
- **Painel esquerdo (`Previsto × Real no Conjunto de Teste`):** cada ponto azul representa um dos $88$ pacientes de teste. A reta tracejada vermelha ($y = x$) representa um preditor ideal sem erro. A nuvem acompanha a tendência crescente da diagonal, com dispersão compatível com `RMSE = 59.18`.
- **Painel direito (`Distribuição dos Resíduos no Teste`):** histograma e curva de densidade (KDE) dos erros $e_i = y_i - \hat{y}_i$. A concentração simétrica em torno da linha tracejada em `0` indica ausência de viés sistemático (o modelo não superestima nem subestima consistentemente).

#### Tabela de Coeficientes Ajustados ($\theta_j = \partial \hat{y} / \partial x_j$)
Ordenados por magnitude $|\theta_j|$ no modelo completo convergido:

| Parâmetro | Coeficiente $\theta_j$ | Interpretação Marginal (em unidades de desvio padrão) |
| :--- | :---: | :--- |
| `bias` ($\theta_0$) | `+149.4915` | Índice médio previsto quando todas as 10 variáveis estão na média do treino ($z_j = 0$). |
| `s1` | `-39.4164` | Colesterol total sérico (atua em conjunto/compensação colinear com `s2` e `s5`). |
| `s5` | `+36.4858` | Log de triglicerídeos: forte associação positiva com o avanço do índice em 1 ano. |
| `bmi` | `+24.0693` | IMC: aumento de 1 desvio padrão associa-se a $+24.07$ pontos na estimativa, *ceteris paribus*. |
| `s2` | `+23.0458` | Colesterol LDL (fortemente correlacionado com `s1`, gerando sinais opostos entre ambos). |
| `bp` | `+17.8650` | Pressão arterial média: contribuição positiva relevante. |
| `sex` | `-11.6359` | Diferença estatística marginal associada à variável codificada de sexo. |
| `s4` | `+7.4986` | Razão colesterol total / HDL. |
| `s3` | `+3.6844` | Colesterol HDL. |
| `s6` | `+3.2623` | Glicose sérica na linha de base. |
| `age` | `+0.1205` | Idade: efeito marginal direto quase nulo quando controlado pelas demais variáveis clínicas. |

---

## 1.5 Validação Automatizada (`pytest`) e Infraestrutura Docker

- **Testes Unitários ([`tests/test_gradiente.py`](tests/test_gradiente.py)):**
  1. `test_gradiente_analitico_vs_diferencas_finitas`: verifica $\nabla J_{\text{analítico}} \approx \nabla J_{\text{numérico}}$ com tolerância `1e-6` tanto na origem quanto em pontos aleatórios.
  2. `test_descida_gradiente_converge_para_solucao_fechada`: confirma convergência no dataset real e igualdade com $\theta^* = (X^T X)^{-1}X^T y$ (`rtol=1e-4`).
  3. `test_hessiana_definida_positiva`: comprova simetria ($H = H^T$) e positividade estrita de todos os autovalores ($\lambda_k > 0$).
  4. `test_zscore_apenas_no_treino`: garante soma exata das amostras no split 80/20, presença da coluna de `1`s e média `0` / desvio `1` nas colunas normalizadas do treino.
  5. `test_metricas`: valida `MSE`, `RMSE`, `MAE` e `R2` contra cálculos fechados conhecidos.
- **Execução Containerizada ([`Dockerfile`](Dockerfile) e [`docker-compose.yml`](docker-compose.yml)):** empacota o ambiente em `python:3.12-slim` expondo o servidor Streamlit em `http://localhost:8501` via `docker compose up --build`.

---

# Parte II — Fundamentação Puramente Matemática

Esta seção formaliza de maneira autossuficiente todo o arcabouço matemático de **Cálculo Diferencial de Várias Variáveis** e **Álgebra Linear Numérica** que sustenta o modelo.

---

## 2.1 Formulação Vetorial e Padronização do Espaço de Entrada

Considere um conjunto com $m$ observações e $n$ variáveis explicativas reais. Cada observação $i \in \{1, \dots, m\}$ possui atributos brutos $\tilde{x}^{(i)} = (\tilde{x}_1^{(i)}, \dots, \tilde{x}_n^{(i)})^T \in \mathbb{R}^n$ e resposta escalar $y^{(i)} \in \mathbb{R}$.

### Padronização Estatística (*Z-Score*)
Para cada atributo $j \in \{1, \dots, n\}$, definem-se a média e o desvio padrão amostrais sobre o conjunto de treinamento:

$$
\mu_j = \frac{1}{m}\sum_{i=1}^{m} \tilde{x}_j^{(i)}, \qquad \sigma_j = \sqrt{\frac{1}{m}\sum_{i=1}^{m} \left(\tilde{x}_j^{(i)} - \mu_j\right)^2}
$$

A variável padronizada é obtida pela transformação afim:

$$
x_j^{(i)} = \frac{\tilde{x}_j^{(i)} - \mu_j}{\sigma_j}
$$

de modo que cada coluna padronizada possui média nula ($\frac{1}{m}\sum_i x_j^{(i)} = 0$) e variância unitária ($\frac{1}{m}\sum_i (x_j^{(i)})^2 = 1$).

### Matriz de Desenho e Hipótese Afim
Introduzindo a coordenada artificial $x_0^{(i)} = 1$ para incorporar o termo independente (intercepto $\theta_0$), cada amostra passa a ser representada pelo vetor aumentado $x^{(i)} = (1, x_1^{(i)}, \dots, x_n^{(i)})^T \in \mathbb{R}^{n+1}$, e os parâmetros do modelo formam o vetor $\theta = (\theta_0, \theta_1, \dots, \theta_n)^T \in \mathbb{R}^{n+1}$.

A função hipótese linear para uma entrada $x \in \mathbb{R}^{n+1}$ é o produto interno canônico:

$$
h_\theta(x) = \theta_0 + \sum_{j=1}^{n} \theta_j x_j = \theta^T x
$$

Empilhando as $m$ amostras nas linhas da matriz de desenho $X \in \mathbb{R}^{m \times (n+1)}$ e os alvos no vetor $y \in \mathbb{R}^m$:

$$
X = \begin{bmatrix}
1 & x_1^{(1)} & \cdots & x_n^{(1)} \\
1 & x_1^{(2)} & \cdots & x_n^{(2)} \\
\vdots & \vdots & \ddots & \vdots \\
1 & x_1^{(m)} & \cdots & x_n^{(m)}
\end{bmatrix}, \qquad
y = \begin{bmatrix}
y^{(1)} \\
y^{(2)} \\
\vdots \\
y^{(m)}
\end{bmatrix}
$$

o vetor de predições $\hat{y} \in \mathbb{R}^m$ e o vetor de resíduos $r(\theta) \in \mathbb{R}^m$ escrevem-se compactamente como:

$$
\hat{y} = X\theta, \qquad r(\theta) = X\theta - y
$$

---

## 2.2 A Função de Custo como Campo Escalar em $\mathbb{R}^{n+1}$

Para medir a discrepância entre as predições $X\theta$ e os valores observados $y$, define-se o campo escalar diferenciável $J : \mathbb{R}^{n+1} \to \mathbb{R}$:

$$
J(\theta_0, \theta_1, \dots, \theta_n) = \frac{1}{2m} \sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right)^2 = \frac{1}{2m} \|X\theta - y\|_2^2
$$

onde $\|v\|_2^2 = v^T v$ denota o quadrado da norma euclidiana em $\mathbb{R}^m$.

Expandindo o produto interno $(X\theta - y)^T(X\theta - y)$ e usando que $\theta^T X^T y$ é escalar (logo igual ao seu transposto $y^T X \theta$), obtém-se a forma quadrática explícita em $\theta$:

$$
J(\theta) = \frac{1}{2m}\left(\theta^T X^T X \theta - 2 y^T X \theta + y^T y\right)
$$

> **Papel do fator $\frac{1}{2}$:** Como a constante positiva $\frac{1}{2}$ é estritamente crescente, minimizar $\frac{1}{2m}\|X\theta - y\|_2^2$ possui exatamente o mesmo minimizador $\theta^*$ que minimizar o Erro Quadrático Médio $\frac{1}{m}\|X\theta - y\|_2^2$, com a conveniência algébrica de cancelar o expoente $2$ ao derivar os termos quadráticos.

---

## 2.3 Derivadas Parciais, Regra da Cadeia e Vetor Gradiente

### Dedução Coordenada a Coordenada pela Regra da Cadeia
Defina, para cada amostra $i$, a função erro residual $u_i : \mathbb{R}^{n+1} \to \mathbb{R}$ e a função quadrática elementar $g : \mathbb{R} \to \mathbb{R}$:

$$
u_i(\theta) = \sum_{k=0}^{n} \theta_k x_k^{(i)} - y^{(i)}, \qquad g(u) = \frac{1}{2}u^2
$$

Assim, $J(\theta) = \frac{1}{m}\sum_{i=1}^{m} (g \circ u_i)(\theta)$. Pela **linearidade da derivada parcial** e pela **regra da cadeia**, para cada índice $j \in \{0, 1, \dots, n\}$:

$$
\frac{\partial J}{\partial \theta_j}(\theta) = \frac{1}{m}\sum_{i=1}^{m} g'(u_i(\theta)) \cdot \frac{\partial u_i}{\partial \theta_j}(\theta)
$$

Como $g'(u) = u$ e $\frac{\partial u_i}{\partial \theta_j} = x_j^{(i)}$ (pois $\theta_k$ para $k \neq j$ e $y^{(i)}$ são mantidos constantes na derivação parcial em relação a $\theta_j$):

$$
\frac{\partial J}{\partial \theta_j}(\theta) = \frac{1}{m}\sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right) x_j^{(i)}
$$

Para o caso particular do intercepto ($j = 0$, onde $x_0^{(i)} = 1$), tem-se $\frac{\partial J}{\partial \theta_0} = \frac{1}{m}\sum_{i=1}^m (h_\theta(x^{(i)}) - y^{(i)})$, isto é, a média simples dos resíduos. No ponto crítico onde $\frac{\partial J}{\partial \theta_0} = 0$, a soma dos resíduos se anula e, como as variáveis explicativas centradas têm média zero, resulta imediatamente $\theta_0^* = \bar{y}$.

### Forma Matricial do Vetor Gradiente
Reunindo as $n+1$ derivadas parciais em um vetor coluna, define-se o **vetor gradiente** $\nabla J : \mathbb{R}^{n+1} \to \mathbb{R}^{n+1}$:

$$
\nabla J(\theta) = \begin{bmatrix}
\dfrac{\partial J}{\partial \theta_0}(\theta) \\[8pt]
\dfrac{\partial J}{\partial \theta_1}(\theta) \\[4pt]
\vdots \\[4pt]
\dfrac{\partial J}{\partial \theta_n}(\theta)
\end{bmatrix}
$$

Observando que o somatório $\sum_{i=1}^{m} x_j^{(i)} r_i(\theta)$ é o produto interno entre a $j$-ésima coluna de $X$ (ou seja, a $j$-ésima linha de $X^T$) e o vetor de resíduos $r(\theta) = X\theta - y$, segue a identidade matricial:

$$
\nabla J(\theta) = \frac{1}{m} X^T (X\theta - y)
$$

### Derivadas Parciais da Própria Predição (Interpretação dos Coeficientes)
Além das derivadas de $J$ em relação a $\theta$, o cálculo diferencial explica o significado de cada parâmetro ajustado na função preditiva $\hat{y}(x_1, \dots, x_n) = \theta_0 + \sum_{k=1}^{n} \theta_k x_k$:

$$
\frac{\partial \hat{y}}{\partial x_j} = \theta_j
$$

Portanto, $\theta_j$ é exatamente a taxa de variação instantânea da resposta prevista em relação à $j$-ésima variável padronizada quando todas as demais variáveis permanecem fixas (*ceteris paribus*).

---

## 2.4 Derivada Direcional, Máxima Descida e Ortogonalidade às Curvas de Nível

### Direção de Máximo Crescimento e de Máxima Descida
Seja $\theta \in \mathbb{R}^{n+1}$ um ponto onde $\nabla J(\theta) \neq \vec{0}$ e seja $v \in \mathbb{R}^{n+1}$ um vetor unitário qualquer ($\|v\|_2 = 1$). Como $J$ é diferenciável (polinomial de grau $2$, logo de classe $C^\infty$), a **derivada direcional** de $J$ em $\theta$ na direção de $v$ é dada por:

$$
D_v J(\theta) = \lim_{t \to 0} \frac{J(\theta + tv) - J(\theta)}{t} = \nabla J(\theta) \cdot v = \|\nabla J(\theta)\|_2 \|v\|_2 \cos\phi = \|\nabla J(\theta)\|_2 \cos\phi
$$

onde $\phi \in [0, \pi]$ é o ângulo entre $\nabla J(\theta)$ e $v$. Como $-1 \le \cos\phi \le 1$:
1. **Máximo crescimento:** $D_v J(\theta)$ atinge seu valor máximo $+\|\nabla J(\theta)\|_2$ quando $\cos\phi = 1$ ($\phi = 0$), isto é, para $v = +\frac{\nabla J(\theta)}{\|\nabla J(\theta)\|_2}$.
2. **Máxima descida:** $D_v J(\theta)$ atinge seu valor mais negativo $-\|\nabla J(\theta)\|_2$ quando $\cos\phi = -1$ ($\phi = \pi$), isto é, na direção oposta ao gradiente:

$$
v_{\text{descida}} = -\frac{\nabla J(\theta)}{\|\nabla J(\theta)\|_2}
$$

### Ortogonalidade entre o Gradiente e os Conjuntos de Nível
Para uma constante real $c$, o conjunto (ou hipersuperfície/curva) de nível de $J$ é definido por:

$$
\mathcal{N}_c = \left\{\theta \in \mathbb{R}^{n+1} : J(\theta) = c\right\}
$$

Seja $\gamma : (-\varepsilon, \varepsilon) \to \mathcal{N}_c$ uma curva diferenciável qualquer contida em $\mathcal{N}_c$ passando por $\theta_0 = \gamma(0)$ com vetor tangente $\gamma'(0)$. Como $J(\gamma(t)) = c$ para todo $t$, derivando ambos os lados em relação a $t$ pela regra da cadeia multivariada em $t = 0$:

$$
\frac{d}{dt}\Big|_{t=0} J(\gamma(t)) = \nabla J(\gamma(0)) \cdot \gamma'(0) = 0
$$

Logo, $\nabla J(\theta_0) \perp \gamma'(0)$ para todo vetor tangente ao conjunto de nível: **o vetor gradiente (e consequentemente $-\nabla J$) é sempre ortogonal às curvas/superfícies de nível**.

---

## 2.5 Algoritmo do Gradiente Descendente e Condição de Ponto Crítico

Pelo **Teorema de Fermat para funções diferenciáveis de várias variáveis**, se $\theta^* \in \mathbb{R}^{n+1}$ é um ponto de extremo local de $J$, então necessariamente todas as derivadas parciais se anulam em $\theta^*$:

$$
\nabla J(\theta^*) = \vec{0}
$$

Pontos que satisfazem $\nabla J(\theta) = \vec{0}$ são chamados de **pontos críticos** (ou estacionários).

Para encontrar $\theta^*$ iterativamente, o **Método do Gradiente Descendente** constrói uma sequência $\{\theta^{(t)}\}_{t \ge 0}$ caminhando a cada passo no sentido de $-\nabla J(\theta^{(t)})$, escalado por um hiperparâmetro $\alpha > 0$ (*taxa de aprendizado*):

$$
\theta^{(t+1)} = \theta^{(t)} - \alpha \nabla J(\theta^{(t)}) = \theta^{(t)} - \frac{\alpha}{m} X^T \left(X\theta^{(t)} - y\right)
$$

Em aritmética de ponto flutuante, adota-se como critério de parada a condição de quase-estacionariedade:

$$
\|\nabla J(\theta^{(t)})\|_2 < \text{tol}
$$

para uma tolerância pequena predefinida (por exemplo, $\text{tol} = 10^{-6}$).

---

## 2.6 Derivadas de Segunda Ordem, Matriz Hessiana e Convexidade Estrita

### Cálculo da Matriz Hessiana
Derivando parcialmente a componente $\frac{\partial J}{\partial \theta_i}(\theta) = \frac{1}{m}\sum_{k=1}^{m} \left(\sum_{l=0}^{n} \theta_l x_l^{(k)} - y^{(k)}\right) x_i^{(k)}$ em relação a $\theta_j$:

$$
\frac{\partial^2 J}{\partial \theta_j \partial \theta_i}(\theta) = \frac{1}{m}\sum_{k=1}^{m} x_i^{(k)} x_j^{(k)}
$$

Organizando todas as derivadas parciais de segunda ordem na **matriz Hessiana** $H(\theta) = \nabla^2 J(\theta) \in \mathbb{R}^{(n+1) \times (n+1)}$, obtém-se:

$$
H = \nabla^2 J(\theta) = \frac{1}{m} X^T X
$$

Destacam-se duas propriedades imediatas:
1. **Constância espacial:** $H$ não depende de $\theta$ (a curvatura da superfície quadrática é constante em todo $\mathbb{R}^{n+1}$).
2. **Simetria (Teorema de Schwarz/Clairaut):** como $J \in C^\infty(\mathbb{R}^{n+1})$, $\frac{\partial^2 J}{\partial \theta_i \partial \theta_j} = \frac{\partial^2 J}{\partial \theta_j \partial \theta_i}$, ou matricialmente $H^T = \frac{1}{m}(X^T X)^T = \frac{1}{m}X^T X = H$. Pelo Teorema Espectral, $H$ admite diagonalização ortogonal com todos os autovalores reais: $\lambda_1 \le \lambda_2 \le \dots \le \lambda_{n+1}$.

### Definição Positiva e Unicidade do Mínimo Global
Para qualquer vetor não nulo $v \in \mathbb{R}^{n+1} \setminus \{\vec{0}\}$, avalia-se a forma quadrática associada a $H$:

$$
v^T H v = \frac{1}{m} v^T X^T X v = \frac{1}{m} (Xv)^T (Xv) = \frac{1}{m} \|Xv\|_2^2 \ge 0
$$

Isso mostra que $H$ é sempre **semidefinida positiva**. Além disso, se as colunas de $X$ são linearmente independentes ($\text{posto}(X) = n + 1$, ausência de multicolinearidade perfeita), então $Xv = \vec{0} \iff v = \vec{0}$. Consequentemente:

$$
v^T H v > 0 \quad \forall v \neq \vec{0} \iff \lambda_k > 0 \quad \forall k \in \{1, \dots, n+1\}
$$

ou seja, $H$ é **estritamente definida positiva**.

Pela expansão de Taylor de segunda ordem (exata para funções quadráticas) em torno de um ponto crítico $\theta^*$ onde $\nabla J(\theta^*) = \vec{0}$:

$$
J(\theta) = J(\theta^*) + \underbrace{\nabla J(\theta^*)^T}_{=\,\vec{0}^T}(\theta - \theta^*) + \frac{1}{2}(\theta - \theta^*)^T H (\theta - \theta^*) = J(\theta^*) + \frac{1}{2}(\theta - \theta^*)^T H (\theta - \theta^*)
$$

Como $(\theta - \theta^*)^T H (\theta - \theta^*) > 0$ para todo $\theta \neq \theta^*$, conclui-se que $J(\theta) > J(\theta^*)$ para todo $\theta \neq \theta^*$: **$J$ é estritamente convexa e $\theta^*$ é o único mínimo global de $J$ em todo $\mathbb{R}^{n+1}$** (não existem mínimos locais espúrios nem pontos de sela).

---

## 2.7 Solução Analítica Exata (Equações Normais)

Impondo diretamente a condição necessária e suficiente de otimalidade global $\nabla J(\theta^*) = \vec{0}$:

$$
\frac{1}{m} X^T (X\theta^* - y) = \vec{0} \implies X^T X \theta^* = X^T y
$$

Este sistema linear $(n+1) \times (n+1)$ é denominado sistema das **equações normais** (pois exige que o vetor resíduo ótimo $y - X\theta^*$ seja ortogonal ao subespaço imagem $\text{Col}(X)$ gerado pelas colunas de $X$). Quando $\text{posto}(X) = n+1$, $X^T X$ é invertível e a solução fechada única escreve-se:

$$
\theta^* = (X^T X)^{-1} X^T y
$$

> **Por que usar Gradiente Descendente se existe solução fechada?** Construir $X^T X$ e resolver o sistema direto custa $\mathcal{O}(m n^2 + n^3)$ operações e exige armazenar uma matriz $(n+1)\times(n+1)$ em memória. Em problemas modernos com dezenas de milhares ou milhões de parâmetros ($n \gg 10^4$), inverter/fatorar $X^T X$ torna-se proibitivo, enquanto cada passo do gradiente descendente custa apenas $\mathcal{O}(mn)$ (ou ainda menos em variantes estocásticas/mini-batch) e generaliza diretamente para funções de custo não lineares sem solução fechada (como regressão logística e redes neurais).

---

## 2.8 Estabilidade, Convergência Linear e Número de Condicionamento

### Dinâmica do Erro na Base de Autovetores da Hessiana
Usando que $X^T y = X^T X \theta^*$, o gradiente em qualquer ponto $\theta$ pode ser reescrito em função da Hessiana $H = \frac{1}{m}X^T X$:

$$
\nabla J(\theta) = \frac{1}{m}X^T X \theta - \frac{1}{m}X^T X \theta^* = H(\theta - \theta^*)
$$

Definindo o vetor de erro na iteração $t$ como $e^{(t)} = \theta^{(t)} - \theta^*$, subtraímos $\theta^*$ dos dois lados da atualização $\theta^{(t+1)} = \theta^{(t)} - \alpha \nabla J(\theta^{(t)})$:

$$
e^{(t+1)} = e^{(t)} - \alpha H e^{(t)} = (I - \alpha H) e^{(t)} \implies e^{(t)} = (I - \alpha H)^t e^{(0)}
$$

Seja $\{q_1, \dots, q_{n+1}\}$ uma base ortonormal de autovetores de $H$ associada aos autovalores $0 < \lambda_{\min} = \lambda_1 \le \dots \le \lambda_{n+1} = \lambda_{\max}$ ($H q_k = \lambda_k q_k$). Decompondo o erro inicial como $e^{(0)} = \sum_{k=1}^{n+1} c_k q_k$, o erro na iteração $t$ é:

$$
e^{(t)} = \sum_{k=1}^{n+1} c_k (1 - \alpha \lambda_k)^t q_k
$$

### Limite Teórico de Estabilidade para $\alpha$
Para que $\theta^{(t)} \to \theta^*$ (isto é, $e^{(t)} \to \vec{0}$ quando $t \to \infty$) para qualquer ponto inicial $\theta^{(0)}$, é necessário e suficiente que o fator multiplicativo de cada componente espectral tenha módulo estritamente menor que $1$:

$$
|1 - \alpha \lambda_k| < 1 \quad \forall k \iff -1 < 1 - \alpha \lambda_k < 1 \iff 0 < \alpha \lambda_k < 2
$$

Como $\lambda_k > 0$, a restrição mais severa provém do maior autovalor $\lambda_{\max}$:

$$
0 < \alpha < \frac{2}{\lambda_{\max}}
$$

- Se $\alpha > \frac{2}{\lambda_{\max}}$, então $|1 - \alpha \lambda_{\max}| > 1$ e o erro ao longo da direção do autovetor $q_{\max}$ cresce exponencialmente alternando de sinal a cada passo (oscilação divergente).
- No conjunto de treino completo deste projeto, $\lambda_{\max} \approx 4.0638 \implies \frac{2}{\lambda_{\max}} \approx 0.4921$.

### Número de Condicionamento $\kappa(H)$ e Geometria das Curvas de Nível
O **número de condicionamento espectral** da Hessiana é definido por:

$$
\kappa(H) = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1
$$

Geometricamente, os eixos principais dos hiperelipsóides de nível $(\theta - \theta^*)^T H (\theta - \theta^*) = c$ têm comprimentos inversamente proporcionais a $\sqrt{\lambda_k}$:
- Se $\kappa(H) = 1$, os conjuntos de nível são hiperesferas perfeitas e $-\nabla J$ aponta diretamente para $\theta^*$ em um único alinhamento radial.
- Se $\kappa(H) \gg 1$ (neste dataset $\kappa \approx 471.70$, fruto da forte correlação entre `s1` e `s2`), o vale é estreito e íngreme na direção de $q_{\max}$ (exigindo $\alpha$ moderado para não divergir), mas muito raso na direção de $q_{\min}$, onde o fator de contração $(1 - \alpha \lambda_{\min})$ fica próximo de $1$ (com $\alpha = 0.25$ e $\lambda_{\min} = 0.008615$, tem-se $1 - \alpha\lambda_{\min} \approx 0.99785$, explicando matematicamente as $6041$ iterações necessárias para reduzir o gradiente até $10^{-6}$).

Com a escolha ótima teórica de passo constante $\alpha_{\text{ótimo}} = \frac{2}{\lambda_{\max} + \lambda_{\min}}$, a taxa assintótica de contração do erro por iteração é governada por:

$$
\rho = \frac{\kappa - 1}{\kappa + 1}
$$

mostrando diretamente como um menor $\kappa$ (alcançado graças à padronização *z-score*) acelera drasticamente a convergência em comparação aos dados brutos não escalonados.

---

## 2.9 Verificação por Diferenças Finitas Centradas e Série de Taylor

Seja $e_j \in \mathbb{R}^{n+1}$ o $j$-ésimo vetor da base canônica (com $1$ na posição $j$ e $0$ nas demais) e $h > 0$ um incremento pequeno. Expandindo $J(\theta + h e_j)$ e $J(\theta - h e_j)$ em série de Taylor em torno de $\theta$:

$$
J(\theta + h e_j) = J(\theta) + h \frac{\partial J}{\partial \theta_j}(\theta) + \frac{h^2}{2}\frac{\partial^2 J}{\partial \theta_j^2}(\theta) + \frac{h^3}{6}\frac{\partial^3 J}{\partial \theta_j^3}(\theta) + \mathcal{O}(h^4)
$$

$$
J(\theta - h e_j) = J(\theta) - h \frac{\partial J}{\partial \theta_j}(\theta) + \frac{h^2}{2}\frac{\partial^2 J}{\partial \theta_j^2}(\theta) - \frac{h^3}{6}\frac{\partial^3 J}{\partial \theta_j^3}(\theta) + \mathcal{O}(h^4)
$$

Subtraindo a segunda equação da primeira, os termos de ordem par ($J(\theta)$ e $\frac{h^2}{2}\frac{\partial^2 J}{\partial \theta_j^2}$) cancelam-se exatamente; dividindo por $2h$:

$$
\frac{J(\theta + h e_j) - J(\theta - h e_j)}{2h} = \frac{\partial J}{\partial \theta_j}(\theta) + \mathcal{O}(h^2)
$$

*(Nota notável para funções quadráticas: como todas as derivadas de ordem $\ge 3$ de $J(\theta)$ são identicamente nulas, o erro de truncamento analítico da diferença centrada para o custo quadrático é **exatamente zero**, restando apenas o erro de arredondamento de aritmética IEEE 754 de $64$ bits na ordem de $\varepsilon_{\text{máquina}} / h \approx 10^{-16} / 10^{-5} = 10^{-11}$, exatamente o patamar observado no gráfico de verificação!)*

---

## 2.10 Formulação Matemática das Métricas de Avaliação

Dado um conjunto de avaliação com $m_{\text{teste}}$ amostras, valores observados $y = (y_1, \dots, y_{m_{\text{teste}}})^T$, predições $\hat{y} = (\hat{y}_1, \dots, \hat{y}_{m_{\text{teste}}})^T$ e média amostral $\bar{y} = \frac{1}{m_{\text{teste}}}\sum_{i=1}^{m_{\text{teste}}} y_i$:

1. **Erro Quadrático Médio (*Mean Squared Error* — MSE):**
   $$
   \text{MSE} = \frac{1}{m_{\text{teste}}} \sum_{i=1}^{m_{\text{teste}}} (y_i - \hat{y}_i)^2
   $$

2. **Raiz do Erro Quadrático Médio (*Root Mean Squared Error* — RMSE):**
   $$
   \text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{m_{\text{teste}}} \sum_{i=1}^{m_{\text{teste}}} (y_i - \hat{y}_i)^2}
   $$

3. **Erro Absoluto Médio (*Mean Absolute Error* — MAE):**
   $$
   \text{MAE} = \frac{1}{m_{\text{teste}}} \sum_{i=1}^{m_{\text{teste}}} |y_i - \hat{y}_i|
   $$

4. **Coeficiente de Determinação ($R^2$):**
   Definindo a Soma dos Quadrados dos Resíduos ($SS_{\text{res}}$) e a Soma Total dos Quadrados ($SS_{\text{tot}}$):
   $$
   SS_{\text{res}} = \sum_{i=1}^{m_{\text{teste}}} (y_i - \hat{y}_i)^2, \qquad SS_{\text{tot}} = \sum_{i=1}^{m_{\text{teste}}} (y_i - \bar{y})^2
   $$
   tem-se:
   $$
   R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
   $$
