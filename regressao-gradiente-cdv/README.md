# Do Vale ao Modelo: Gradiente Descendente para Prever a Progressão da Diabetes

Projeto acadêmico de **Cálculo 2 (Cálculo Diferencial de Várias Variáveis)** que implementa, do zero em Python e NumPy, uma regressão linear múltipla treinada por **gradiente descendente**, sem utilizar `.fit()` ou funções prontas de treino.

## Contexto do Problema

Utilizamos o dataset **Diabetes Progression** (`load_diabetes(as_frame=True)` do scikit-learn, usado apenas para carregamento e validação opcional da solução fechada), contendo **442 pacientes** e **10 características numéricas** (idade, sexo, IMC/`bmi`, pressão arterial/`bp` e seis medidas sanguíneas `s1`–`s6`).

O alvo do modelo é a **estimativa do índice de progressão da diabetes um ano após a linha de base** (valor contínuo onde números maiores indicam maior avanço).

> **Aviso metodológico:** O modelo não prevê o estado de saúde do paciente nem realiza diagnóstico ou prognóstico clínico. Os coeficientes $\theta_j = \partial \hat{y} / \partial x_j$ representam correlações estatísticas marginais em dados padronizados, não relações causais.

## Estrutura do Projeto

```text
regressao-gradiente-cdv/
├── data/
│   ├── raw/
│   └── processed/
├── figuras/
├── notebooks/
│   └── 01_exploracao.ipynb
├── src/
│   ├── __init__.py
│   ├── dados.py
│   ├── gradiente.py
│   ├── metricas.py
│   └── graficos.py
├── tests/
│   └── test_gradiente.py
├── app.py
├── COMO_RODAR.md
├── Dockerfile
├── docker-compose.yml
├── main.py
├── requirements.txt
└── README.md
```

## Instalação e Execução

Para um guia passo a passo completo (via **Docker** em `localhost:8501` ou via **Python local**), consulte [COMO_RODAR.md](COMO_RODAR.md).

Para o relatório detalhado do funcionamento de cada módulo, métrica, gráfico da interface e uma seção dedicada exclusivamente à fundamentação matemática completa, consulte [RELATORIO.md](RELATORIO.md).

Resumo rápido com Docker:
```bash
docker compose up --build
# Acesse http://localhost:8501
```

## Abordagem para Visualização em 11 Dimensões

Com 10 características mais o termo de viés $\theta_0$, o vetor de parâmetros $\theta$ pertence a $\mathbb{R}^{11}$.
1. Primeiro treinamos um modelo reduzido com **2 características** (`bmi` e `s5`) para visualizar diretamente a descida sobre curvas de nível.
2. Em seguida, generalizamos para as **10 características** ($\theta \in \mathbb{R}^{11}$). Para os gráficos de superfície 3D, curvas de nível e campo vetorial, adotamos um **corte 2D no ponto ótimo** variando $(\theta_{\text{bmi}}, \theta_{\text{s5}})$ e mantendo os demais 9 parâmetros fixados em $\theta^*$.

## Mapeamento: Conceitos de Cálculo 2 × Código

| Conceito de Cálculo 2 | Significado Matemático | Onde está no Código |
| :--- | :--- | :--- |
| **Função de várias variáveis** | $J(\theta_0, \theta_1, \dots, \theta_{10}) = \frac{1}{2m}\|X\theta - y\|^2$ | [`custo`](src/gradiente.py) |
| **Regra da cadeia** | $\frac{\partial}{\partial \theta_j}\left[\frac{1}{2}(u_i)^2\right] = u_i \frac{\partial u_i}{\partial \theta_j}$, com $u_i = h_\theta(x^{(i)}) - y^{(i)}$ | [`gradiente`](src/gradiente.py) |
| **Derivadas parciais** | $\frac{\partial J}{\partial \theta_j} = \frac{1}{m}\sum_{i=1}^m (h_\theta(x^{(i)}) - y^{(i)}) x_j^{(i)}$; efeito marginal $\theta_j = \frac{\partial \hat{y}}{\partial x_j}$ | [`gradiente`](src/gradiente.py) e [`main.py`](main.py) |
| **Vetor gradiente** | $\nabla J(\theta) = \left(\frac{\partial J}{\partial \theta_0}, \dots, \frac{\partial J}{\partial \theta_{10}}\right)^T = \frac{1}{m}X^T(X\theta - y)$ | [`gradiente`](src/gradiente.py) |
| **Direção de máxima descida** | Passo iterativo $\theta \leftarrow \theta - \alpha \nabla J(\theta)$ na direção oposta a $\nabla J$ | [`descida_gradiente`](src/gradiente.py) |
| **Curvas de nível** | Conjuntos $J(\theta_i, \theta_j) = c$, ortogonais ao vetor gradiente $\nabla J$ | [`plotar_curvas_nivel_trajetoria`](src/graficos.py) |
| **Ponto crítico** | Condição de ótimo $\nabla J(\theta^*) = 0$ (parada quando $\|\nabla J\| < \text{tol}$) | [`descida_gradiente`](src/gradiente.py) e [`plotar_derivadas_parciais_otimo`](src/graficos.py) |
| **Matriz Hessiana** | $H = \nabla^2 J(\theta) = \frac{1}{m}X^T X$, autovalores $\lambda_k > 0$ garantem convexidade e explicam elipses | [`hessiana`](src/gradiente.py) e [`plotar_hessiana`](src/graficos.py) |
