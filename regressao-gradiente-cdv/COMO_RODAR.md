# Passo a Passo para Rodar o Projeto Localmente

Este guia explica como executar a interface web em `http://localhost:8501` usando **Docker** (recomendado) ou diretamente via **Python local**, além de como rodar os testes e gerar as figuras estáticas.

---

## Opção 1: Rodando em Container Docker (Recomendado)

### Pré-requisitos
- **Docker** e **Docker Compose** instalados (no Windows/macOS, instale e abra o **Docker Desktop**).

### Passo 1 — Acessar a pasta do projeto
```bash
cd regressao-gradiente-cdv
```

### Passo 2 — Construir a imagem e subir o container
```bash
docker compose up --build
```
*(Opcional: para rodar em segundo plano, use `docker compose up --build -d`.)*

### Passo 3 — Acessar a interface web
Abra o navegador e acesse:
- **URL:** `http://localhost:8501`

Na interface, você pode alternar entre o modelo de 2 e 10 características, ajustar a taxa de aprendizado $\alpha$, o máximo de iterações e a tolerância $\|\nabla J\| < \text{tol}$, além de explorar todos os gráficos de Cálculo 2.

### Passo 4 — Encerrar o container
Se estiver rodando no terminal em primeiro plano, pressione `Ctrl + C`.
Se estiver em segundo plano (`-d`), execute:
```bash
docker compose down
```

### Comandos Docker equivalentes (sem `docker compose`)
```bash
docker build -t regressao-gradiente-cdv .
docker run --rm -p 8501:8501 --name regressao-gradiente-cdv regressao-gradiente-cdv
```

---

## Opção 2: Rodando Diretamente em Python Local (Sem Docker)

### Pré-requisitos
- Python 3.11+ instalado.

### Passo 1 — Criar e ativar o ambiente virtual
```bash
cd regressao-gradiente-cdv
python -m venv .venv
```
Ative o ambiente:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### Passo 2 — Instalar as dependências
```bash
pip install -r requirements.txt
```

### Passo 3 — Subir a interface web no localhost
```bash
streamlit run app.py
```
Acesse `http://localhost:8501` no navegador.

---

## Comandos Úteis (Testes e Pipeline em CLI)

- **Rodar os testes unitários (gradiente numérico vs. analítico, solução fechada, Hessiana, métricas):**
  ```bash
  pytest -v
  ```
  *(Ou dentro do container: `docker compose exec web pytest -v`)*

- **Gerar todas as figuras estáticas em `figuras/` e imprimir métricas no terminal:**
  ```bash
  python main.py
  ```
