"""Carregamento, divisão e pré-processamento dos dados de diabetes."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes


def carregar_dados(
    salvar_raw: bool = False,
    caminho_raw: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Carrega o dataset Diabetes Progression em DataFrame e Series do Pandas.

    O alvo representa o índice de progressão da diabetes um ano após a linha de base.
    """
    dataset = load_diabetes(as_frame=True)
    X_df = dataset.data.copy()
    y_series = dataset.target.copy()
    y_series.name = "progressao"

    if salvar_raw and caminho_raw is not None:
        destino = Path(caminho_raw)
        destino.parent.mkdir(parents=True, exist_ok=True)
        df_completo = X_df.copy()
        df_completo[y_series.name] = y_series
        df_completo.to_csv(destino, index=False)

    return X_df, y_series


def preparar_dados(
    X_df: pd.DataFrame,
    y_series: pd.Series,
    colunas: list[str] | None = None,
    proporcao_teste: float = 0.2,
    semente: int = 42,
    salvar_processados: bool = False,
    dir_processados: str | Path | None = None,
) -> dict:
    """Divide em treino/teste (80/20), aplica z-score usando apenas o treino e adiciona coluna de 1s."""
    if colunas is not None:
        X_selecionado = X_df[colunas].copy()
    else:
        X_selecionado = X_df.copy()

    n_amostras = len(X_selecionado)
    rng = np.random.default_rng(semente)
    indices = rng.permutation(n_amostras)

    n_teste = int(round(n_amostras * proporcao_teste))
    idx_teste = indices[:n_teste]
    idx_treino = indices[n_teste:]

    X_treino_df = X_selecionado.iloc[idx_treino].reset_index(drop=True)
    X_teste_df = X_selecionado.iloc[idx_teste].reset_index(drop=True)
    y_treino = y_series.iloc[idx_treino].to_numpy(dtype=np.float64)
    y_teste = y_series.iloc[idx_teste].to_numpy(dtype=np.float64)

    # Estatísticas calculadas exclusivamente no conjunto de treino para evitar vazamento de dados
    media = X_treino_df.mean(axis=0)
    desvio = X_treino_df.std(axis=0, ddof=0)

    X_treino_norm = (X_treino_df - media) / desvio
    X_teste_norm = (X_teste_df - media) / desvio

    if salvar_processados and dir_processados is not None:
        pasta = Path(dir_processados)
        pasta.mkdir(parents=True, exist_ok=True)
        treino_out = X_treino_norm.copy()
        treino_out["progressao"] = y_treino
        teste_out = X_teste_norm.copy()
        teste_out["progressao"] = y_teste
        treino_out.to_csv(pasta / "treino_normalizado.csv", index=False)
        teste_out.to_csv(pasta / "teste_normalizado.csv", index=False)

    # Coluna de 1s na posição 0 para representar o termo de viés (intercepto) θ₀
    X_treino = np.column_stack([np.ones(len(X_treino_norm)), X_treino_norm.to_numpy(dtype=np.float64)])
    X_teste = np.column_stack([np.ones(len(X_teste_norm)), X_teste_norm.to_numpy(dtype=np.float64)])

    nomes_atributos = ["bias", *X_selecionado.columns.tolist()]

    return {
        "X_treino": X_treino,
        "X_teste": X_teste,
        "y_treino": y_treino,
        "y_teste": y_teste,
        "nomes_atributos": nomes_atributos,
        "media": media,
        "desvio": desvio,
    }
