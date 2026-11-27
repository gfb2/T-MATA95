"""Testes unitários para o motor de gradiente descendente, dados e métricas."""

import numpy as np

from src.dados import carregar_dados, preparar_dados
from src.gradiente import (
    custo,
    descida_gradiente,
    gradiente,
    gradiente_numerico,
    hessiana,
    solucao_fechada,
)
from src.metricas import calcular_metricas


def test_gradiente_analitico_vs_diferencas_finitas() -> None:
    """Compara ∇J analítico com diferenças finitas centradas em cada componente."""
    rng = np.random.default_rng(7)
    X = np.column_stack([np.ones(60), rng.normal(size=(60, 4))])
    theta_verdadeiro = np.array([3.0, -1.5, 2.2, 0.4, -0.8])
    y = X @ theta_verdadeiro + rng.normal(scale=0.3, size=60)

    for theta_teste in [np.zeros(5), rng.normal(scale=2.0, size=5)]:
        g_analitico = gradiente(X, y, theta_teste)
        g_num = gradiente_numerico(X, y, theta_teste, h=1e-6)
        np.testing.assert_allclose(g_analitico, g_num, rtol=1e-6, atol=1e-6)


def test_descida_gradiente_converge_para_solucao_fechada() -> None:
    """Valida que θ final do gradiente descendente coincide com θ* = (XᵀX)⁻¹Xᵀy."""
    X_df, y_series = carregar_dados()
    dados = preparar_dados(X_df, y_series, semente=42)
    X_treino = dados["X_treino"]
    y_treino = dados["y_treino"]

    resultado = descida_gradiente(X_treino, y_treino, alpha=0.25, n_iter=15000, tol=1e-6)
    theta_gd = resultado["theta"]
    theta_exato = solucao_fechada(X_treino, y_treino)

    assert resultado["convergiu"] is True
    assert custo(X_treino, y_treino, theta_gd) < custo(X_treino, y_treino, np.zeros_like(theta_gd))
    np.testing.assert_allclose(theta_gd, theta_exato, rtol=1e-4, atol=1e-4)


def test_hessiana_definida_positiva() -> None:
    """Verifica que H = (1/m)XᵀX é simétrica com todos os autovalores positivos."""
    X_df, y_series = carregar_dados()
    dados = preparar_dados(X_df, y_series, semente=42)
    H, autovalores = hessiana(dados["X_treino"])

    np.testing.assert_allclose(H, H.T, atol=1e-12)
    assert np.all(autovalores > 0.0)


def test_zscore_apenas_no_treino() -> None:
    """Garante divisão 80/20, coluna de 1s e normalização z-score baseada só no treino."""
    X_df, y_series = carregar_dados()
    dados = preparar_dados(X_df, y_series, semente=42)
    X_treino = dados["X_treino"]
    X_teste = dados["X_teste"]

    assert X_treino.shape[0] + X_teste.shape[0] == len(X_df)
    assert np.allclose(X_treino[:, 0], 1.0)
    assert np.allclose(X_teste[:, 0], 1.0)
    np.testing.assert_allclose(X_treino[:, 1:].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(X_treino[:, 1:].std(axis=0, ddof=0), 1.0, atol=1e-12)


def test_metricas() -> None:
    """Valida MSE, RMSE, MAE e R² em previsões conhecidas."""
    y_real = np.array([10.0, 20.0, 30.0])
    y_pred_exato = np.array([10.0, 20.0, 30.0])
    m_exato = calcular_metricas(y_real, y_pred_exato)
    assert m_exato["MSE"] == 0.0
    assert m_exato["RMSE"] == 0.0
    assert m_exato["MAE"] == 0.0
    assert m_exato["R2"] == 1.0

    y_pred = np.array([12.0, 18.0, 30.0])
    m = calcular_metricas(y_real, y_pred)
    assert np.isclose(m["MSE"], 8.0 / 3.0)
    assert np.isclose(m["RMSE"], np.sqrt(8.0 / 3.0))
    assert np.isclose(m["MAE"], 4.0 / 3.0)
