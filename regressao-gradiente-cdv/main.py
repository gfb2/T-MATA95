"""Orquestração principal do projeto 'Do Vale ao Modelo'."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.dados import carregar_dados, preparar_dados
from src.gradiente import (
    descida_gradiente,
    gradiente,
    gradiente_numerico,
    hessiana,
    solucao_fechada,
)
from src.graficos import (
    plotar_campo_vetorial,
    plotar_convergencia,
    plotar_curvas_nivel_trajetoria,
    plotar_derivadas_parciais_otimo,
    plotar_hessiana,
    plotar_previsto_vs_real,
    plotar_sensibilidade_alpha,
    plotar_superficie_custo_3d,
    plotar_verificacao_gradiente,
)
from src.metricas import calcular_metricas


def main() -> None:
    raiz = Path(__file__).resolve().parent
    dir_figuras = raiz / "figuras"
    dir_figuras.mkdir(parents=True, exist_ok=True)

    # 1. Carregar dataset
    X_df, y_series = carregar_dados(
        salvar_raw=True,
        caminho_raw=raiz / "data" / "raw" / "diabetes_raw.csv",
    )

    # =========================================================================
    # ETAPA 1: Teste inicial com 2 características (bmi, s5) para visualização
    # =========================================================================
    dados_2d = preparar_dados(X_df, y_series, colunas=["bmi", "s5"], semente=42)
    res_2d = descida_gradiente(
        dados_2d["X_treino"],
        dados_2d["y_treino"],
        alpha=0.1,
        n_iter=1000,
        tol=1e-6,
    )
    y_pred_2d = dados_2d["X_teste"] @ res_2d["theta"]
    metricas_2d = calcular_metricas(dados_2d["y_teste"], y_pred_2d)

    print("=== ETAPA 1: Modelo com 2 características (bmi, s5) ===")
    print(f"Iterações: {res_2d['iteracoes']} | Convergiu: {res_2d['convergiu']}")
    print(f"Métricas (teste): {metricas_2d}\n")

    fig_2d = plotar_curvas_nivel_trajetoria(
        dados_2d["X_treino"],
        dados_2d["y_treino"],
        res_2d["theta"],
        res_2d["historico_theta"],
        idx_i=1,
        idx_j=2,
        nome_i="bmi",
        nome_j="s5",
        titulo_extra="Modelo reduzido com 2 características (viés θ₀ fixado no ótimo)",
    )
    fig_2d.savefig(dir_figuras / "00_curvas_nivel_2_features.png", dpi=150)
    plt.close(fig_2d)

    # =========================================================================
    # ETAPA 2: Generalização para as 10 características (espaço θ ∈ ℝ¹¹)
    # Abordagem para contornos em 11D: corte 2D em (bmi, s5) com os demais
    # 9 parâmetros fixados no ponto ótimo θ*.
    # =========================================================================
    dados = preparar_dados(
        X_df,
        y_series,
        semente=42,
        salvar_processados=True,
        dir_processados=raiz / "data" / "processed",
    )
    X_treino = dados["X_treino"]
    y_treino = dados["y_treino"]
    X_teste = dados["X_teste"]
    y_teste = dados["y_teste"]
    nomes = dados["nomes_atributos"]

    resultado = descida_gradiente(X_treino, y_treino, alpha=0.25, n_iter=15000, tol=1e-6)
    theta_otimo = resultado["theta"]
    theta_fechado = solucao_fechada(X_treino, y_treino)

    y_pred_teste = X_teste @ theta_otimo
    metricas = calcular_metricas(y_teste, y_pred_teste)

    H, autovalores = hessiana(X_treino)
    grad_no_otimo = gradiente(X_treino, y_treino, theta_otimo)

    # Verificação de gradiente em ponto inicial não nulo para comparar analítico vs numérico
    theta_teste_grad = np.ones_like(theta_otimo) * 5.0
    grad_analitico = gradiente(X_treino, y_treino, theta_teste_grad)
    grad_num = gradiente_numerico(X_treino, y_treino, theta_teste_grad)

    # Sensibilidade a α (incluindo α = 0.65, que diverge pois α > 2/λ_max)
    alphas = [0.01, 0.05, 0.1, 0.3, 0.65]
    curvas_alpha = {
        a: descida_gradiente(X_treino, y_treino, alpha=a, n_iter=120, tol=1e-9)["historico_custo"]
        for a in alphas
    }

    print("=== ETAPA 2: Modelo completo com 10 características (θ ∈ ℝ¹¹) ===")
    print(f"Iterações: {resultado['iteracoes']} | Convergiu: {resultado['convergiu']}")
    print(f"Diferença máxima ||θ_GD - θ*||∞: {np.max(np.abs(theta_otimo - theta_fechado)):.6e}")
    print(f"Autovalores da Hessiana: min={autovalores.min():.4f}, max={autovalores.max():.4f}")
    print("Métricas no conjunto de teste (estimativa do índice de progressão em 1 ano):")
    for chave, valor in metricas.items():
        print(f"  {chave}: {valor:.4f}")

    print("\nInterpretação dos coeficientes (θⱼ = ∂ŷ/∂xⱼ, em unidades padronizadas):")
    print("Nota: coeficientes expressam correlação estatística, não relação causal.")
    for nome, coef in zip(nomes, theta_otimo):
        print(f"  {nome:<6}: {coef:+.4f}")

    # Índices de 'bmi' e 's5' para o corte 2D
    idx_bmi = nomes.index("bmi")
    idx_s5 = nomes.index("s5")

    figuras = {
        "a_superficie_3d.png": plotar_superficie_custo_3d(
            X_treino, y_treino, theta_otimo, resultado["historico_theta"], idx_bmi, idx_s5, "bmi", "s5"
        ),
        "b_curvas_nivel_trajetoria.png": plotar_curvas_nivel_trajetoria(
            X_treino,
            y_treino,
            theta_otimo,
            resultado["historico_theta"],
            idx_bmi,
            idx_s5,
            "bmi",
            "s5",
            titulo_extra="Corte 2D no ótimo (demais 9 parâmetros fixados em θ*)",
        ),
        "c_campo_vetorial.png": plotar_campo_vetorial(
            X_treino, y_treino, theta_otimo, resultado["historico_theta"], idx_bmi, idx_s5, "bmi", "s5"
        ),
        "d_convergencia.png": plotar_convergencia(
            resultado["historico_custo"], resultado["historico_norma_grad"]
        ),
        "e_derivadas_parciais_otimo.png": plotar_derivadas_parciais_otimo(grad_no_otimo, nomes),
        "f_verificacao_gradiente.png": plotar_verificacao_gradiente(grad_analitico, grad_num, nomes),
        "g_sensibilidade_alpha.png": plotar_sensibilidade_alpha(curvas_alpha),
        "h_hessiana.png": plotar_hessiana(H, autovalores, nomes),
        "i_previsto_vs_real.png": plotar_previsto_vs_real(y_teste, y_pred_teste),
    }

    for nome_arquivo, fig in figuras.items():
        fig.savefig(dir_figuras / nome_arquivo, dpi=150)
        plt.close(fig)

    print(f"\nFiguras salvas com sucesso em: {dir_figuras}")


if __name__ == "__main__":
    main()
