"""Interface web interativa (Streamlit) para o projeto 'Do Vale ao Modelo'."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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

st.set_page_config(
    page_title="Do Vale ao Modelo — Gradiente Descendente",
    page_icon="📉",
    layout="wide",
)


@st.cache_data
def obter_dados_brutos() -> tuple[pd.DataFrame, pd.Series]:
    return carregar_dados()


def _exibir_figura(fig: plt.Figure) -> None:
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def main() -> None:
    st.title("Do Vale ao Modelo: Gradiente Descendente na Diabetes")
    st.markdown(
        "Projeto de **Cálculo 2 (Cálculo Diferencial de Várias Variáveis)** — "
        "regressão linear múltipla treinada do zero com NumPy para gerar a "
        "**estimativa do índice de progressão da diabetes um ano após a linha de base**."
    )
    st.info(
        "Nota metodológica: o modelo não realiza diagnóstico ou prognóstico clínico. "
        "Os coeficientes θⱼ = ∂ŷ/∂xⱼ expressam correlações estatísticas marginais, não causalidade."
    )

    X_df, y_series = obter_dados_brutos()
    todas_colunas = X_df.columns.tolist()

    with st.sidebar:
        st.header("Parâmetros do Gradiente Descendente")
        modo = st.radio(
            "Conjunto de características",
            ["Modelo completo (10 variáveis)", "Modelo reduzido (2 variáveis)"],
        )
        if modo == "Modelo reduzido (2 variáveis)":
            col_1 = st.selectbox("Característica 1 (eixo x)", todas_colunas, index=todas_colunas.index("bmi"))
            opcoes_2 = [c for c in todas_colunas if c != col_1]
            idx_s5 = opcoes_2.index("s5") if "s5" in opcoes_2 else 0
            col_2 = st.selectbox("Característica 2 (eixo y)", opcoes_2, index=idx_s5)
            colunas_treino = [col_1, col_2]
        else:
            colunas_treino = None
            col_1 = st.selectbox("Eixo x do corte 2D", todas_colunas, index=todas_colunas.index("bmi"))
            opcoes_2 = [c for c in todas_colunas if c != col_1]
            idx_s5 = opcoes_2.index("s5") if "s5" in opcoes_2 else 0
            col_2 = st.selectbox("Eixo y do corte 2D", opcoes_2, index=idx_s5)

        alpha = st.slider("Taxa de aprendizado (α)", min_value=0.01, max_value=0.45, value=0.25, step=0.01)
        n_iter = st.slider("Máximo de iterações", min_value=200, max_value=15000, value=6500, step=100)
        tol_exp = st.select_slider("Tolerância ||∇J|| < tol", options=[1e-3, 1e-4, 1e-5, 1e-6], value=1e-6)

    dados = preparar_dados(X_df, y_series, colunas=colunas_treino, semente=42)
    X_treino = dados["X_treino"]
    y_treino = dados["y_treino"]
    X_teste = dados["X_teste"]
    y_teste = dados["y_teste"]
    nomes = dados["nomes_atributos"]

    resultado = descida_gradiente(X_treino, y_treino, alpha=alpha, n_iter=n_iter, tol=tol_exp)
    theta_otimo = resultado["theta"]
    theta_fechado = solucao_fechada(X_treino, y_treino)

    y_pred_teste = X_teste @ theta_otimo
    metricas = calcular_metricas(y_teste, y_pred_teste)
    H, autovalores = hessiana(X_treino)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Iterações", f"{resultado['iteracoes']}")
    c2.metric("Convergiu?", "Sim" if resultado["convergiu"] else "Não")
    c3.metric("RMSE (Teste)", f"{metricas['RMSE']:.2f}")
    c4.metric("MAE (Teste)", f"{metricas['MAE']:.2f}")
    c5.metric("R² (Teste)", f"{metricas['R2']:.4f}")

    st.caption(
        f"Diferença máxima ||θ_GD − θ*||∞ em relação à solução fechada: "
        f"`{np.max(np.abs(theta_otimo - theta_fechado)):.3e}` | "
        f"Autovalores de H: min=`{autovalores.min():.4f}`, max=`{autovalores.max():.4f}` "
        f"(limite teórico de estabilidade: α < 2/λ_max = `{2.0 / autovalores.max():.4f}`)."
    )

    idx_i = nomes.index(col_1)
    idx_j = nomes.index(col_2)
    titulo_corte = (
        f"Corte 2D no ótimo (demais {len(nomes) - 2} parâmetros fixados em θ*)"
        if len(nomes) > 3
        else "Modelo reduzido (viés θ₀ fixado no ótimo)"
    )

    aba_superficie, aba_convergencia, aba_calculo, aba_teste = st.tabs(
        [
            "Superfície, Contornos e Campo",
            "Convergência e Sensibilidade α",
            "Gradiente, Derivadas e Hessiana",
            "Desempenho no Teste e Coeficientes",
        ]
    )

    with aba_superficie:
        col_a, col_b = st.columns(2)
        with col_a:
            _exibir_figura(
                plotar_superficie_custo_3d(
                    X_treino, y_treino, theta_otimo, resultado["historico_theta"], idx_i, idx_j, col_1, col_2
                )
            )
        with col_b:
            _exibir_figura(
                plotar_curvas_nivel_trajetoria(
                    X_treino,
                    y_treino,
                    theta_otimo,
                    resultado["historico_theta"],
                    idx_i,
                    idx_j,
                    col_1,
                    col_2,
                    titulo_extra=titulo_corte,
                )
            )
        _exibir_figura(
            plotar_campo_vetorial(
                X_treino, y_treino, theta_otimo, resultado["historico_theta"], idx_i, idx_j, col_1, col_2
            )
        )

    with aba_convergencia:
        _exibir_figura(
            plotar_convergencia(resultado["historico_custo"], resultado["historico_norma_grad"])
        )
        alphas_comp = sorted({0.01, 0.05, 0.1, 0.3, round(2.0 / autovalores.max() + 0.15, 2)})
        curvas_alpha = {
            a: descida_gradiente(X_treino, y_treino, alpha=a, n_iter=120, tol=1e-9)["historico_custo"]
            for a in alphas_comp
        }
        _exibir_figura(plotar_sensibilidade_alpha(curvas_alpha))

    with aba_calculo:
        grad_otimo = gradiente(X_treino, y_treino, theta_otimo)
        theta_verif = np.ones_like(theta_otimo) * 5.0
        grad_analitico = gradiente(X_treino, y_treino, theta_verif)
        grad_num = gradiente_numerico(X_treino, y_treino, theta_verif)

        col_e, col_f = st.columns(2)
        with col_e:
            _exibir_figura(plotar_derivadas_parciais_otimo(grad_otimo, nomes))
        with col_f:
            _exibir_figura(plotar_verificacao_gradiente(grad_analitico, grad_num, nomes))
        _exibir_figura(plotar_hessiana(H, autovalores, nomes))

    with aba_teste:
        _exibir_figura(plotar_previsto_vs_real(y_teste, y_pred_teste))
        st.subheader("Coeficientes ajustados (θⱼ = ∂ŷ/∂xⱼ em unidades padronizadas)")
        df_coef = pd.DataFrame({"Parâmetro": nomes, "θⱼ": theta_otimo, "|θⱼ|": np.abs(theta_otimo)})
        st.dataframe(df_coef.sort_values("|θⱼ|", ascending=False).drop(columns=["|θⱼ|"]), use_container_width=True)


if __name__ == "__main__":
    main()
