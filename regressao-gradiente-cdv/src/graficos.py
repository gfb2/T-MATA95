"""Funções de visualização para os conceitos de Cálculo 2 aplicados ao gradiente descendente."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure

from src.gradiente import custo, gradiente

sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")


def _grade_corte_2d(
    X: np.ndarray,
    y: np.ndarray,
    theta_otimo: np.ndarray,
    idx_i: int,
    idx_j: int,
    trajetoria: np.ndarray | None = None,
    n_pontos: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gera malha 2D para J(θᵢ, θⱼ) mantendo as demais componentes fixadas em θ*."""
    if trajetoria is not None and len(trajetoria) > 0:
        vals_i = trajetoria[:, idx_i]
        vals_j = trajetoria[:, idx_j]
        min_i = min(vals_i.min(), theta_otimo[idx_i])
        max_i = max(vals_i.max(), theta_otimo[idx_i])
        min_j = min(vals_j.min(), theta_otimo[idx_j])
        max_j = max(vals_j.max(), theta_otimo[idx_j])
    else:
        min_i, max_i = theta_otimo[idx_i] - 20.0, theta_otimo[idx_i] + 20.0
        min_j, max_j = theta_otimo[idx_j] - 20.0, theta_otimo[idx_j] + 20.0

    margem_i = max(0.25 * (max_i - min_i), 5.0)
    margem_j = max(0.25 * (max_j - min_j), 5.0)

    eixo_i = np.linspace(min_i - margem_i, max_i + margem_i, n_pontos)
    eixo_j = np.linspace(min_j - margem_j, max_j + margem_j, n_pontos)
    grid_i, grid_j = np.meshgrid(eixo_i, eixo_j)
    grid_J = np.zeros_like(grid_i)

    theta_tmp = theta_otimo.copy()
    for r in range(n_pontos):
        for c in range(n_pontos):
            theta_tmp[idx_i] = grid_i[r, c]
            theta_tmp[idx_j] = grid_j[r, c]
            grid_J[r, c] = custo(X, y, theta_tmp)

    return grid_i, grid_j, grid_J


def plotar_superficie_custo_3d(
    X: np.ndarray,
    y: np.ndarray,
    theta_otimo: np.ndarray,
    trajetoria: np.ndarray,
    idx_i: int,
    idx_j: int,
    nome_i: str,
    nome_j: str,
) -> Figure:
    """a) Superfície de custo J(θᵢ, θⱼ) em 3D com a trajetória de descida."""
    grid_i, grid_j, grid_J = _grade_corte_2d(
        X, y, theta_otimo, idx_i, idx_j, trajetoria=trajetoria, n_pontos=50
    )

    # Avalia J ao longo do corte 2D seguindo os passos (θᵢ, θⱼ) da trajetória
    custos_traj = []
    theta_tmp = theta_otimo.copy()
    for passo in trajetoria:
        theta_tmp[idx_i] = passo[idx_i]
        theta_tmp[idx_j] = passo[idx_j]
        custos_traj.append(custo(X, y, theta_tmp))
    custos_traj = np.array(custos_traj)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(grid_i, grid_j, grid_J, cmap="viridis", alpha=0.78, edgecolor="none")
    ax.plot(
        trajetoria[:, idx_i],
        trajetoria[:, idx_j],
        custos_traj,
        color="crimson",
        linewidth=2.2,
        marker="o",
        markersize=3,
        label="Trajetória do gradiente",
    )
    ax.scatter(
        [theta_otimo[idx_i]],
        [theta_otimo[idx_j]],
        [custo(X, y, theta_otimo)],
        color="gold",
        edgecolor="black",
        s=90,
        zorder=5,
        label="Ponto crítico (θ*)",
    )

    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.1, label="Custo J(θ)")
    ax.set_xlabel(f"θ ({nome_i})")
    ax.set_ylabel(f"θ ({nome_j})")
    ax.set_zlabel("J(θ)")
    ax.set_title(f"Superfície de Custo J(θ) — Corte em ({nome_i}, {nome_j})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plotar_curvas_nivel_trajetoria(
    X: np.ndarray,
    y: np.ndarray,
    theta_otimo: np.ndarray,
    trajetoria: np.ndarray,
    idx_i: int,
    idx_j: int,
    nome_i: str,
    nome_j: str,
    titulo_extra: str = "",
) -> Figure:
    """b) Curvas de nível com trajetória e setas de -∇J perpendiculares às curvas."""
    grid_i, grid_j, grid_J = _grade_corte_2d(
        X, y, theta_otimo, idx_i, idx_j, trajetoria=trajetoria, n_pontos=70
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    niveis = np.geomspace(grid_J.min() + 1e-3, grid_J.max(), 22)
    contorno = ax.contour(grid_i, grid_j, grid_J, levels=niveis, cmap="viridis", linewidths=1.2)
    ax.clabel(contorno, inline=True, fontsize=8, fmt="%.0f")

    ax.plot(
        trajetoria[:, idx_i],
        trajetoria[:, idx_j],
        color="crimson",
        linewidth=2.0,
        label="Trajetória θ⁽ᵗ⁾",
    )

    # Desenha setas de -∇J em pontos espaçados da trajetória para mostrar ortogonalidade
    indices_setas = np.unique(np.linspace(0, max(len(trajetoria) - 2, 0), 10, dtype=int))
    for k in indices_setas:
        theta_corte = theta_otimo.copy()
        theta_corte[idx_i] = trajetoria[k, idx_i]
        theta_corte[idx_j] = trajetoria[k, idx_j]
        g = gradiente(X, y, theta_corte)
        direcao = np.array([-g[idx_i], -g[idx_j]])
        norma = np.linalg.norm(direcao)
        if norma > 1e-9:
            escala = 0.08 * max(grid_i.max() - grid_i.min(), grid_j.max() - grid_j.min())
            direcao_esc = (direcao / norma) * escala
            ax.annotate(
                "",
                xy=(trajetoria[k, idx_i] + direcao_esc[0], trajetoria[k, idx_j] + direcao_esc[1]),
                xytext=(trajetoria[k, idx_i], trajetoria[k, idx_j]),
                arrowprops=dict(arrowstyle="->", color="navy", lw=1.8),
            )

    ax.scatter(
        [theta_otimo[idx_i]],
        [theta_otimo[idx_j]],
        color="gold",
        edgecolor="black",
        s=110,
        zorder=6,
        label="Ponto crítico (θ*)",
    )
    ax.set_xlabel(f"θ ({nome_i})")
    ax.set_ylabel(f"θ ({nome_j})")
    titulo = f"Curvas de Nível, Trajetória e Direção -∇J ({nome_i} × {nome_j})"
    if titulo_extra:
        titulo += f"\n{titulo_extra}"
    ax.set_title(titulo)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plotar_campo_vetorial(
    X: np.ndarray,
    y: np.ndarray,
    theta_otimo: np.ndarray,
    trajetoria: np.ndarray,
    idx_i: int,
    idx_j: int,
    nome_i: str,
    nome_j: str,
) -> Figure:
    """c) Campo vetorial do gradiente (-∇J normalizado) sobre o mapa de contornos."""
    grid_i, grid_j, grid_J = _grade_corte_2d(
        X, y, theta_otimo, idx_i, idx_j, trajetoria=trajetoria, n_pontos=60
    )

    eixo_i_q = np.linspace(grid_i.min(), grid_i.max(), 16)
    eixo_j_q = np.linspace(grid_j.min(), grid_j.max(), 16)
    qi, qj = np.meshgrid(eixo_i_q, eixo_j_q)
    ui = np.zeros_like(qi)
    vj = np.zeros_like(qj)

    theta_tmp = theta_otimo.copy()
    for r in range(qi.shape[0]):
        for c in range(qi.shape[1]):
            theta_tmp[idx_i] = qi[r, c]
            theta_tmp[idx_j] = qj[r, c]
            g = gradiente(X, y, theta_tmp)
            vec = np.array([-g[idx_i], -g[idx_j]])
            norma = np.linalg.norm(vec)
            if norma > 1e-12:
                vec = vec / norma
            ui[r, c] = vec[0]
            vj[r, c] = vec[1]

    fig, ax = plt.subplots(figsize=(9, 7))
    cf = ax.contourf(grid_i, grid_j, grid_J, levels=22, cmap="viridis", alpha=0.75)
    ax.contour(grid_i, grid_j, grid_J, levels=22, colors="white", linewidths=0.5, alpha=0.5)
    ax.quiver(qi, qj, ui, vj, color="white", alpha=0.9, scale=24)
    ax.scatter(
        [theta_otimo[idx_i]],
        [theta_otimo[idx_j]],
        color="crimson",
        edgecolor="white",
        s=100,
        zorder=5,
        label="Mínimo global (∇J = 0)",
    )

    fig.colorbar(cf, ax=ax, label="Custo J(θ)")
    ax.set_xlabel(f"θ ({nome_i})")
    ax.set_ylabel(f"θ ({nome_j})")
    ax.set_title(f"Campo Vetorial de Máxima Descida (-∇J) — ({nome_i}, {nome_j})")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plotar_convergencia(
    historico_custo: np.ndarray,
    historico_norma_grad: np.ndarray,
) -> Figure:
    """d) Convergência do custo J(θ) (escala log) e norma ||∇J(θ)|| por iteração."""
    iteracoes = np.arange(1, len(historico_custo) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(iteracoes, historico_custo, color="royalblue", linewidth=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Iteração")
    axes[0].set_ylabel("Custo J(θ) (escala log)")
    axes[0].set_title("Convergência da Função de Custo")

    axes[1].plot(iteracoes, historico_norma_grad, color="darkorange", linewidth=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Iteração")
    axes[1].set_ylabel("||∇J(θ)|| (escala log)")
    axes[1].set_title("Decaimento da Norma do Gradiente")

    fig.tight_layout()
    return fig


def plotar_derivadas_parciais_otimo(
    grad_otimo: np.ndarray,
    nomes_atributos: list[str],
) -> Figure:
    """e) Derivadas parciais ∂J/∂θⱼ no ponto ótimo (próximas de zero)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    cores = ["teal" if abs(v) < 1e-3 else "crimson" for v in grad_otimo]
    ax.bar(nomes_atributos, np.abs(grad_otimo), color=cores, edgecolor="black", alpha=0.85)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Parâmetro θⱼ")
    ax.set_ylabel("|∂J/∂θⱼ| no ótimo")
    ax.set_title("Derivadas Parciais no Ponto Crítico (∇J(θ*) ≈ 0)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plotar_verificacao_gradiente(
    grad_analitico: np.ndarray,
    grad_numerico: np.ndarray,
    nomes_atributos: list[str],
) -> Figure:
    """f) Erro absoluto entre gradiente analítico e numérico em escala log."""
    erro_abs = np.abs(grad_analitico - grad_numerico) + 1e-16

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(nomes_atributos, erro_abs, color="slateblue", edgecolor="black", alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlabel("Componente θⱼ")
    ax.set_ylabel("|∇J_analítico - ∇J_numérico| (escala log)")
    ax.set_title("Verificação do Gradiente: Analítico vs. Diferenças Finitas")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plotar_sensibilidade_alpha(curvas_alpha: dict[float, np.ndarray]) -> Figure:
    """g) Curvas de J(θ) para diferentes taxas de aprendizado α (incluindo divergência)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for alpha, hist in sorted(curvas_alpha.items()):
        rotulo = f"α = {alpha}"
        if len(hist) > 1 and (hist[-1] > hist[0] * 1.5 or not np.isfinite(hist[-1])):
            rotulo += " (diverge)"
        ax.plot(np.arange(1, len(hist) + 1), hist, linewidth=2, label=rotulo)

    ax.set_yscale("log")
    ax.set_xlabel("Iteração")
    ax.set_ylabel("Custo J(θ) (escala log)")
    ax.set_title("Sensibilidade à Taxa de Aprendizado α")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plotar_hessiana(
    H: np.ndarray,
    autovalores: np.ndarray,
    nomes_atributos: list[str],
) -> Figure:
    """h) Matriz Hessiana H = (1/m)XᵀX e seus autovalores positivos (convexidade)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.heatmap(
        H,
        xticklabels=nomes_atributos,
        yticklabels=nomes_atributos,
        cmap="coolwarm",
        center=0.0,
        ax=axes[0],
        cbar_kws={"label": "∂²J / (∂θᵢ∂θⱼ)"},
    )
    axes[0].set_title("Matriz Hessiana H = (1/m) XᵀX")
    plt.setp(axes[0].get_xticklabels(), rotation=35, ha="right")

    kappa = autovalores.max() / autovalores.min()
    axes[1].bar(
        [f"λ{k+1}" for k in range(len(autovalores))],
        autovalores,
        color="seagreen",
        edgecolor="black",
        alpha=0.85,
    )
    axes[1].set_xlabel("Autovalores (ordenados)")
    axes[1].set_ylabel("λₖ")
    axes[1].set_title(f"Autovalores de H (todos > 0 ⇒ J convexa | κ = {kappa:.2f})")

    fig.tight_layout()
    return fig


def plotar_previsto_vs_real(y_real: np.ndarray, y_pred: np.ndarray) -> Figure:
    """i) Previsto × real no conjunto de teste (linha y = x) e histograma dos resíduos."""
    residuos = y_real - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    axes[0].scatter(y_real, y_pred, alpha=0.75, color="royalblue", edgecolor="white")
    lim_min = min(y_real.min(), y_pred.min())
    lim_max = max(y_real.max(), y_pred.max())
    axes[0].plot([lim_min, lim_max], [lim_min, lim_max], "r--", linewidth=2, label="y = x (ideal)")
    axes[0].set_xlabel("Índice real de progressão")
    axes[0].set_ylabel("Índice previsto de progressão")
    axes[0].set_title("Previsto × Real no Conjunto de Teste")
    axes[0].legend(loc="best")

    sns.histplot(residuos, kde=True, bins=18, color="coral", ax=axes[1])
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Resíduo (y_real − y_previsto)")
    axes[1].set_ylabel("Frequência")
    axes[1].set_title("Distribuição dos Resíduos no Teste")

    fig.tight_layout()
    return fig
