"""Motor matemático da regressão linear via gradiente descendente (Cálculo 2)."""

import numpy as np


def custo(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Calcula a função de custo J(θ) = (1 / 2m) * ||Xθ - y||².

    Em Cálculo 2, J(θ) é uma função escalar de várias variáveis (θ₀, θ₁, ..., θₙ).
    O fator 1/2 simplifica o fator 2 que surge pela regra da cadeia ao derivar o quadrado.
    """
    m = len(y)
    residuo = X @ theta - y
    return float((residuo @ residuo) / (2.0 * m))


def gradiente(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Calcula o vetor gradiente ∇J(θ) = (1 / m) * Xᵀ(Xθ - y).

    Cada componente j de ∇J(θ) é a derivada parcial ∂J/∂θⱼ:
        ∂J/∂θⱼ = (1 / m) * Σᵢ (h_θ(x⁽ⁱ⁾) - y⁽ⁱ⁾) · xⱼ⁽ⁱ⁾
    obtida aplicando a regra da cadeia em g(u) = u²/2 com u = Xθ - y.
    O gradiente aponta na direção de maior crescimento de J(θ).
    """
    m = len(y)
    erro = X @ theta - y
    return (X.T @ erro) / m


def descida_gradiente(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    n_iter: int = 1000,
    tol: float = 1e-6,
    theta_inicial: np.ndarray | None = None,
) -> dict:
    """Minimiza J(θ) caminhando na direção oposta ao gradiente: θ ← θ - α∇J(θ).

    Para quando ||∇J(θ)|| < tol (aproximação de ponto crítico onde ∇J = 0)
    ou ao atingir n_iter iterações. Também interrompe se houver divergência numérica.
    """
    n_parametros = X.shape[1]
    theta = np.zeros(n_parametros, dtype=np.float64) if theta_inicial is None else theta_inicial.astype(np.float64).copy()

    historico_custo: list[float] = []
    historico_norma_grad: list[float] = []
    historico_theta: list[np.ndarray] = [theta.copy()]
    convergiu = False

    for _ in range(n_iter):
        j_atual = custo(X, y, theta)
        grad_atual = gradiente(X, y, theta)
        norma_grad = float(np.linalg.norm(grad_atual))

        if not np.isfinite(j_atual) or not np.isfinite(norma_grad):
            break

        historico_custo.append(j_atual)
        historico_norma_grad.append(norma_grad)

        if norma_grad < tol:
            convergiu = True
            break

        # Passo na direção de máxima descida (-∇J) com tamanho controlado por α
        theta = theta - alpha * grad_atual
        historico_theta.append(theta.copy())

    return {
        "theta": theta,
        "historico_custo": np.array(historico_custo, dtype=np.float64),
        "historico_norma_grad": np.array(historico_norma_grad, dtype=np.float64),
        "historico_theta": np.array(historico_theta, dtype=np.float64),
        "iteracoes": len(historico_custo),
        "convergiu": convergiu,
    }


def gradiente_numerico(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    h: float = 1e-5,
) -> np.ndarray:
    """Aproxima cada derivada parcial ∂J/∂θⱼ por diferenças finitas centradas.

    Fórmula: (J(θ + h·eⱼ) - J(θ - h·eⱼ)) / (2h), usada para validar ∇J analítico.
    """
    grad_num = np.zeros_like(theta, dtype=np.float64)
    for j in range(len(theta)):
        perturba = np.zeros_like(theta, dtype=np.float64)
        perturba[j] = h
        j_mais = custo(X, y, theta + perturba)
        j_menos = custo(X, y, theta - perturba)
        grad_num[j] = (j_mais - j_menos) / (2.0 * h)
    return grad_num


def solucao_fechada(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Calcula o ponto crítico exato θ* = (XᵀX)⁻¹Xᵀy (equações normais).

    Usada apenas para validação numérica do gradiente descendente.
    """
    return np.linalg.solve(X.T @ X, X.T @ y)


def hessiana(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcula a matriz Hessiana H = (1 / m) * XᵀX de J(θ) e seus autovalores.

    Como H contém as derivadas parciais de segunda ordem ∂²J/(∂θᵢ∂θⱼ) e é
    simétrica semi-definida positiva (definida positiva quando X tem posto completo),
    todos os autovalores são positivos, garantindo que J(θ) é estritamente convexa.
    """
    m = X.shape[0]
    H = (X.T @ X) / m
    autovalores = np.linalg.eigvalsh(H)
    return H, autovalores
