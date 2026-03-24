"""Implementação simples do método PROMETHEE II para os mesmos dados do TOPSIS/VIKOR.

O ficheiro Excel (`ergonomic_indicators.xlsx`) deve ter:
* Linha 1: nomes dos indicadores.
* Coluna 1: identificador da tarefa.
* Coluna 2: descrição/movimento.
* Restantes colunas: valores numéricos dos indicadores.

Assunções desta implementação:
* Todos os critérios são de minimização (custos).
* Todos os critérios têm pesos iguais.
* Função de preferência: função "usual" (0 ou 1).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from topsis import load_ergonomic_data


def _compose_labels(meta: pd.DataFrame) -> List[str]:
    first = meta.iloc[:, 0].astype(str)
    second = meta.iloc[:, 1].astype(str)
    labels = [f"{i} - {d}" if d else i for i, d in zip(first, second, strict=False)]
    return labels


def promethee_ii(
    decision_matrix: np.ndarray,
    *,
    return_details: bool = False,
) -> np.ndarray | Dict[str, np.ndarray]:
    """Calcula o fluxo líquido (PROMETHEE II) para cada alternativa.

    Assunções:
    - Critérios de minimização.
    - Função de preferência usual (0/1).
    - Pesos iguais.
    """
    matrix = np.asarray(decision_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("A matriz de decisão deve ser bidimensional.")

    m, n = matrix.shape  # m alternativas, n critérios
    if n == 0 or m == 0:
        raise ValueError("É necessário pelo menos uma alternativa e um critério.")

    # Pesos iguais (soma = 1)
    weights = np.ones(n) / n

    # Para critérios de minimização, uma alternativa i é preferida à k se x_i < x_k
    # Função usual: P_ij = 1 se i melhor que k, 0 caso contrário.
    # Vamos construir a matriz de preferência agregada π(i,k).
    preference = np.zeros((m, m), dtype=float)

    for j in range(n):
        # Valores da coluna j
        col = matrix[:, j]
        # Para minimização, i melhor que k se col[i] < col[k]
        diff = col[:, None] - col[None, :]  # diff[i,k] = col[i] - col[k]
        # i é melhor que k se diff < 0
        P_j = (diff < 0).astype(float)
        # Agregação ponderada
        preference += weights[j] * P_j

    # Fluxos positivos e negativos
    # φ+ (i) = média das preferências de i sobre os outros
    # φ- (i) = média das preferências dos outros sobre i
    # Nota: ignorar a diagonal (i contra i) – mas como é 0, não afeta a média se dividir por (m-1)
    phi_plus = preference.sum(axis=1) / (m - 1)
    phi_minus = preference.sum(axis=0) / (m - 1)

    net_flow = phi_plus - phi_minus

    if not return_details:
        return net_flow

    return {
        "preference_matrix": preference,
        "phi_plus": phi_plus,
        "phi_minus": phi_minus,
        "net_flow": net_flow,
        "weights": weights,
    }


def _print_df(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(df.to_string())


def _print_steps(
    meta: pd.DataFrame,
    details: Dict[str, np.ndarray],
) -> None:
    labels = _compose_labels(meta)

    pref_df = pd.DataFrame(details["preference_matrix"], index=labels, columns=labels)
    flows_df = pd.DataFrame(
        {
            "Fluxo positivo (phi+)": details["phi_plus"],
            "Fluxo negativo (phi-)": details["phi_minus"],
            "Fluxo líquido (phi)": details["net_flow"],
        },
        index=labels,
    )

    _print_df("Matriz de preferência agregada π(i,k)", pref_df)
    _print_df("Fluxos PROMETHEE II", flows_df)


def run_promethee_from_excel(
    excel_path: Path,
    *,
    show_steps: bool = True,
) -> pd.DataFrame:
    meta, matrix, indicator_names = load_ergonomic_data(excel_path)

    # 🔹 Ignore the last indicator column
    matrix = matrix[:, :-1]
    indicator_names = indicator_names[:-1]

    details = promethee_ii(matrix, return_details=True)
    net_flow = details["net_flow"]

    result = meta.copy()
    result["Fluxo_liquido_PROMETHEE"] = net_flow
    result["Ranking"] = result["Fluxo_liquido_PROMETHEE"].rank(
        ascending=False, method="dense"
    ).astype(int)

    result = result.sort_values("Ranking").reset_index(drop=True)
    result.attrs["indicadores"] = indicator_names

    if show_steps:
        _print_steps(meta, details)

    return result



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula o ranking PROMETHEE II para o ficheiro ergonomic_indicators.xlsx"
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(__file__).with_name("ergonomic_indicators.xlsx"),
        help="Caminho para o Excel com os indicadores.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Mostra apenas as TOP-N tarefas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_promethee_from_excel(args.excel, show_steps=True)
    if args.top:
        result = result.head(args.top)

    indicadores = ", ".join(result.attrs.get("indicadores", []))
    print(f"Indicadores considerados: {indicadores}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()


