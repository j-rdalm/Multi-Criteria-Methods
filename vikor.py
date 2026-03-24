"""Implementação simples do método VIKOR para os mesmos dados do TOPSIS.

O ficheiro Excel (`ergonomic_indicators.xlsx`) deve ter:
* Linha 1: nomes dos indicadores.
* Coluna 1: identificador da tarefa.
* Coluna 2: descrição/movimento.
* Restantes colunas: valores numéricos dos indicadores.

Assunções desta implementação:
* Todos os critérios são de minimização (custos).
* Todos os critérios têm pesos iguais.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from topsis import load_ergonomic_data


def vikor(
    decision_matrix: np.ndarray,
    v: float = 0.5,
    *,
    return_details: bool = False,
) -> np.ndarray | Dict[str, np.ndarray]:
    """Calcula o índice VIKOR (Q) para cada alternativa.

    Parâmetros
    ----------
    decision_matrix : np.ndarray
        Matriz de decisão (alternativas x critérios).
    v : float, opcional
        Parâmetro de compromisso (0 <= v <= 1). Por omissão 0.5.
    return_details : bool, opcional
        Se True, devolve também os valores intermédios (S, R, Q, etc.).
    """
    matrix = np.asarray(decision_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("A matriz de decisão deve ser bidimensional.")

    n_alternatives, n_criteria = matrix.shape
    if n_criteria == 0:
        raise ValueError("É necessário pelo menos um critério.")
    if not (0.0 <= v <= 1.0):
        raise ValueError("Parâmetro v deve estar entre 0 e 1.")

    # Pesos iguais (soma = 1)
    weights = np.ones(n_criteria) / n_criteria

    # Critérios de minimização:
    # f* (melhor) = mínimo, f- (pior) = máximo
    f_star = np.min(matrix, axis=0)
    f_minus = np.max(matrix, axis=0)

    # Evitar divisão por zero se algum critério for constante
    denom = f_minus - f_star
    denom[denom == 0] = 1e-12

    # Distâncias normalizadas para cada critério (quanto maior, pior)
    d = (matrix - f_star) / denom

    # Medida agregada S_i (soma ponderada)
    S = np.sum(weights * d, axis=1)
    # Medida R_i (pior critério ponderado)
    R = np.max(weights * d, axis=1)

    S_star, S_minus = np.min(S), np.max(S)
    R_star, R_minus = np.min(R), np.max(R)

    # Mostrar valores extremos de S e R 
    print("\nExtremos de S e R")
    print("-----------------")
    print(f"S* (melhor) = {S_star:.6f}, S- (pior) = {S_minus:.6f}")
    print(f"R* (melhor) = {R_star:.6f}, R- (pior) = {R_minus:.6f}")

    # Evitar divisão por zero nos denominadores de Q
    S_range = S_minus - S_star
    R_range = R_minus - R_star
    if S_range == 0:
        S_range = 1e-12
    if R_range == 0:
        R_range = 1e-12

    Q = v * ((S - S_star) / S_range) + (1 - v) * ((R - R_star) / R_range)

    if not return_details:
        return Q

    return {
        "d": d,
        "S": S,
        "R": R,
        "Q": Q,
        "f_star": f_star,
        "f_minus": f_minus,
        "weights": weights,
    }


def _compose_labels(meta: pd.DataFrame) -> List[str]:
    first = meta.iloc[:, 0].astype(str)
    second = meta.iloc[:, 1].astype(str)
    labels = [f"{i} - {d}" if d else i for i, d in zip(first, second, strict=False)]
    return labels


def _print_df(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(df.to_string())


def _print_steps(
    meta: pd.DataFrame,
    indicator_names: List[str],
    details: Dict[str, np.ndarray],
) -> None:
    labels = _compose_labels(meta)

    d_df = pd.DataFrame(details["d"], columns=indicator_names, index=labels)
    SRQ_df = pd.DataFrame(
        {"S": details["S"], "R": details["R"], "Q (VIKOR)": details["Q"]},
        index=labels,
    )
    ideal_df = pd.DataFrame(
        [details["f_star"], details["f_minus"]],
        columns=indicator_names,
        index=["Melhor (f*)", "Pior (f-)"],
    )

    _print_df("Distâncias normalizadas (d_ij)", d_df)
    _print_df("Valores agregados S, R e Q", SRQ_df)
    _print_df("Valores Ideais (f* e f-)", ideal_df)


def run_vikor_from_excel(
    excel_path: Path,
    *,
    v: float = 0.5,
    show_steps: bool = True,
) -> pd.DataFrame:
    meta, matrix, indicator_names = load_ergonomic_data(excel_path)

    # 👉 REMOVER A ÚLTIMA COLUNA (indicador)
    matrix = matrix[:, :-1]
    indicator_names = indicator_names[:-1]

    details = vikor(matrix, v=v, return_details=True)
    Q = details["Q"]

    result = meta.copy()
    result["Indice_VIKOR"] = Q
    # Quanto menor Q, melhor a alternativa
    result["Ranking"] = (
        result["Indice_VIKOR"]
        .rank(ascending=True, method="dense")
        .astype(int)
    )
    result = result.sort_values("Ranking").reset_index(drop=True)
    result.attrs["indicadores"] = indicator_names

    if show_steps:
        _print_steps(meta, indicator_names, details)

    return result



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula o ranking VIKOR para o ficheiro ergonomic_indicators.xlsx"
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(__file__).with_name("ergonomic_indicators.xlsx"),
        help="Caminho para o Excel com os indicadores.",
    )
    parser.add_argument(
        "--v",
        type=float,
        default=0.5,
        help="Parâmetro de compromisso v (entre 0 e 1). Por omissão 0.5.",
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
    result = run_vikor_from_excel(args.excel, v=args.v, show_steps=True)
    if args.top:
        result = result.head(args.top)

    indicadores = ", ".join(result.attrs.get("indicadores", []))
    print(f"Indicadores considerados: {indicadores}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()


