"""Implementação simples do método TOPSIS para indicadores ergonómicos.

O ficheiro Excel (`ergonomic_indicators.xlsx`) deve ter:
* Linha 1: nomes dos indicadores.
* Coluna 1: identificador da tarefa.
* Coluna 2: descrição/movimento.
* Restantes colunas: valores numéricos dos indicadores.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def topsis(
    decision_matrix: np.ndarray,
    *,
    return_details: bool = False,
) -> np.ndarray | Dict[str, np.ndarray]:
    """Calcula o índice de proximidade relativa (TOPSIS) para cada alternativa."""
    matrix = np.asarray(decision_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("A matriz de decisão deve ser bidimensional.")

    n_alternatives, n_criteria = matrix.shape
    if n_criteria == 0:
        raise ValueError("É necessário pelo menos um critério.")

    # Pesos iguais (normalizados pela soma)
    weights = np.ones(n_criteria) / n_criteria
    # Todos os critérios são de minimização (custos)
    impacts_arr = np.full(n_criteria, -1, dtype=int)

    # Normalização vetorial
    column_norms = np.linalg.norm(matrix, axis=0)
    if np.any(column_norms == 0):
        raise ValueError("Pelo menos um critério tem norma zero (coluna constante).")
    normalized = matrix / column_norms

    # Aplicar pesos iguais (1/n) a cada critério
    weighted = normalized * weights

    ideal_best = np.where(impacts_arr == 1, np.max(weighted, axis=0), np.min(weighted, axis=0))
    ideal_worst = np.where(impacts_arr == 1, np.min(weighted, axis=0), np.max(weighted, axis=0))

    distance_best = np.linalg.norm(weighted - ideal_best, axis=1)
    distance_worst = np.linalg.norm(weighted - ideal_worst, axis=1)

    closeness = distance_worst / (distance_best + distance_worst)

    if return_details:
        return {
        "normalized": normalized,
        "weighted": weighted,
        "ideal_best": ideal_best,
        "ideal_worst": ideal_worst,
        "distance_best": distance_best,
        "distance_worst": distance_worst,
        "closeness": closeness,
    }
    return closeness


def load_ergonomic_data(
    excel_path: Path,
    *,
    drop_last_indicator: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Carrega meta, matriz de indicadores e nomes dos indicadores a partir do Excel.

    Se drop_last_indicator=True, a última coluna numérica (ex.: escala de Borg) é excluída.
    """
    if not excel_path.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {excel_path}")

    df = pd.read_excel(excel_path, header=0)
    if df.shape[1] < 3:
        raise ValueError("O ficheiro deve conter pelo menos duas colunas meta e um indicador.")
    if drop_last_indicator and df.shape[1] < 4:
        raise ValueError(
            "Com drop_last_indicator=True o ficheiro deve ter pelo menos 4 colunas "
            "(2 meta + 2 indicadores)."
        )

    meta = df.iloc[:, :2].copy()
    indicators_df = (
        df.iloc[:, 2:-1].apply(pd.to_numeric, errors="coerce")
        if drop_last_indicator
        else df.iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    )
    if indicators_df.isnull().any().any():
        raise ValueError("Foram detetados valores não numéricos ou vazios nos indicadores.")

    return meta, indicators_df.to_numpy(), list(indicators_df.columns)


def run_topsis_from_excel(excel_path: Path, *, show_steps: bool = True) -> pd.DataFrame:
    meta, matrix, indicator_names = load_ergonomic_data(excel_path)
    n_criteria = matrix.shape[1]

    details = topsis(matrix, return_details=True)
    closeness = details["closeness"]

    result = meta.copy()
    result["Indice_TOPSIS"] = closeness
    result["Ranking"] = result["Indice_TOPSIS"].rank(ascending=False, method="dense").astype(int)
    result = result.sort_values("Ranking").reset_index(drop=True)
    result.attrs["indicadores"] = indicator_names
    if show_steps:
        _print_steps(meta, indicator_names, details)
    return result


def _print_df(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(df.to_string())


def _compose_labels(meta: pd.DataFrame) -> List[str]:
    first = meta.iloc[:, 0].astype(str)
    second = meta.iloc[:, 1].astype(str)
    labels = [f"{i} - {d}" if d else i for i, d in zip(first, second, strict=False)]
    return labels


def _print_steps(meta: pd.DataFrame, indicator_names: List[str], details: Dict[str, np.ndarray]) -> None:
    labels = _compose_labels(meta)

    normalized_df = pd.DataFrame(details["normalized"], columns=indicator_names, index=labels)
    weighted_df = pd.DataFrame(details["weighted"], columns=indicator_names, index=labels)

    ideal_df = pd.DataFrame(
        [details["ideal_best"], details["ideal_worst"]],
        columns=indicator_names,
        index=["Ideal Melhor", "Ideal Pior"],
    )

    distance_df = pd.DataFrame(
        {
            "Distância ao Ideal Melhor": details["distance_best"],
            "Distância ao Ideal Pior": details["distance_worst"],
        },
        index=labels,
    )

    closeness_df = pd.DataFrame({"Índice TOPSIS": details["closeness"]}, index=labels)

    _print_df("Matriz Normalizada", normalized_df)
    _print_df("Matriz Normalizada e Ponderada", weighted_df)
    _print_df("Valores Ideais (Melhor/Pior)", ideal_df)
    _print_df("Distâncias Euclidianas", distance_df)
    _print_df("Pontuação TOPSIS", closeness_df)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula o ranking TOPSIS para o ficheiro ergonomic_indicators.xlsx"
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
    result = run_topsis_from_excel(args.excel, show_steps=True)
    if args.top:
        result = result.head(args.top)

    indicadores = ", ".join(result.attrs.get("indicadores", []))
    print(f"Indicadores considerados: {indicadores}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

