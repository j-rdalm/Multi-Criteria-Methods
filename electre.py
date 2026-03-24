"""Implementação do método ELECTRE para os mesmos dados do TOPSIS/VIKOR/PROMETHEE.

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

try:
    from topsis import load_ergonomic_data
except ImportError:
    def load_ergonomic_data(excel_path: Path):
        df = pd.read_excel(excel_path)
        meta = df.iloc[:, :2].copy()
        indicators_df = df.iloc[:, 2:-1]
        matrix = indicators_df.values.astype(float)
        indicator_names = indicators_df.columns.tolist()
        return meta, matrix, indicator_names


def _compose_labels(meta: pd.DataFrame) -> List[str]:
    first = meta.iloc[:, 0].astype(str)
    second = meta.iloc[:, 1].astype(str)
    labels = [f"{i} - {d}" if d else i for i, d in zip(first, second, strict=False)]
    return labels


def electre(
    decision_matrix: np.ndarray,
    *,
    concordance_threshold: float = 0.5,
    discordance_threshold: float = 0.5,
    return_details: bool = False,
) -> np.ndarray | Dict[str, np.ndarray]:
    """Calcula o ranking ELECTRE para cada alternativa.

    O método ELECTRE compara pares de alternativas usando:
    - Matriz de concordância: mede o apoio dos critérios para i sobre k
    - Matriz de discordância: mede a oposição dos critérios para i sobre k
    - Matriz de outranking: i outranks k se concordância >= threshold E discordância <= threshold

    Assunções:
    - Critérios de minimização.
    - Pesos iguais.
    - Limiares de concordância e discordância configuráveis.

    Args:
        decision_matrix: Matriz de decisão (alternativas x critérios).
        concordance_threshold: Limiar mínimo de concordância (0-1).
        discordance_threshold: Limiar máximo de discordância (0-1).
        return_details: Se True, retorna detalhes intermediários.

    Returns:
        Se return_details=False: array com scores de outranking.
        Se return_details=True: dicionário com todas as matrizes intermediárias.
    """
    matrix = np.asarray(decision_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("A matriz de decisão deve ser bidimensional.")

    m, n = matrix.shape  # m alternativas, n critérios
    if n == 0 or m == 0:
        raise ValueError("É necessário pelo menos uma alternativa e um critério.")

    # Pesos iguais (soma = 1)
    weights = np.ones(n) / n

    # Normalização: para critérios de minimização, valores menores são melhores
    # Não precisamos normalizar para concordância/discordância, mas calculamos
    # os valores máximos e mínimos para cada critério
    col_max = matrix.max(axis=0)
    col_min = matrix.min(axis=0)
    col_range = col_max - col_min
    # Evitar divisão por zero
    col_range = np.where(col_range == 0, 1, col_range)

    # MATRIZ DE CONCORDÂNCIA C(i,k)
    # Para critérios de minimização: i é melhor que k se matrix[i,j] < matrix[k,j]
    # Concordância = soma dos pesos dos critérios onde i é melhor ou igual a k
    concordance = np.zeros((m, m), dtype=float)

    for j in range(n):
        col = matrix[:, j]
        # Para minimização: i melhor que k se col[i] <= col[k]
        # (incluímos igualdade como concordância)
        better_or_equal = col[:, None] <= col[None, :]
        concordance += weights[j] * better_or_equal.astype(float)

    # MATRIZ DE DISCORDÂNCIA D(i,k)
    # Discordância mede a oposição: quão pior i é comparado a k nos critérios onde k é melhor
    # Para critérios de minimização: discordância alta quando i é muito pior que k
    discordance = np.zeros((m, m), dtype=float)

    for j in range(n):
        col = matrix[:, j]
        # Para minimização: k é melhor que i se col[k] < col[i]
        # Discordância = diferença normalizada quando k é melhor
        diff = col[None, :] - col[:, None]  # diff[i,k] = col[k] - col[i]
        # Se k é melhor (diff > 0), há discordância
        # Normalizamos pela amplitude do critério
        if col_range[j] > 0:
            disc_j = np.maximum(0, diff) / col_range[j]
        else:
            disc_j = np.zeros_like(diff)
        # A discordância total é o máximo sobre todos os critérios
        discordance = np.maximum(discordance, disc_j)

    # MATRIZ DE OUTRANKING S(i,k)
    # i outranks k se:
    # - Concordância >= concordance_threshold E
    # - Discordância <= discordance_threshold
    outranking = (
        (concordance >= concordance_threshold) & (discordance <= discordance_threshold)
    ).astype(float)

    # Score de outranking: soma de quantas alternativas i outranks menos
    # quantas alternativas outrank i
    # (ignorar diagonal: i não outranks a si mesmo)
    np.fill_diagonal(outranking, 0)
    outranking_score = outranking.sum(axis=1) - outranking.sum(axis=0)

    if not return_details:
        return outranking_score

    return {
        "concordance_matrix": concordance,
        "discordance_matrix": discordance,
        "outranking_matrix": outranking,
        "outranking_score": outranking_score,
        "weights": weights,
        "concordance_threshold": concordance_threshold,
        "discordance_threshold": discordance_threshold,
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

    concordance_df = pd.DataFrame(
        details["concordance_matrix"], index=labels, columns=labels
    )
    discordance_df = pd.DataFrame(
        details["discordance_matrix"], index=labels, columns=labels
    )
    outranking_df = pd.DataFrame(
        details["outranking_matrix"], index=labels, columns=labels
    )
    scores_df = pd.DataFrame(
        {"Score ELECTRE": details["outranking_score"]}, index=labels
    )

    _print_df("Matriz de Concordância C(i,k)", concordance_df)
    _print_df("Matriz de Discordância D(i,k)", discordance_df)
    _print_df(
        f"Matriz de Outranking S(i,k) (c>={details['concordance_threshold']:.2f}, d<={details['discordance_threshold']:.2f})",
        outranking_df,
    )
    _print_df("Scores ELECTRE", scores_df)


def run_electre_from_excel(
    excel_path: Path,
    *,
    concordance_threshold: float = 0.5,
    discordance_threshold: float = 0.5,
    show_steps: bool = True,
) -> pd.DataFrame:
    meta, matrix, indicator_names = load_ergonomic_data(excel_path)

    details = electre(
        matrix,
        concordance_threshold=concordance_threshold,
        discordance_threshold=discordance_threshold,
        return_details=True,
    )
    score = details["outranking_score"]

    result = meta.copy()
    result["Score_ELECTRE"] = score
    # Quanto maior o score, melhor a alternativa
    result["Ranking"] = (
        result["Score_ELECTRE"].rank(ascending=False, method="dense").astype(int)
    )
    result = result.sort_values("Ranking").reset_index(drop=True)
    result.attrs["indicadores"] = indicator_names

    if show_steps:
        _print_steps(meta, details)

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula o ranking ELECTRE para o ficheiro ergonomic_indicators.xlsx"
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(__file__).with_name("ergonomic_indicators.xlsx"),
        help="Caminho para o Excel com os indicadores.",
    )
    parser.add_argument(
        "--concordance",
        type=float,
        default=0.5,
        help="Limiar de concordância (0-1). Padrão: 0.5",
    )
    parser.add_argument(
        "--discordance",
        type=float,
        default=0.5,
        help="Limiar de discordância (0-1). Padrão: 0.5",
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
    result = run_electre_from_excel(
        args.excel,
        concordance_threshold=args.concordance,
        discordance_threshold=args.discordance,
        show_steps=True,
    )
    if args.top:
        result = result.head(args.top)

    indicadores = ", ".join(result.attrs.get("indicadores", []))
    print(f"Indicadores considerados: {indicadores}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

