"""Fuzzy TOPSIS para priorização de tarefas ergonómicas.

Lê o Excel `ergonomic_indicators.xlsx` da mesma forma que topsis.py:
- Coluna 1: identificador da tarefa.
- Coluna 2: descrição/movimento.
- Colunas 3 até N-1: indicadores numéricos crisp (energia, tempo, risco, etc.)
- Coluna N (última): escala de Borg (valores fuzzy)

Todos os critérios são de custo (maior valor = maior esforço). Os critérios
crisp são convertidos em números fuzzy triangulares com spreads definidos pelo
utilizador (δ): (x - δ, x, x + δ). Valores δ podem ser percentuais (negativos,
ex: -0.1 = 10%) ou absolutos (positivos, ex: 0.5).
Os valores da escala de Borg são fuzzificados como (b-1, b, b+1) truncados ao
intervalo [0, 20] por omissão.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TriangularFuzzyNumber:
    """Representa um número fuzzy triangular (l <= m <= u)."""

    l: float
    m: float
    u: float

    def __post_init__(self) -> None:
        if not (self.l <= self.m <= self.u):
            raise ValueError(f"TFN inválido: requer l <= m <= u, obtido {(self.l, self.m, self.u)}")

    def multiply_scalar(self, w: float) -> "TriangularFuzzyNumber":
        return TriangularFuzzyNumber(self.l * w, self.m * w, self.u * w)

    def invert_cost(self, best: "TriangularFuzzyNumber") -> "TriangularFuzzyNumber":
        """Normalização para critério de custo: (best / u, best / m, best / l)."""
        if self.l <= 0 or self.m <= 0 or self.u <= 0:
            raise ValueError("Não é possível normalizar TFN com componentes não positivas para custo.")
        return TriangularFuzzyNumber(best.l / self.u, best.m / self.m, best.u / self.l)


def tfn_distance(a: TriangularFuzzyNumber, b: TriangularFuzzyNumber) -> float:
    """Distância de vértice entre dois TFNs."""
    return float(np.sqrt(((a.l - b.l) ** 2 + (a.m - b.m) ** 2 + (a.u - b.u) ** 2) / 3))


def crisp_to_tfn(x: float, delta: float) -> TriangularFuzzyNumber:
    """Converte um valor crisp em TFN com spread δ: (x - δ, x, x + δ).
    
    Args:
        x: Valor crisp
        delta: Spread (delta) para criar o TFN. Se for negativo, será tratado como zero.
    
    Returns:
        TriangularFuzzyNumber com (x - delta, x, x + delta), garantindo l >= 0.
    """
    x_val = float(x)
    delta_val = max(0.0, float(delta))
    l = max(0.0, x_val - delta_val)
    m = x_val
    u = x_val + delta_val
    return TriangularFuzzyNumber(l, m, u)


def borg_to_tfn(borg_value: float, *, lower_spread: float = 1.0, upper_spread: float = 1.0) -> TriangularFuzzyNumber:
    """Fuzzifica a escala de Borg como (b-Δ, b, b+Δ) truncando ao [0, 20]."""
    b = float(borg_value)
    l = max(0.0, b - lower_spread)
    u = min(20.0, b + upper_spread)
    return TriangularFuzzyNumber(l, b, u)


def normalize_cost_matrix(matrix: List[List[TriangularFuzzyNumber]]) -> List[List[TriangularFuzzyNumber]]:
    """Normaliza todos os critérios (custo). Usa o melhor valor (menor) de cada critério."""
    transposed = list(zip(*matrix, strict=True))
    bests: List[TriangularFuzzyNumber] = []
    for crit_values in transposed:
        best_l = min(v.l for v in crit_values)
        best_m = min(v.m for v in crit_values)
        best_u = min(v.u for v in crit_values)
        bests.append(TriangularFuzzyNumber(best_l, best_m, best_u))

    normalized: List[List[TriangularFuzzyNumber]] = []
    for row in matrix:
        normalized.append([value.invert_cost(best) for value, best in zip(row, bests, strict=True)])
    return normalized


def apply_weights(
    normalized: List[List[TriangularFuzzyNumber]], weights: Sequence[float]
) -> List[List[TriangularFuzzyNumber]]:
    weighted: List[List[TriangularFuzzyNumber]] = []
    for row in normalized:
        weighted.append([v.multiply_scalar(w) for v, w in zip(row, weights, strict=True)])
    return weighted


def ideal_solutions(
    weighted: List[List[TriangularFuzzyNumber]],
) -> Tuple[List[TriangularFuzzyNumber], List[TriangularFuzzyNumber]]:
    transposed = list(zip(*weighted, strict=True))
    fpis: List[TriangularFuzzyNumber] = []
    fnis: List[TriangularFuzzyNumber] = []
    for crit_values in transposed:
        # Todos são custo: FPIS = mínimos; FNIS = máximos
        fpis.append(
            TriangularFuzzyNumber(
                min(v.l for v in crit_values),
                min(v.m for v in crit_values),
                min(v.u for v in crit_values),
            )
        )
        fnis.append(
            TriangularFuzzyNumber(
                max(v.l for v in crit_values),
                max(v.m for v in crit_values),
                max(v.u for v in crit_values),
            )
        )
    return fpis, fnis


def closeness_coefficients(
    weighted: List[List[TriangularFuzzyNumber]],
    fpis: List[TriangularFuzzyNumber],
    fnis: List[TriangularFuzzyNumber],
) -> Tuple[np.ndarray, np.ndarray]:
    """Devolve (closeness_to_best, effort_score=1-closeness)."""
    d_pos = []
    d_neg = []
    for row in weighted:
        d_p = sum(tfn_distance(v, p) for v, p in zip(row, fpis, strict=True))
        d_n = sum(tfn_distance(v, n) for v, n in zip(row, fnis, strict=True))
        d_pos.append(d_p)
        d_neg.append(d_n)

    d_pos_arr = np.asarray(d_pos, dtype=float)
    d_neg_arr = np.asarray(d_neg, dtype=float)
    closeness = d_neg_arr / (d_pos_arr + d_neg_arr)
    effort = 1.0 - closeness  # maior = mais próximo do pior caso (maior esforço)
    return closeness, effort


def load_ergonomic_data(excel_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Carrega dados ergonómicos do Excel seguindo o mesmo formato do topsis.py.
    
    Retorna:
        meta: DataFrame com colunas 1-2 (identificador e descrição)
        crisp_indicators: DataFrame com indicadores crisp (energia, tempo, risco)
        borg_series: Series com valores da escala de Borg (última coluna numérica)
    """
    if not excel_path.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {excel_path}")

    df = pd.read_excel(excel_path, header=0)
    if df.shape[1] < 4:
        raise ValueError("O ficheiro deve conter pelo menos duas colunas meta e dois indicadores (mínimo: energia/tempo/risco + Borg).")

    meta = df.iloc[:, :2].copy()
    indicators_df = df.iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    if indicators_df.isnull().any().any():
        raise ValueError("Foram detetados valores não numéricos ou vazios nos indicadores.")

    # Assume que as últimas 3 colunas são energia, tempo, risco (crisp)
    # e a última coluna é Borg (fuzzy)
    n_crisp = indicators_df.shape[1] - 1
    if n_crisp < 3:
        raise ValueError(f"Esperado pelo menos 3 indicadores crisp (energia, tempo, risco), encontrados {n_crisp}.")
    
    crisp_indicators = indicators_df.iloc[:, :n_crisp].copy()
    borg_series = indicators_df.iloc[:, -1].copy()
    
    return meta, crisp_indicators, borg_series


def build_fuzzy_matrix(
    crisp_indicators: pd.DataFrame,
    borg_series: pd.Series,
    crisp_deltas: Sequence[float],
) -> List[List[TriangularFuzzyNumber]]:
    """Constrói matriz fuzzy: critérios crisp convertidos em TFN com spreads, Borg fuzzificado.
    
    Args:
        crisp_indicators: DataFrame com valores crisp dos critérios
        borg_series: Series com valores da escala de Borg
        crisp_deltas: Lista de valores δ (delta) para cada critério crisp.
                     Pode ser valores absolutos ou percentuais (se negativo, será tratado como percentual).
                     Exemplo: [0.1, 0.1, 0.5] ou [-0.1, -0.1, 0.5] onde negativo = percentual.
    
    Returns:
        Matriz de TFNs: cada linha é uma alternativa, cada coluna é um critério.
    """
    n_crisp = crisp_indicators.shape[1]
    if len(crisp_deltas) != n_crisp:
        raise ValueError(
            f"Número de deltas ({len(crisp_deltas)}) não corresponde ao número de critérios crisp ({n_crisp})."
        )
    
    matrix: List[List[TriangularFuzzyNumber]] = []
    for idx, (_, row) in enumerate(crisp_indicators.iterrows()):
        crisp_tfns: List[TriangularFuzzyNumber] = []
        for val, delta in zip(row, crisp_deltas, strict=True):
            # Se delta é negativo, trata como percentual
            if delta < 0:
                delta_abs = abs(val * abs(delta))
            else:
                delta_abs = delta
            crisp_tfns.append(crisp_to_tfn(val, delta_abs))
        
        # Adiciona Borg como TFN fuzzificado (mantém inalterado: b-1, b, b+1)
        borg_tfn = borg_to_tfn(borg_series.iloc[idx])
        matrix.append(crisp_tfns + [borg_tfn])
    return matrix


def run_fuzzy_topsis(
    excel_path: Path,
    *,
    weights: Sequence[float],
    crisp_deltas: Sequence[float],
) -> pd.DataFrame:
    """Executa Fuzzy TOPSIS no ficheiro Excel.
    
    Args:
        excel_path: Caminho para o Excel com indicadores ergonómicos
        weights: Pesos para os critérios (deve ter n_crisp + 1 valores, onde o último é para Borg)
        crisp_deltas: Valores δ (delta) para cada critério crisp. Valores negativos são tratados
                     como percentuais (ex: -0.1 = 10%), valores positivos são absolutos.
    """
    meta, crisp_indicators, borg_series = load_ergonomic_data(excel_path)
    n_crisp = crisp_indicators.shape[1]
    n_criteria = n_crisp + 1  # crisp + Borg
    
    if len(crisp_deltas) != n_crisp:
        raise ValueError(
            f"O vetor de deltas deve ter {n_crisp} valores (um para cada critério crisp)."
        )
    
    matrix = build_fuzzy_matrix(crisp_indicators, borg_series, crisp_deltas)

    if len(weights) != n_criteria:
        raise ValueError(
            f"O vetor de pesos deve ter {n_criteria} valores "
            f"({n_crisp} para critérios crisp + 1 para Borg)."
        )
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()

    normalized = normalize_cost_matrix(matrix)
    weighted = apply_weights(normalized, weights)
    fpis, fnis = ideal_solutions(weighted)
    closeness, effort = closeness_coefficients(weighted, fpis, fnis)

    result = meta.copy()
    result["Closeness_melhor"] = closeness
    result["Esforco_fuzzy"] = effort
    result["Ranking"] = result["Esforco_fuzzy"].rank(ascending=False, method="dense").astype(int)
    result = result.sort_values("Ranking").reset_index(drop=True)
    result.attrs["criterios_crisp"] = list(crisp_indicators.columns)
    result.attrs["criterio_borg"] = borg_series.name if borg_series.name else "Borg"
    result.attrs["crisp_deltas"] = list(crisp_deltas)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuzzy TOPSIS para priorização ergonómica. "
        "Lê o Excel da mesma forma que topsis.py: colunas 1-2 são metadados, "
        "restantes são indicadores numéricos (última coluna = Borg)."
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(__file__).with_name("ergonomic_indicators.xlsx"),
        help="Caminho para o Excel com os indicadores.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Pesos para os critérios (número de critérios crisp + 1 para Borg). "
        "Se não especificado, usa pesos iguais. Serão normalizados internamente.",
    )
    parser.add_argument(
        "--deltas",
        nargs="+",
        type=float,
        default=None,
        help="Valores δ (delta) para cada critério crisp. "
        "Valores negativos são tratados como percentuais (ex: -0.1 = 10%% do valor). "
        "Valores positivos são absolutos. "
        "Exemplo: --deltas -0.1 -0.1 0.5 (10%% para energia, 10%% para tempo, 0.5 absoluto para RULA). "
        "Se não especificado, usa valores padrão: -0.1 (10%%) para os primeiros critérios, 0.5 para o último.",
    )
    parser.add_argument("--top", type=int, default=None, help="Mostra apenas as TOP-N tarefas.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # Carrega dados para determinar número de critérios
    meta, crisp_indicators, borg_series = load_ergonomic_data(args.excel)
    n_crisp = crisp_indicators.shape[1]
    n_criteria = n_crisp + 1
    
    # Define pesos (iguais por omissão)
    if args.weights is None:
        weights = [1.0] * n_criteria
    else:
        weights = args.weights
    
    # Define deltas (valores padrão específicos, se não forem dados na linha de comandos)
    if args.deltas is None:
        # Aqui definimos explicitamente os valores por omissão:
        # --deltas -0.10 -0.05 0.50
        crisp_deltas = [-0.05, -0.05, 0.5]
        if n_crisp != len(crisp_deltas):
            raise ValueError(
                f"Configuração padrão de deltas assume {len(crisp_deltas)} critérios crisp, "
                f"mas foram detetados {n_crisp}. "
                "Por favor, indique --deltas manualmente na linha de comandos."
            )
    else:
        crisp_deltas = args.deltas
    
    result = run_fuzzy_topsis(args.excel, weights=weights, crisp_deltas=crisp_deltas)
    if args.top:
        result = result.head(args.top)

    criterios_crisp = result.attrs.get("criterios_crisp", [])
    criterio_borg = result.attrs.get("criterio_borg", "Borg")
    deltas_used = result.attrs.get("crisp_deltas", [])
    
    print(f"Critérios crisp: {', '.join(criterios_crisp)}")
    print(f"Valores δ usados: {deltas_used}")
    print(f"Critério fuzzy (Borg): {criterio_borg} (fuzzificação: b-1, b, b+1)")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()


