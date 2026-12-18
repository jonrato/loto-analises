import numpy as np
import pandas as pd

from src.loader import BALL_COLUMNS


TOTAL_NUMBERS = 25
DRAW_SIZE = 15
EXPECTED_PROBABILITY = DRAW_SIZE / TOTAL_NUMBERS


def build_binary_matrix(
    df: pd.DataFrame,
) -> np.ndarray:
    balls = df[BALL_COLUMNS].to_numpy(
        dtype=np.int64
    )

    matrix = np.zeros(
        (len(df), TOTAL_NUMBERS),
        dtype=np.uint8,
    )

    rows = np.arange(len(df))[:, None]

    matrix[rows, balls - 1] = 1

    return matrix


def calculate_frequency(
    matrix: np.ndarray,
    window: int | None = None,
) -> pd.DataFrame:

    if window is not None:
        if window <= 0:
            raise ValueError("Janela inválida.")

        matrix = matrix[-window:]

    n = len(matrix)

    if n == 0:
        raise ValueError("Matriz vazia.")

    p = EXPECTED_PROBABILITY

    absolute = matrix.sum(axis=0)
    relative = absolute / n

    expected = n * p
    variance = n * p * (1 - p)
    std = np.sqrt(variance)

    z_score = (absolute - expected) / std

    return pd.DataFrame({
        "dezena": np.arange(1, 26),
        "concursos": n,
        "frequencia_absoluta": absolute,
        "frequencia_relativa": relative,
        "frequencia_esperada": expected,
        "variancia_teorica": variance,
        "desvio_padrao_teorico": std,
        "desvio_absoluto": absolute - expected,
        "z_score": z_score,
    })


def calculate_all_frequencies(
    matrix: np.ndarray,
    windows: list[int],
) -> dict[str, pd.DataFrame]:

    results = {
        "historical": calculate_frequency(matrix)
    }

    for window in windows:
        if window <= len(matrix):
            results[f"last_{window}"] = (
                calculate_frequency(matrix, window)
            )

    return results


def build_frequency_summary(
    frequencies: dict[str, pd.DataFrame],
) -> pd.DataFrame:

    summary = pd.DataFrame({
        "dezena": np.arange(1, 26)
    })

    for name, df in frequencies.items():

        subset = df[[
            "dezena",
            "frequencia_absoluta",
            "frequencia_relativa",
            "z_score",
        ]].rename(columns={
            "frequencia_absoluta": f"count_{name}",
            "frequencia_relativa": f"freq_{name}",
            "z_score": f"z_{name}",
        })

        summary = summary.merge(
            subset,
            on="dezena",
        )

    return summary


def calculate_rolling_frequency(
    matrix: np.ndarray,
    window: int,
) -> pd.DataFrame:

    if window <= 0:
        raise ValueError("Janela inválida.")

    df = pd.DataFrame(
        matrix,
        columns=np.arange(1, 26),
    )

    return df.rolling(
        window=window,
        min_periods=window,
    ).mean()