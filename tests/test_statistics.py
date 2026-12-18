import numpy as np
import pandas as pd

from src.loader import BALL_COLUMNS

from src.statistics import (
    build_binary_matrix,
    calculate_frequency,
    calculate_all_frequencies,
    calculate_rolling_frequency,
)


def test_binary_matrix():
    df = pd.DataFrame(
        [
            list(range(1, 16)),
            list(range(11, 26)),
        ],
        columns=BALL_COLUMNS,
    )

    matrix = build_binary_matrix(df)

    assert matrix.shape == (2, 25)
    assert (matrix.sum(axis=1) == 15).all()
    assert matrix.sum() == 30


def test_frequency():
    matrix = np.zeros((10, 25), dtype=np.uint8)
    matrix[:, :15] = 1

    result = calculate_frequency(matrix)

    assert result["frequencia_absoluta"].sum() == 150

    assert np.isclose(
        result["frequencia_relativa"].mean(),
        0.6,
    )

    assert result.iloc[0]["frequencia_absoluta"] == 10
    assert result.iloc[24]["frequencia_absoluta"] == 0

    assert np.isclose(
        result.iloc[0]["frequencia_esperada"],
        6,
    )


def test_frequency_window():
    matrix = np.zeros((100, 25), dtype=np.uint8)
    matrix[:, :15] = 1

    result = calculate_frequency(
        matrix,
        window=10,
    )

    assert result["concursos"].iloc[0] == 10
    assert result["frequencia_absoluta"].sum() == 150


def test_all_frequencies():
    matrix = np.zeros((100, 25), dtype=np.uint8)
    matrix[:, :15] = 1

    result = calculate_all_frequencies(
        matrix,
        [10, 30, 50],
    )

    assert len(result) == 4
    assert "historical" in result
    assert "last_50" in result


def test_rolling_frequency():
    matrix = np.zeros((20, 25), dtype=np.uint8)
    matrix[:, :15] = 1

    result = calculate_rolling_frequency(
        matrix,
        window=10,
    )

    assert result.iloc[:9].isna().all().all()
    assert result.iloc[9, 0] == 1
    assert result.iloc[9, 24] == 0