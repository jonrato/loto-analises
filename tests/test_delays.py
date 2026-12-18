
import numpy as np

from src.delays import (
    build_delay_matrix,
    calculate_interarrival_times,
    calculate_completed_delays,
    calculate_current_delays,
    calculate_delay_statistics,
    build_delay_distribution,
)


def sample_matrix():

    return np.array([
        [1, 0],
        [0, 1],
        [0, 0],
        [1, 1],
        [0, 1],
        [1, 0],
        [0, 0],
    ], dtype=np.uint8)


def test_delay_matrix():

    matrix = sample_matrix()

    delays = build_delay_matrix(matrix)

    expected = np.array([
        [0, -1],
        [1, 0],
        [2, 1],
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 2],
    ])

    np.testing.assert_array_equal(
        delays,
        expected,
    )


def test_interarrival_times():

    result = calculate_interarrival_times(
        sample_matrix()
    )

    np.testing.assert_array_equal(
        result[1],
        [3, 2],
    )

    np.testing.assert_array_equal(
        result[2],
        [2, 1],
    )


def test_completed_delays():

    result = calculate_completed_delays(
        sample_matrix()
    )

    np.testing.assert_array_equal(
        result[1],
        [2, 1],
    )

    np.testing.assert_array_equal(
        result[2],
        [1, 0],
    )


def test_current_delays():

    delays = build_delay_matrix(
        sample_matrix()
    )

    result = calculate_current_delays(
        delays
    )

    assert result.iloc[0]["atraso_atual"] == 1

    assert result.iloc[1]["atraso_atual"] == 2


def test_delay_statistics():

    matrix = sample_matrix()

    delays = build_delay_matrix(matrix)

    result = calculate_delay_statistics(
        matrix,
        delays,
    )

    first = result.iloc[0]

    assert first["atraso_medio"] == 1.5

    assert first["intervalo_medio"] == 2.5

    assert first["atraso_maximo_completo"] == 2

    assert first["atraso_atual"] == 1

    assert np.isclose(
        first["atraso_relativo"],
        1 / 1.5,
    )


def test_delay_distribution():

    result = build_delay_distribution(
        sample_matrix()
    )

    totals = result.groupby(
        "dezena"
    )["probabilidade_empirica"].sum()

    np.testing.assert_allclose(
        totals.to_numpy(),
        1.0,
    )


def test_consecutive_appearances():

    matrix = np.ones(
        (10, 2),
        dtype=np.uint8,
    )

    delays = build_delay_matrix(matrix)

    assert (delays == 0).all()

    completed = calculate_completed_delays(
        matrix
    )

    assert (completed[1] == 0).all()


def test_unknown_initial_delay():

    matrix = np.array([
        [0],
        [0],
        [1],
        [0],
    ])

    result = build_delay_matrix(matrix)

    np.testing.assert_array_equal(
        result[:, 0],
        [-1, -1, 0, 1],
    )
