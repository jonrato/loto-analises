
import numpy as np

from src.randomness import (
    uniformity_test,
    binomial_tests,
    monte_carlo_uniformity,
    runs_test,
    persistence_analysis,
)


def generate_random_matrix(n=1000, seed=42):

    rng = np.random.default_rng(seed)

    values = rng.random((n, 25))

    selected = np.argpartition(
        values,
        kth=14,
        axis=1,
    )[:, :15]

    matrix = np.zeros(
        (n, 25),
        dtype=np.uint8,
    )

    matrix[np.arange(n)[:, None], selected] = 1

    return matrix


def test_uniformity_perfect():

    matrix = np.array([
        np.roll(
            [1] * 15 + [0] * 10,
            i,
        )
        for i in range(25)
    ])

    result = uniformity_test(matrix)

    assert np.isclose(result["statistic"], 0)
    assert np.isclose(result["p_value"], 1)


def test_uniformity_extreme_bias():

    matrix = np.zeros((1000, 25), dtype=np.uint8)
    matrix[:, :15] = 1

    result = uniformity_test(matrix)

    assert result["p_value"] < 0.001
    assert result["reject_h0"]


def test_binomial():

    matrix = generate_random_matrix()

    result = binomial_tests(matrix)

    assert len(result) == 25

    assert result["p_value"].between(0, 1).all()

    assert (
        result["p_adjusted"] >= result["p_value"]
    ).all()


def test_monte_carlo():

    matrix = generate_random_matrix(n=100)

    report, simulated = monte_carlo_uniformity(
        matrix,
        simulations=20,
    )

    assert len(simulated) == 20
    assert (simulated >= 0).all()
    assert 0 < report["p_value"] <= 1


def test_runs():

    matrix = generate_random_matrix()

    result = runs_test(matrix)

    assert len(result) == 25
    assert result["p_value"].between(0, 1).all()


def test_persistence():

    matrix = generate_random_matrix()

    result = persistence_analysis(
        matrix,
        [10, 30, 50],
    )

    assert len(result) == 3

    assert result["correlation"].between(
        -1, 1
    ).all()

from src.randomness import (
    permutation_persistence_test,
)


def test_permutation_persistence():

    matrix = generate_random_matrix(n=300)

    report, simulated = (
        permutation_persistence_test(
            matrix,
            windows=[10, 30, 50],
            simulations=100,
            seed=42,
        )
    )

    assert len(report) == 3
    assert simulated.shape == (100, 3)

    assert np.isfinite(simulated).all()

    assert report["p_value"].between(0, 1).all()

    assert (
        report["p_adjusted"] >= report["p_value"]
    ).all()