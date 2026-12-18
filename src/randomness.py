
import numpy as np
import pandas as pd

from scipy.stats import binomtest, chi2, norm


P = 0.6
TOTAL_NUMBERS = 25
DRAW_SIZE = 15


# ==========================================
# 1. TESTE BINOMIAL INDIVIDUAL
# ==========================================

def binomial_tests(matrix: np.ndarray) -> pd.DataFrame:

    n = len(matrix)
    counts = matrix.sum(axis=0)

    results = []

    for i, count in enumerate(counts):

        test = binomtest(
            k=int(count),
            n=n,
            p=P,
            alternative="two-sided",
        )

        ci = test.proportion_ci(
            confidence_level=0.95,
            method="exact",
        )

        results.append({
            "dezena": i + 1,
            "aparicoes": int(count),
            "frequencia": count / n,
            "esperado": n * P,
            "p_value": test.pvalue,
            "ic_inferior": ci.low,
            "ic_superior": ci.high,
        })

    df = pd.DataFrame(results)

    df["p_adjusted"] = np.minimum(
        df["p_value"] * TOTAL_NUMBERS,
        1.0,
    )

    df["significant"] = df["p_adjusted"] < 0.05

    return df.sort_values("p_value")


# ==========================================
# 2. TESTE GLOBAL DE UNIFORMIDADE
# ==========================================

def uniformity_statistic(counts, n):

    expected = n * P

    return np.sum(
        (counts - expected) ** 2,
        axis=-1,
    ) / (0.25 * n)


def uniformity_test(matrix: np.ndarray) -> dict:

    n = len(matrix)
    counts = matrix.sum(axis=0)

    statistic = uniformity_statistic(counts, n)

    p_value = chi2.sf(
        statistic,
        df=TOTAL_NUMBERS - 1,
    )

    return {
        "concursos": n,
        "statistic": float(statistic),
        "degrees_of_freedom": 24,
        "p_value": float(p_value),
        "reject_h0": bool(p_value < 0.05),
    }


# ==========================================
# 3. SIMULAÇÃO DE MONTE CARLO
# ==========================================

def monte_carlo_uniformity(
    matrix: np.ndarray,
    simulations: int = 1000,
    seed: int = 42,
):

    if simulations <= 0:
        raise ValueError("Simulações devem ser positivas.")

    n = len(matrix)

    rng = np.random.default_rng(seed)

    observed = uniformity_statistic(
        matrix.sum(axis=0),
        n,
    )

    simulated = np.empty(
        simulations,
        dtype=np.float64,
    )

    from tqdm import tqdm

    for i in tqdm(
        range(simulations),
        desc="Monte Carlo",
    ):

        # Cada linha representa um concurso.
        random_values = rng.random(
            (n, TOTAL_NUMBERS)
        )

        # Seleciona 15 índices distintos por linha.
        selected = np.argpartition(
            random_values,
            kth=DRAW_SIZE - 1,
            axis=1,
        )[:, :DRAW_SIZE]

        counts = np.bincount(
            selected.ravel(),
            minlength=TOTAL_NUMBERS,
        )

        simulated[i] = uniformity_statistic(
            counts,
            n,
        )

    exceedances = np.sum(
        simulated >= observed
    )

    p_value = (
        exceedances + 1
    ) / (simulations + 1)

    report = {
        "simulations": simulations,
        "observed_statistic": float(observed),
        "simulated_mean": float(simulated.mean()),
        "simulated_std": float(simulated.std()),
        "simulated_max": float(simulated.max()),
        "percentile_95": float(
            np.percentile(simulated, 95)
        ),
        "percentile_99": float(
            np.percentile(simulated, 99)
        ),
        "exceedances": int(exceedances),
        "p_value": float(p_value),
    }

    return report, simulated


# ==========================================
# 4. FREQUÊNCIA ANUAL
# ==========================================

def annual_frequency(
    matrix: np.ndarray,
    dates: pd.Series,
) -> pd.DataFrame:

    years = pd.to_datetime(dates).dt.year.to_numpy()

    results = []

    for year in np.unique(years):

        subset = matrix[years == year]

        n = len(subset)
        counts = subset.sum(axis=0)

        z_scores = (
            counts - n * P
        ) / np.sqrt(n * P * (1 - P))

        for i in range(TOTAL_NUMBERS):

            results.append({
                "ano": int(year),
                "dezena": i + 1,
                "concursos": n,
                "aparicoes": int(counts[i]),
                "frequencia": counts[i] / n,
                "z_score": z_scores[i],
            })

    return pd.DataFrame(results)


# ==========================================
# 5. AUTOCORRELAÇÃO TEMPORAL
# ==========================================

def autocorrelation_analysis(
    matrix: np.ndarray,
    max_lag: int = 20,
) -> pd.DataFrame:

    results = []

    for i in range(TOTAL_NUMBERS):

        series = matrix[:, i].astype(float)

        for lag in range(1, max_lag + 1):

            if lag >= len(series) - 1:
                break

            x = series[:-lag]
            y = series[lag:]

            if x.std() == 0 or y.std() == 0:
                correlation = np.nan
            else:
                correlation = np.corrcoef(x, y)[0, 1]

            results.append({
                "dezena": i + 1,
                "lag": lag,
                "autocorrelation": correlation,
            })

    return pd.DataFrame(results)


# ==========================================
# 6. RUNS TEST
# ==========================================

def runs_test(matrix: np.ndarray) -> pd.DataFrame:

    results = []

    for i in range(TOTAL_NUMBERS):

        series = matrix[:, i].astype(int)

        n1 = int(series.sum())
        n0 = len(series) - n1
        n = n1 + n0

        if n1 == 0 or n0 == 0 or n < 3:
            continue

        runs = 1 + np.count_nonzero(
            series[1:] != series[:-1]
        )

        expected = 1 + (2 * n1 * n0) / n

        variance = (
            2 * n1 * n0 *
            (2 * n1 * n0 - n)
        ) / (
            n ** 2 * (n - 1)
        )

        if variance <= 0:
            continue

        z = (
            runs - expected
        ) / np.sqrt(variance)

        p_value = 2 * norm.sf(abs(z))

        results.append({
            "dezena": i + 1,
            "runs": runs,
            "expected_runs": expected,
            "z_score": z,
            "p_value": p_value,
        })

    df = pd.DataFrame(results)

    df["p_adjusted"] = np.minimum(
        df["p_value"] * TOTAL_NUMBERS,
        1.0,
    )

    df["significant"] = df["p_adjusted"] < 0.05

    return df.sort_values("p_value")


# ==========================================
# 7. PERSISTÊNCIA TEMPORAL
# ==========================================

def persistence_analysis(
    matrix: np.ndarray,
    windows: list[int],
) -> pd.DataFrame:

    results = []

    for window in windows:

        n_blocks = len(matrix) // window

        if n_blocks < 3:
            continue

        # Descarta o bloco incompleto mais antigo.
        subset = matrix[-n_blocks * window:]

        blocks = subset.reshape(
            n_blocks,
            window,
            TOTAL_NUMBERS,
        )

        frequencies = blocks.mean(axis=1)

        previous = frequencies[:-1]
        following = frequencies[1:]

        x = previous.ravel()
        y = following.ravel()

        correlation = np.corrcoef(x, y)[0, 1]

        results.append({
            "window": window,
            "blocks": n_blocks,
            "transitions": n_blocks - 1,
            "correlation": correlation,
        })

    return pd.DataFrame(results)


def permutation_persistence_test(
    matrix: np.ndarray,
    windows: list[int],
    simulations: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
):

    from tqdm import tqdm

    if simulations <= 0:
        raise ValueError("Simulações inválidas.")

    rng = np.random.default_rng(seed)

    windows = sorted({
        w for w in windows
        if w > 0 and len(matrix) // w >= 3
    })

    if not windows:
        raise ValueError("Nenhuma janela válida.")

    def calculate_correlation(data, window):

        n_blocks = len(data) // window

        subset = data[-n_blocks * window:]

        blocks = subset.reshape(
            n_blocks,
            window,
            data.shape[1],
        )

        frequencies = blocks.mean(axis=1)

        x = frequencies[:-1].ravel()
        y = frequencies[1:].ravel()

        return np.corrcoef(x, y)[0, 1]

    observed = np.array([
        calculate_correlation(matrix, window)
        for window in windows
    ])

    simulated = np.empty(
        (simulations, len(windows)),
        dtype=np.float64,
    )

    for i in tqdm(
        range(simulations),
        desc="Permutação temporal",
    ):

        indices = rng.permutation(len(matrix))

        shuffled = matrix[indices]

        for j, window in enumerate(windows):

            simulated[i, j] = (
                calculate_correlation(
                    shuffled,
                    window,
                )
            )

    results = []

    for j, window in enumerate(windows):

        distribution = simulated[:, j]
        real = observed[j]

        upper = (
            1 + np.sum(distribution >= real)
        ) / (simulations + 1)

        lower = (
            1 + np.sum(distribution <= real)
        ) / (simulations + 1)

        p_value = min(
            1.0,
            2 * min(upper, lower),
        )

        results.append({
            "window": window,
            "observed_correlation": real,
            "simulated_mean": distribution.mean(),
            "simulated_std": distribution.std(),
            "excess_correlation": (
                real - distribution.mean()
            ),
            "percentile_2_5": np.percentile(
                distribution, 2.5
            ),
            "percentile_97_5": np.percentile(
                distribution, 97.5
            ),
            "p_upper": upper,
            "p_lower": lower,
            "p_value": p_value,
        })

    report = pd.DataFrame(results)

    report["p_adjusted"] = np.minimum(
        report["p_value"] * len(windows),
        1.0,
    )

    report["significant"] = (
        report["p_adjusted"] < alpha
    )

    return report, simulated
