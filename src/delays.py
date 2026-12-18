
import numpy as np
import pandas as pd


TOTAL_NUMBERS = 25
EXPECTED_PROBABILITY = 15 / 25


def build_delay_matrix(
    matrix: np.ndarray,
) -> np.ndarray:
    """
    Calcula o atraso de cada dezena após cada concurso.

    -1 representa atraso desconhecido, antes
    da primeira aparição observada.
    """

    if len(matrix) == 0:
        raise ValueError("Matriz vazia.")

    time = np.arange(len(matrix), dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(matrix == 1, time, -1), axis=0)
    return np.where(last < 0, -1, time - last)


def calculate_interarrival_times(
    matrix: np.ndarray,
) -> dict[int, np.ndarray]:
    """
    Intervalos completos entre aparições.
    """

    results = {}

    for i in range(matrix.shape[1]):

        appearances = np.flatnonzero(
            matrix[:, i] == 1
        )

        intervals = np.diff(
            appearances
        )

        results[i + 1] = intervals

    return results


def calculate_completed_delays(
    matrix: np.ndarray,
) -> dict[int, np.ndarray]:
    """
    Quantidade de ausências entre
    duas aparições consecutivas.
    """

    intervals = calculate_interarrival_times(
        matrix
    )

    return {
        number: values - 1
        for number, values in intervals.items()
    }


def calculate_current_delays(
    delay_matrix: np.ndarray,
) -> pd.DataFrame:

    return pd.DataFrame({
        "dezena": np.arange(
            1,
            delay_matrix.shape[1] + 1,
        ),
        "atraso_atual": delay_matrix[-1],
    })


def calculate_delay_statistics(
    matrix: np.ndarray,
    delay_matrix: np.ndarray,
) -> pd.DataFrame:

    completed = calculate_completed_delays(
        matrix
    )

    results = []

    for number, values in completed.items():

        i = number - 1

        frequency = matrix[:, i].mean()

        current_delay = int(
            delay_matrix[-1, i]
        )

        if len(values) == 0:
            continue

        mean_delay = values.mean()

        std_delay = values.std(ddof=0)

        theoretical_mean = (
            (1 - EXPECTED_PROBABILITY)
            / EXPECTED_PROBABILITY
        )

        individual_mean = (
            (1 - frequency) / frequency
        )

        observed_delays = delay_matrix[:, i]

        observed_delays = observed_delays[
            observed_delays >= 0
        ]

        results.append({
            "dezena": number,

            "aparicoes": int(
                matrix[:, i].sum()
            ),

            "frequencia_historica": frequency,

            "atraso_atual": current_delay,

            "intervalos_completos": len(values),

            "atraso_medio": mean_delay,

            "atraso_mediano": np.median(values),

            "atraso_maximo_completo": int(
                values.max()
            ),

            "atraso_maximo_observado": int(
                observed_delays.max()
            ),

            "atraso_variancia": values.var(),

            "atraso_desvio_padrao": std_delay,

            "intervalo_medio": (
                mean_delay + 1
            ),

            "percentil_90": np.percentile(
                values, 90
            ),

            "percentil_95": np.percentile(
                values, 95
            ),

            "percentil_99": np.percentile(
                values, 99
            ),

            "media_teorica_uniforme": (
                theoretical_mean
            ),

            "media_teorica_individual": (
                individual_mean
            ),

            "atraso_relativo": (
                current_delay / mean_delay
                if mean_delay > 0
                else np.nan
            ),

            "atraso_z_score": (
                (current_delay - mean_delay)
                / std_delay
                if std_delay > 0
                else np.nan
            ),
        })

    return pd.DataFrame(results)


def build_delay_distribution(
    matrix: np.ndarray,
) -> pd.DataFrame:
    """
    Distribuição empírica dos atrasos completos.
    """

    completed = calculate_completed_delays(
        matrix
    )

    results = []

    for number, values in completed.items():

        if len(values) == 0:
            continue

        frequency = matrix[:, number - 1].mean()

        counts = np.bincount(values)

        for k, count in enumerate(counts):

            results.append({
                "dezena": number,

                "atraso": k,

                "ocorrencias": int(count),

                "probabilidade_empirica": (
                    count / len(values)
                ),

                "probabilidade_uniforme": (
                    EXPECTED_PROBABILITY
                    * (1 - EXPECTED_PROBABILITY) ** k
                ),

                "probabilidade_individual": (
                    frequency
                    * (1 - frequency) ** k
                ),
            })

    return pd.DataFrame(results)
