import numpy as np
import pandas as pd

from src.loader import BALL_COLUMNS


def validate_draws(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("Histórico vazio.")

    balls = df[BALL_COLUMNS].to_numpy()

    sorted_balls = np.sort(balls, axis=1)

    invalid_range = np.any(
        (balls < 1) | (balls > 25),
        axis=1,
    )

    repeated_balls = np.any(
        np.diff(sorted_balls, axis=1) == 0,
        axis=1,
    )

    combinations = pd.DataFrame(sorted_balls)

    duplicate_combinations = combinations.duplicated()

    contest_ids = df["concurso"].to_numpy()

    # Limita a alocação mesmo se uma planilha contiver um ID enorme.
    expected_ids = set(range(1,min(len(df)+1,int(contest_ids.max()))+1))

    missing_contests = sorted(
        expected_ids - set(contest_ids)
    )

    report = {
        "total_draws": len(df),
        "total_numbers": balls.size,

        "first_draw": int(contest_ids.min()),
        "last_draw": int(contest_ids.max()),

        "first_date": df["data"].min(),
        "last_date": df["data"].max(),

        "invalid_range": int(invalid_range.sum()),
        "repeated_balls": int(repeated_balls.sum()),

        "duplicate_contests": int(
            df["concurso"].duplicated().sum()
        ),

        "duplicate_combinations": int(
            duplicate_combinations.sum()
        ),

        "missing_contests": missing_contests,

        "chronological_order": bool(
            df["data"].notna().all()
            and df["data"].is_monotonic_increasing
        ),
    }

    report["valid"] = (
        report["invalid_range"] == 0
        and report["repeated_balls"] == 0
        and report["duplicate_contests"] == 0
        and np.array_equal(contest_ids, np.arange(1,len(df)+1))
        and not report["missing_contests"]
        and report["chronological_order"]
    )

    report["valid"] = bool(report["valid"])
    return report