from pathlib import Path

import pandas as pd


BALL_COLUMNS = [f"bola_{i}" for i in range(1, 16)]


def load_draws(path: str | Path) -> pd.DataFrame:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    df = pd.read_excel(
        path,
        sheet_name="LOTOFÁCIL",
        engine="openpyxl",
    )

    df.columns = df.columns.str.strip()

    column_mapping = {
        "Concurso": "concurso",
        "Data Sorteio": "data",
        **{
            f"Bola{i}": f"bola_{i}"
            for i in range(1, 16)
        },
    }

    df = df.rename(columns=column_mapping)

    required = ["concurso", "data", *BALL_COLUMNS]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Colunas ausentes: {sorted(missing)}"
        )

    df["data"] = pd.to_datetime(
        df["data"],
        dayfirst=True,
        errors="raise",
    )

    for column in ["concurso", *BALL_COLUMNS]:
        values = pd.to_numeric(
            df[column],
            errors="raise",
        )

        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(
                f"Valores inválidos na coluna {column}"
            )

        df[column] = values.astype("int64")

    df = df.sort_values("concurso").reset_index(drop=True)

    return df