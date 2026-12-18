"""Consultas descritivas sobre o histórico oficial já validado."""
from numbers import Integral
import re

import numpy as np
import pandas as pd

from .combinations import common_count
from .delays import build_delay_matrix
from .distributions import BITS, K, N, hypergeom_law
from .statistics import calculate_frequency


def validate_numbers(values):
    numbers = tuple(values)
    if not numbers:
        raise ValueError("Selecione pelo menos uma dezena.")
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 1 <= i <= N for i in numbers):
        raise ValueError("Use apenas números inteiros de 01 a 25.")
    if len(set(numbers)) != len(numbers):
        raise ValueError("Remova as dezenas repetidas.")
    return tuple(sorted(map(int, numbers)))


def parse_sequence(text):
    text = text.strip()
    if not text:
        raise ValueError("Selecione pelo menos uma dezena.")
    if not re.fullmatch(r"[0-9]{1,2}(?:(?:\s*[,;-]\s*|\s+)[0-9]{1,2})*", text):
        raise ValueError("Separe as dezenas por espaços, vírgulas, ponto e vírgula ou hífens.")
    return validate_numbers(map(int, re.findall(r"[0-9]+", text)))


def recent(data, count):
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= len(data):
        raise ValueError(f"Escolha de 1 a {len(data)} concursos.")
    return data[-count:]


def frequencies(matrix, count):
    f = calculate_frequency(recent(matrix, count))
    # A janela limita a contagem. O atraso pode ter começado antes dela.
    delay = pd.Series(build_delay_matrix(matrix)[-1], dtype="Int64")
    delay = delay.mask(delay < 0)
    hits = f.frequencia_absoluta.astype(int)
    # Em quintos de concurso, empates de desvio são exatos.
    delta = 5 * hits - 3 * count
    return pd.DataFrame({
        "Dezena": f.dezena, "Aparições": hits, "Ausências": count - hits,
        "Frequência (%)": 100 * f.frequencia_relativa, "Esperado": f.frequencia_esperada,
        "Diferença": delta / 5, "Desvio absoluto": delta.abs() / 5,
        "Desvio (p.p.)": 20 * delta / count, "Atraso atual": delay,
        "Último concurso": len(matrix) - delay,
    })


ORDERS = {
    "Número da dezena": ("Dezena", True),
    "Maior frequência": ("Aparições", False),
    "Menor frequência": ("Aparições", True),
    "Maior atraso": ("Atraso atual", False),
    "Menor atraso": ("Atraso atual", True),
    "Maior desvio absoluto": ("Desvio absoluto", False),
}


def ordered(frame, order):
    column, ascending = ORDERS[order]
    return frame.sort_values(["Dezena"] if column == "Dezena" else [column, "Dezena"],
                             ascending=[True] if column == "Dezena" else [ascending, True])


def ranking(frame, n, least=False):
    if not isinstance(n, Integral) or isinstance(n, bool) or not 1 <= n <= N:
        raise ValueError("Escolha entre 1 e 25 dezenas.")
    top = ordered(frame, "Menor frequência" if least else "Maior frequência").head(n).copy()
    top.insert(0, "Posição", np.arange(1, len(top)+1))
    return top


def coincidences(masks, numbers):
    selected = np.array(validate_numbers(numbers))
    return common_count(masks, BITS[selected-1].sum(dtype=np.uint32)).astype(int)


def distribution(hits, m):
    law = hypergeom_law(m)
    counts = np.bincount(hits, minlength=K+1)[law.index]
    return pd.DataFrame({"Coincidências": law.index, "Concursos": counts,
                         "Esperado": law.values * len(hits), "Observado (%)": counts * 100 / len(hits),
                         "Teórico (%)": law.values * 100})


def formatted(numbers):
    return " ".join(f"{x:02d}" for x in numbers)


def comparisons(draws, matrix, selected, hits):
    values = np.asarray(selected)
    present = matrix[:, values-1].astype(bool)
    return pd.DataFrame({
        "Concurso": draws.concurso.to_numpy(), "Data": draws.data.dt.date.to_numpy(),
        "Sorteadas": [formatted(np.flatnonzero(row)+1) for row in matrix],
        "Coincidências": hits, "Coincidentes": [formatted(values[row]) for row in present],
        "Ausentes": [formatted(values[~row]) for row in present],
        "Coincidência (%)": 100 * hits / len(selected),
    })
