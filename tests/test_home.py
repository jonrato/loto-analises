"""Consultas com referências independentes e integração da Home."""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import home, ui_home
from src.combinations import binary_to_masks
from src.loader import BALL_COLUMNS
from src.statistics import build_binary_matrix

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def draws():
    data = pd.DataFrame([range(1, 16), range(2, 17), range(11, 26)], columns=BALL_COLUMNS)
    return data.assign(concurso=[1, 2, 3], data=pd.date_range("2020-01-01", periods=3))


def test_window_and_frequencies(draws):
    assert home.recent(draws, 2).concurso.tolist() == [2, 3]
    matrix = build_binary_matrix(draws)
    freq = home.frequencies(matrix, 2).set_index("Dezena")
    assert len(freq) == 25 and freq.Aparições.sum() == 30
    assert (freq.Aparições + freq.Ausências == 2).all()
    assert freq.loc[1, "Atraso atual"] == 2
    assert freq.loc[1, "Último concurso"] == 1
    assert freq.loc[1, "Diferença"] == -1.2
    assert freq.loc[1, "Desvio absoluto"] == 1.2
    assert freq.loc[2, "Desvio (p.p.)"] == -10
    assert freq.loc[2, "Frequência (%)"] == 50
    assert freq.loc[16, "Esperado"] == 1.2
    assert pd.isna(home.frequencies(matrix[:1], 1).iloc[-1]["Atraso atual"])


@pytest.mark.parametrize("size", [0, -1, 4, True, 1.2])
def test_bad_window(draws, size):
    with pytest.raises(ValueError):
        home.recent(draws, size)


def test_ranking_ties_and_order(draws):
    f = home.frequencies(build_binary_matrix(draws), 2).sample(frac=1, random_state=4)
    assert home.ranking(f, 3).Dezena.tolist() == [11, 12, 13]
    assert home.ranking(f, 3, least=True).Dezena.tolist() == [1, 2, 3]
    assert home.ranking(f, 25).Posição.tolist() == list(range(1, 26))
    assert home.ordered(f, "Maior atraso").Dezena.iloc[0] == 1
    assert home.ordered(f, "Menor atraso").Dezena.iloc[0] == 11
    assert home.ordered(f, "Maior desvio absoluto").Dezena.iloc[0] == 1
    for invalid in (0, 26):
        with pytest.raises(ValueError):
            home.ranking(f, invalid)


def test_parser():
    assert home.parse_sequence(" 25-01, 3; 04  5 ") == (1, 3, 4, 5, 25)
    assert home.parse_sequence("7") == (7,)


@pytest.mark.parametrize("text", ["", "  ", "01 1", "0", "26", "-3", "2,5,", "1,,2", "1.5", "abc"])
def test_invalid_sequence(text):
    with pytest.raises(ValueError):
        home.parse_sequence(text)


def test_intersections_and_occurrences(draws):
    matrix = build_binary_matrix(draws)
    masks = binary_to_masks(matrix)
    selected = (1, 2, 11)
    hits = home.coincidences(masks, selected)
    assert hits.tolist() == [3, 2, 1]
    assert (hits == len(selected)).sum() == 1
    assert not (home.recent(hits, 2) == len(selected)).any()
    frame = home.comparisons(draws, matrix, selected, hits)
    assert frame.Coincidentes.tolist() == ["01 02 11", "02 11", "11"]
    assert frame.Ausentes.tolist() == ["", "01", "01 02"]
    assert frame["Coincidência (%)"].iloc[-1] == pytest.approx(100/3)
    assert home.coincidences(masks, range(1, 16)).tolist() == [15, 14, 5]
    assert home.coincidences(masks, range(1, 26)).tolist() == [15]*3
    assert max(home.coincidences(masks, range(1, 17))) < 16


@pytest.mark.parametrize("m", [1, 5, 10, 14, 15, 16, 24, 25])
def test_distribution(draws, m):
    hits = home.coincidences(binary_to_masks(build_binary_matrix(draws)), range(1, m+1))
    dist = home.distribution(hits, m)
    support = list(range(max(0, m-10), min(m, 15)+1))
    expected = [comb(m, k)*comb(25-m, 15-k)/comb(25, 15) for k in support]
    assert dist.Coincidências.tolist() == support
    assert dist.Concursos.sum() == len(draws)
    np.testing.assert_allclose(dist["Teórico (%)"]/100, expected)
    assert dist.Esperado.sum() == pytest.approx(len(draws))
    assert dist.Esperado.dot(dist.Coincidências)/len(draws) == pytest.approx(15*m/25)


def test_cache_changed_draws(draws):
    old, masks = ui_home.history_arrays(draws.iloc[:2])
    new, updated = ui_home.history_arrays(draws)
    assert len(old) == 2 and len(new) == 3
    np.testing.assert_array_equal(updated[:2], masks)
    changed = draws.copy()
    changed.loc[2, BALL_COLUMNS] = list(range(1, 16))
    other, other_masks = ui_home.history_arrays(changed)
    assert other_masks[-1] != updated[-1]
    assert other[-1, 0] == 1 and new[-1, 0] == 0


def test_home_streamlit(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Consulta da Home chamou um motor externo")
    for name in ("src.ui.universe", "src.predictor.Predictor.generate", "src.tasks.launch",
                 "src.prediction_registry.Registry", "src.scoring.ScoringEngine.fit"):
        monkeypatch.setattr(name, forbidden)
    app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=40).run()
    assert app.sidebar.radio[0].value == "Home"
    assert app.selectbox[0].value == "Últimos 30 concursos"
    assert len(app.dataframe[0].value) == 5
    assert app.dataframe[1].value.Aparições.sum() == 450
    app.selectbox[0].set_value("Quantidade personalizada").run()
    app.number_input[0].set_value(1).run()
    assert app.dataframe[1].value.Aparições.sum() == 15
    app.text_input[0].set_value("01,02").run()
    assert app.button(key="home_ball_1").type == "button"
    app.button(key="home_ball_1").click().run()
    assert app.text_input[0].value == "02"
    assert app.metric[0].value == "1"
    next(b for b in app.button if b.label == "Carregar último concurso").click().run()
    assert app.metric[-1].label == "Combinação exata"
    assert int(app.metric[-1].value) >= 1
    assert app.metric[-2].value == "9.00"
    assert app.dataframe[4].value.Coincidências.tolist() == [15]
    app.slider[0].set_range(5, 10).run()
    assert any("Nenhum concurso na faixa" in e.value for e in app.info)
    next(b for b in app.button if b.label == "Limpar seleção").click().run()
    assert not app.text_input[0].value and not app.metric
    assert not app.error and not app.exception
