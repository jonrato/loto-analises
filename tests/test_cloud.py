"""Modo CLOUD: consultas leves, sem universo completo e sem tarefas pesadas."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.runtime import ROOT, cloud_mode, configured_mode, history_path


def test_mode_from_environment(monkeypatch):
    monkeypatch.setenv("LOTOFACIL_MODE", "CLOUD")
    assert configured_mode() == "CLOUD" and cloud_mode()
    monkeypatch.setenv("LOTOFACIL_MODE", "local")
    assert configured_mode() == "LOCAL" and not cloud_mode()
    monkeypatch.setenv("LOTOFACIL_MODE", "PROD")
    with pytest.raises(ValueError, match="LOTOFACIL_MODE"):
        configured_mode()


def test_history_path_local(monkeypatch):
    monkeypatch.setenv("LOTOFACIL_MODE", "LOCAL")
    path = history_path({"data": {"path": "data/raw/Lotofacil.xlsx"}})
    assert path == ROOT / "data" / "raw" / "Lotofacil.xlsx"
    assert path.is_file()


def test_cloud_pages_without_universe(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CLOUD não deve gerar o universo completo")

    monkeypatch.setenv("LOTOFACIL_MODE", "CLOUD")
    monkeypatch.setattr("src.combinations.load_universe", forbidden)
    monkeypatch.setattr("src.ui.universe", forbidden)
    monkeypatch.setattr("src.tasks.launch", forbidden)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert "CLOUD" in app.sidebar.caption[0].value
    assert app.sidebar.radio[0].value == "Home"
    assert not app.error and not app.exception
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.error and not app.exception, page
        labels = " ".join(item.value for item in (*app.info, *app.warning))
        if page == "Gerador experimental":
            assert "10 mil" in labels
        if page in ("Backtesting", "Otimização"):
            assert "FULL" in labels
        if page == "Dados e configurações":
            assert "temporários" in labels.lower() or "perdidas" in labels.lower() or "GitHub" in labels


def test_startup_without_combination_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("LOTOFACIL_MODE", "CLOUD")
    monkeypatch.setattr("src.combinations.DEFAULT_CACHE", tmp_path / "missing")
    monkeypatch.setattr("src.combinations.load_universe", lambda *a, **k: pytest.fail("universo"))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert app.sidebar.radio[0].value == "Home"
    assert not app.error and not app.exception


def test_cloud_home_query(monkeypatch):
    monkeypatch.setenv("LOTOFACIL_MODE", "CLOUD")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert len(app.dataframe[0].value) == 5
    assert app.dataframe[1].value.Aparições.sum() == 450
    app.text_input[0].set_value("01 02").run()
    assert app.button(key="home_ball_1").type == "button"
    assert not app.error and not app.exception
