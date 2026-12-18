"""Interface LOCAL e CLOUD para o laboratório Lotofácil."""
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lotofacil-mpl"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import streamlit as st
import yaml

from src import ui, ui_home
from src.backtesting import ALGORITHM
from src.prediction_registry import Registry
from src.runtime import ROOT, cloud_mode, history_path, session_root
from src.strategies import Strategies

st.set_page_config(page_title="Lotofácil · Laboratório", page_icon="◉",
                   layout="wide", initial_sidebar_state="auto")
st.markdown("""<style>
.ticket{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:7px;max-width:min(340px,100%);margin:16px auto}
.cell{background:#eef4f2;color:#45625e;border:1px solid #d1e0db;border-radius:12px;
text-align:center;font-size:clamp(.9rem,3.4vw,1.1rem);font-weight:600;padding:10px 0;font-variant-numeric:tabular-nums}
.picked{background:#086d57;color:white;border-color:#086d57}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:1.65rem}
[data-testid="stDataFrame"]{max-width:100%;overflow-x:auto}
@media (max-width: 720px) {
  [data-testid="stMainBlockContainer"]{padding:3.8rem .75rem 2rem;max-width:100%}
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap;gap:.5rem}
  [data-testid="stColumn"],[data-testid="stVerticalBlock"]{min-width:0;flex:1 1 8rem}
  [data-testid="stTabs"]{max-width:100%;overflow-x:auto}
  [role="tablist"]{overflow-x:auto;gap:.75rem;flex-wrap:nowrap}
  [role="tab"],.stButton button,.stDownloadButton button,.stLinkButton a{min-height:44px}
  input,textarea,select{font-size:16px!important}
  .ticket{width:100%;max-width:100%;gap:4px}
  .cell{min-width:0;overflow-wrap:normal;padding:8px 0}
  [data-testid="stMetricValue"]{font-size:1.25rem}
  [data-testid="stMetricLabel"]{font-size:.8rem}
}
</style>""", unsafe_allow_html=True)
cloud = cloud_mode()
pages = {"Home": "render", "Dashboard": "dashboard", "Análises estatísticas": "analyses",
         "Gerador experimental": "generator", "Estratégias e pesos": "strategies",
         "Backtesting": "backtesting", "Otimização": "optimization",
         "Histórico experimental": "history", "Dados e configurações": "settings"}
st.sidebar.title("Lotofácil")
st.sidebar.caption("CLOUD · sessão temporária" if cloud else "LABORATÓRIO LOCAL")
page = st.sidebar.radio("Navegação", list(pages))
if cloud:
    st.sidebar.warning("Alterações desta sessão podem ser perdidas. Baixe o XLSX e os registros antes de sair.")
st.title(page)
config = yaml.safe_load((ROOT / "config.yaml").read_text())
local = ui.OUT / "ui_settings.json"
if not cloud and local.exists():
    custom = json.loads(local.read_text())
    if custom:
        config["scoring"]["batch_size"] = custom["batch_size"]
        config["scoring"]["normalization"]["method"] = custom["method"]
path = history_path(config)
try:
    df = ui.history_data(path, ui.stamp(path), ALGORITHM)
    st.sidebar.caption(f"Base até o concurso {len(df)} · {df.data.iloc[-1]:%d/%m/%Y}")
except Exception as exc:
    st.warning(f"Histórico indisponível. Use Dados e configurações. {exc}")
    df = None
if df is not None or page == "Dados e configurações":
    try:
        if page == "Home":
            ui_home.render(df)
        else:
            module = ui
            if not hasattr(ui, pages[page]):
                from src import ui_research
                module = ui_research
            registry = Registry(session_root() / "predictions.sqlite3") if cloud else Registry()
            getattr(module, pages[page])(config, df, Strategies(config, ui.OUT), registry)
    except Exception as exc:
        st.error(f"Não foi possível concluir a operação. {exc}")
st.sidebar.caption("Índices experimentais, sem vantagem preditiva demonstrada.")
