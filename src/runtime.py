"""Ambiente da interface. Na nuvem cada sessão recebe um diretório temporário."""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def configured_mode():
    mode = os.getenv("LOTOFACIL_MODE")
    if not mode:
        try:
            import streamlit as st
            mode = st.secrets.get("LOTOFACIL_MODE", "LOCAL")
        except Exception:
            mode = "LOCAL"
    mode = str(mode).strip().upper()
    if mode not in ("LOCAL", "CLOUD"):
        raise ValueError("LOTOFACIL_MODE deve ser LOCAL ou CLOUD.")
    return mode


def cloud_mode():
    return configured_mode() == "CLOUD"


def session_root():
    import streamlit as st
    if "_cloud_storage" not in st.session_state:
        st.session_state["_cloud_storage"] = tempfile.mkdtemp(prefix="lotofacil-")
    return Path(st.session_state["_cloud_storage"])


def history_path(config):
    original = project_path(config["data"]["path"])
    if cloud_mode():
        temporary = session_root() / "Lotofacil.xlsx"
        if temporary.exists():
            return temporary
    return original
