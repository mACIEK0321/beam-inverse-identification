"""Team storage of trained models in the web application (D-029): configuration, restore and status."""
import os

import streamlit as st

from beam_project.training import shared_store

SECRET_KEYS = ("MODEL_STORE_REPO", "MODEL_STORE_TOKEN", "MODEL_STORE_BRANCH")


def load_secrets():
    """Expose Streamlit secrets (hosted app or local ``.streamlit/secrets.toml``) as environment variables."""
    try:
        for key in SECRET_KEYS:
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:  # no secrets file: local-only mode
        pass


@st.cache_resource(show_spinner="Pobieranie wspólnych modeli zespołu…")
def _restore_once():
    return shared_store.restore()


def setup():
    """Run on every script run; the download from the store happens once per server process."""
    load_secrets()
    if shared_store.is_configured():
        _restore_once()


def sidebar_status():
    with st.sidebar:
        if not shared_store.is_configured():
            st.caption(":material/cloud_off: Modele zapisują się tylko na tym serwerze (brak wspólnego magazynu).")
            return
        status = shared_store.STATUS
        repo = os.environ.get("MODEL_STORE_REPO", "")
        if status["error"]:
            st.warning(f"Wspólny magazyn modeli `{repo}` jest niedostępny: {status['error']}", icon=":material/cloud_off:")
        else:
            when = f" · synchronizacja {status['last_sync']}" if status["last_sync"] else ""
            st.caption(f":material/cloud_done: Modele zespołu zapisują się w `{repo}`{when}.")
        if st.button("Pobierz zmiany zespołu", icon=":material/sync:", key="shared_store_pull",
                     help="Pobiera modele wytrenowane lub zapisane przez innych od uruchomienia serwera."):
            with st.spinner("Pobieranie…"):
                count = shared_store.restore()
            if count is not None:  # None: the error is shown above after the rerun
                st.toast(f"Pobrano {count} plików." if count else "Brak nowych modeli w magazynie.")
            st.rerun()
