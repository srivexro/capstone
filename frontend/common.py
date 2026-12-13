"""Shared helpers for the Streamlit frontend: paths, data loading, API client, chart styling."""
from __future__ import annotations

import os
import sys
import time

import pandas as pd
import requests
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", os.path.join(ROOT, "outputs"))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(ROOT, "data"))
API_URL = os.getenv("SEARCH_API_URL", "http://localhost:8000").rstrip("/")
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", API_URL).rstrip("/")   # for links opened in the browser
# "auto": use the API, fall back to an in-process engine if it is unreachable (local demo)
# "api":  API only (Docker; the frontend image has no ML dependencies)
SEARCH_MODE = os.getenv("SEARCH_MODE", "auto")

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# System names exactly as evaluation/run_evaluation.py writes them
LEGACY = "Old keyword search (every word must match)"
FULL = "New pipeline (full)"
TFIDF = "New pipeline with TF-IDF instead of Sentence-Transformers"

# One muted grey for the legacy system, one accent for the new pipeline, one secondary for variants.
C_LEGACY = "#9aa0a6"
C_NEW = "#1f6feb"
C_ALT = "#f0883e"
C_GOOD = "#2da44e"
C_BAD = "#cf222e"


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(OUTPUTS_DIR, name))


def output_exists(name: str) -> bool:
    return os.path.exists(os.path.join(OUTPUTS_DIR, name))


def style_fig(fig, height=360):
    has_title = bool(fig.layout.title.text)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=85 if has_title else 40, b=10),
                      template="plotly_white", font=dict(size=13),
                      title=dict(y=0.98, yanchor="top", x=0, xanchor="left"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
                      uniformtext=dict(minsize=10, mode="hide"))
    fig.update_traces(textangle=0, selector=dict(type="bar"))
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    return fig


def usd(x: float) -> str:
    """US dollars, short form: $950, $26.6k, $3.48M."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.2f}M"
    if abs(x) >= 1e4:
        return f"${x / 1e3:,.1f}k"
    return f"${x:,.0f}"


# ----------------------------------------------------------------------------- search client
@st.cache_resource(show_spinner="Building the search index in-process (first run takes ~1-2 minutes)...")
def _local_engine():
    import logging
    logging.disable(logging.WARNING)
    from app.search_engine import SearchEngine
    eng = SearchEngine(pd.read_csv(os.path.join(DATA_DIR, "products.csv"), keep_default_na=False),
                       data_dir=DATA_DIR)
    eng.build_index()
    return eng


def api_health() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def search(query: str, top_k: int) -> tuple[dict, str]:
    """Returns (response, backend) where backend is 'api' or 'in-process'."""
    try:
        r = requests.get(f"{API_URL}/search", params={"query": query, "top_k": top_k}, timeout=10)
        r.raise_for_status()
        return r.json(), "api"
    except requests.RequestException:
        if SEARCH_MODE == "api":
            raise
    t0 = time.perf_counter()
    res = _local_engine().search(query, top_k=top_k)
    res.setdefault("latency_ms", round(1000 * (time.perf_counter() - t0), 2))
    return res, "in-process"
