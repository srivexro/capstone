"""System view: architecture, live API status, component checks."""
import os

import requests
import streamlit as st

from common import API_URL, PUBLIC_API_URL, api_health, load_csv, output_exists

st.title("System")

st.subheader("Architecture", divider="gray")
st.graphviz_chart("""
digraph G {
  rankdir=LR; nodesep=0.25; ranksep=0.35;
  node [shape=box style="rounded,filled" fillcolor="#f6f8fa" color="#d0d7de" fontname="Helvetica" fontsize=11];
  edge [color="#8b949e"];
  subgraph cluster_i { label="Ingestion"; color="#d0d7de"; fontname="Helvetica";
    cat [label="Product catalog"]; logs [label="Search & click logs"]; }
  subgraph cluster_p { label="Processing & modeling"; color="#d0d7de"; fontname="Helvetica";
    clean [label="Catalog cleaning"]; sym [label="SymSpell dictionary"]; ft [label="FastText intent"];
    emb [label="Sentence-Transformers\\nembeddings"]; beh [label="Purchase-rate signal"]; }
  subgraph cluster_s { label="Serving"; color="#d0d7de"; fontname="Helvetica";
    qd [label="Qdrant" fillcolor="#ddf4ff"]; api [label="FastAPI /search" fillcolor="#ddf4ff"]; }
  subgraph cluster_f { label="Frontend & monitoring"; color="#d0d7de"; fontname="Helvetica";
    ui [label="Streamlit app"]; prom [label="Prometheus"]; graf [label="Grafana"]; bi [label="Power BI CSVs"]; }
  cat -> clean -> emb -> qd; logs -> sym; logs -> ft; logs -> beh; clean -> sym;
  qd -> api; sym -> api; ft -> api; beh -> api;
  api -> ui; api -> prom -> graf; api -> bi [style=dashed label=" evaluation" fontsize=9];
}
""")

st.markdown("""
**Request path** (`app/search_engine.py`): normalize → SymSpell correction & word segmentation →
intent (FastText + rules; help questions → redirect) → brand / colour / gender / price filters →
hybrid retrieval (Qdrant dense + BM25 with synonyms) → relevance gate → relax filters or answer
*out of catalog* → rank `0.7·relevance + 0.15·in stock + 0.15·purchase rate`.
""")

st.subheader("Live status", divider="gray")
h = api_health()
c = st.columns(4)
if h:
    c[0].metric("Search API", "online")
    c[1].metric("Products indexed", f"{h['products_indexed']:,}")
    c[2].metric("Embedding model", h["embedding_model"].split("/")[-1].replace("multi-qa-", "").replace("-cos-v1", ""),
                help=h["embedding_model"])
    c[3].metric("Intent model", h["intent_model"])
    try:
        lines = requests.get(f"{API_URL}/metrics", timeout=2).text.splitlines()
        req = sum(float(l.split()[-1]) for l in lines if l.startswith("search_requests_total"))
        zero = {l.split('reason="')[1].split('"')[0]: float(l.split()[-1])
                for l in lines if l.startswith("search_zero_result_total{")}
        m = st.columns(3)
        m[0].metric("Requests since start", f"{req:,.0f}")
        m[1].metric("Out-of-catalog answers", f"{zero.get('out_of_catalog', 0):,.0f}")
        m[2].metric("Help redirects", f"{zero.get('service_query', 0):,.0f}")
    except (requests.RequestException, IndexError, ValueError):
        pass
    links = [f"[API docs]({PUBLIC_API_URL}/docs)"]
    grafana = os.getenv("GRAFANA_URL", "http://localhost:3000")
    links.append(f"[Grafana dashboard]({grafana}/d/ecom-search)")
    st.markdown(" · ".join(links))
else:
    c[0].metric("Search API", "offline")
    st.info(f"No API at {API_URL}. The search page falls back to an in-process engine when run locally. "
            "Start the full stack with `docker compose -f docker/docker-compose.yml --profile monitoring up`.")

st.subheader("Component checks (offline)", divider="gray")
if output_exists("powerbi_component_evaluation.csv"):
    st.dataframe(load_csv("powerbi_component_evaluation.csv"), hide_index=True, use_container_width=True)
if output_exists("monitoring_snapshot.csv"):
    st.caption("Replay of 300 logged searches through the API (notebook Phase 14):")
    st.dataframe(load_csv("monitoring_snapshot.csv"), hide_index=True, use_container_width=True)
st.caption("Latency target: under 30 ms. Measured p95: 17.8 ms in-process, 29.4 ms on the Docker stack.")
