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
    cat [label="Amazon US catalog\\n(16,000 products)"]; logs [label="Search & click logs\\n(simulated)"]; }
  subgraph cluster_p { label="Processing & modeling"; color="#d0d7de"; fontname="Helvetica";
    clean [label="Catalog cleaning"]; sym [label="SymSpell dictionary"]; ft [label="FastText intent"];
    emb [label="Sentence-Transformers\\nembeddings"]; bm [label="BM25 keyword index\\n+ synonyms"];
    beh [label="Popularity signal"]; }
  subgraph cluster_s { label="Serving"; color="#d0d7de"; fontname="Helvetica";
    qd [label="Qdrant" fillcolor="#ddf4ff"]; api [label="FastAPI /search" fillcolor="#ddf4ff"]; }
  subgraph cluster_f { label="Frontend & monitoring"; color="#d0d7de"; fontname="Helvetica";
    ui [label="Streamlit app\\n(search + business dashboard)"]; prom [label="Prometheus"];
    graf [label="Grafana\\n(monitoring)"]; }
  ev [label="Offline evaluation\\n(oracle, click model, ROI)" fillcolor="#fff8c5"];
  cat -> clean -> emb -> qd; clean -> bm; logs -> sym; logs -> ft; clean -> beh; clean -> sym;
  qd -> api; bm -> api; sym -> api; ft -> api; beh -> api;
  api -> ui; api -> prom -> graf; logs -> ev [style=dashed]; ev -> ui [style=dashed label=" outputs/*.csv" fontsize=9];
}
""")

st.markdown("""
**Request path** (`app/search_engine.py`): normalize → SymSpell correction & word segmentation →
intent (FastText + rules; help questions → redirect) → brand / colour / gender / price filters →
hybrid retrieval (Qdrant dense + BM25 with synonyms) → relevance gate (meaning similarity ≥ 0.55, or most query
words matched and the main noun matches the product type) → relax filters or answer *out of catalog* →
rank `0.7·relevance + 0.15·in stock + 0.15·popularity`.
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
if output_exists("component_evaluation.csv"):
    st.caption("Each model checked on its own test data, and the business KPI it drives:")
    st.dataframe(load_csv("component_evaluation.csv"), hide_index=True, use_container_width=True)
if output_exists("intent_metrics.csv"):
    with st.expander("Intent classifier per class (FastText)"):
        st.dataframe(load_csv("intent_metrics.csv"), hide_index=True, use_container_width=True)
p95 = load_csv("eval_summary.csv").set_index("system").loc["New pipeline (full)", "P95_latency_ms"]
docker_note = ""
if output_exists("monitoring_snapshot.csv"):
    snap = load_csv("monitoring_snapshot.csv").set_index("measure")["value"]
    docker_note = (f" Replaying {snap['searches sent']:.0f} logged searches through the Docker stack "
                   f"(`evaluation/replay_traffic.py`): p95 {snap['pipeline latency p95 (ms)']:.1f} ms in the "
                   f"pipeline, {snap['client round trip p95 (ms)']:.1f} ms round trip.")
st.caption(f"Latency target: under 30 ms. Measured p95 on the test queries: {p95:.1f} ms in-process."
           + docker_note + " Live latency is in Grafana (`search_engine_latency_seconds`).")
