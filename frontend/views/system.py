"""System: live API status, speed, how a search is answered, architecture, and each model's own test results."""
import html
import os

import requests
import streamlit as st

from common import (API_URL, PUBLIC_API_URL, api_health, detailed, load_csv, note, output_exists, page_header,
                    section)

page_header("Under the hood",
            "Is the search service running, is it fast enough, and how is it built? Live status comes from the "
            "running service; the model checks come from the offline tests.",
            badge="Live API + offline checks", badge_color="green", badge_icon=":material/monitor_heart:",
            detail_adds="links to the API docs and Grafana, the models in use, speed in detail, the tool behind "
                        "each step, how the parts fit together, and each model's own test results")

# ----------------------------------------------------------------------------- live status
section("Live status")
h = api_health()
snap = load_csv("monitoring_snapshot.csv").set_index("measure")["value"] if output_exists("monitoring_snapshot.csv") \
    else None
p95 = load_csv("eval_summary.csv").set_index("system").loc["New pipeline (full)", "P95_latency_ms"]
p95_docker = float(snap["pipeline latency p95 (ms)"]) if snap is not None else None


def light(ok: bool, yes: str, no: str) -> str:
    return f'<span class="light {"ok" if ok else "bad"}">{yes if ok else no}</span>'


fast = p95_docker is not None and p95_docker < 30
svc_text = (f"{h['products_indexed']:,} products ready to search" if h
            else "Not reachable at " + html.escape(API_URL))
speed_text = (f"95 of every 100 searches answered within {p95_docker:.1f} ms (the target is 30 ms, or 0.03 seconds)"
              if p95_docker else "No measurement from the Docker stack yet")
st.markdown(
    '<div class="hero">'
    f'<div><div class="l">Search service</div><div style="font-size:1.4rem;margin-top:6px">'
    f'{light(bool(h), "Online", "Offline")}</div>'
    f'<div class="l">{svc_text}</div></div>'
    f'<div><div class="l">Speed</div><div style="font-size:1.4rem;margin-top:6px">'
    f'{light(fast, "Met", "Missed")}</div>'
    f'<div class="l">{speed_text}</div></div>'
    f'<div><div class="l">Live counters</div><div style="font-size:1.4rem;margin-top:6px">'
    f'{light(bool(h), "Recording", "Stopped")}</div>'
    '<div class="l">The service counts traffic, speed and empty searches for the Grafana screen</div></div>'
    '</div>', unsafe_allow_html=True)

if h and detailed():
    b = st.columns([1, 1, 4])
    b[0].link_button("API docs", f"{PUBLIC_API_URL}/docs", icon=":material/description:", width="stretch")
    b[1].link_button("Grafana", f"{os.getenv('GRAFANA_URL', 'http://localhost:3000')}/d/ecom-search",
                     icon=":material/monitoring:", width="stretch")
elif not h:
    note(f"No search service at `{API_URL}`. The search page builds the engine inside the app when run locally. "
         "Start the full stack with `docker compose -f docker/docker-compose.yml --profile monitoring up`.",
         kind="warn")

if detailed() and h:
    c = st.columns(4)
    c[0].metric("Products indexed", f"{h['products_indexed']:,}", border=True)
    c[1].metric("Embedding model", h["embedding_model"].split("/")[-1].replace("multi-qa-", "").replace("-cos-v1", ""),
                border=True, help=h["embedding_model"])
    c[2].metric("Intent model", h["intent_model"], border=True)
    try:
        lines = requests.get(f"{API_URL}/metrics", timeout=2).text.splitlines()
        req = sum(float(l.split()[-1]) for l in lines if l.startswith("search_requests_total"))
        c[3].metric("Requests since start", f"{req:,.0f}", border=True)
    except (requests.RequestException, IndexError, ValueError):
        pass

if detailed():
    st.write("")
    section("Speed in detail", "p95 is the time within which 95 out of 100 searches are answered; p50 is the middle "
                               "search.")
    s = st.columns(4)
    if snap is not None:
        s[0].metric("p95 in Docker, pipeline", f"{p95_docker:.1f} ms", border=True,
                    help=f"{snap['searches sent']:.0f} logged searches replayed through the Docker stack "
                         "(evaluation/replay_traffic.py), with the Qdrant server.")
        s[1].metric("p95 round trip (client)", f"{snap['client round trip p95 (ms)']:.1f} ms", border=True,
                    help="Includes HTTP and JSON on top of the pipeline time.")
        s[2].metric("p50 in Docker, pipeline", f"{snap['pipeline latency p50 (ms)']:.1f} ms", border=True)
    s[3].metric("p95 on the laptop", f"{p95:.1f} ms", border=True,
                help="In-process, measured during the offline evaluation; varies with how busy the laptop is.")
    note("The Docker figure is the one reported, because it measures the running service. The laptop figure moves "
         "between about 25 and 38 ms depending on what else the laptop is doing. Grafana shows live latency as "
         "`search_engine_latency_seconds`.")

# ----------------------------------------------------------------------------- request path
st.write("")
section("How a search is answered", "Every search goes through these seven steps, in about 25 milliseconds.")
STEPS = [
    ("Clean up", "Lower-case, strip symbols, read price phrases like “under 30”.", "normalizer"),
    ("Fix spelling", "Correct typos and split words stuck together: “jblheadphones” → “jbl headphones”.", "SymSpell"),
    ("Understand intent", "Product, brand, price or a help question; help questions go straight to the help centre.",
     "FastText + rules"),
    ("Apply filters", "Brand, colour, gender and price limits taken from the query.", "rules"),
    ("Find candidates", "Meaning-based search plus keyword search with synonyms, combined.", "Qdrant + BM25"),
    ("Drop weak matches", "If nothing good is left, relax a filter or answer “not sold here”.",
     "threshold 0.55"),
    ("Rank", "0.70 × relevance + 0.15 × in stock + 0.15 × popularity.", "scoring"),
]
cards = "".join(
    f'<div class="pcard" style="gap:4px"><div style="color:#257de0;font-weight:700;font-size:.8rem">STEP {i}</div>'
    f'<div style="font-weight:650">{html.escape(t)}</div><div class="m" style="white-space:normal;line-height:1.4">'
    f'{html.escape(d)}</div>'
    + (f'<div style="margin-top:auto"><span class="tag blue">{html.escape(tool)}</span></div>' if detailed() else "")
    + '</div>'
    for i, (t, d, tool) in enumerate(STEPS, 1))
st.markdown(f'<div class="pgrid" style="grid-template-columns:repeat(7,1fr);gap:10px">{cards}</div>',
            unsafe_allow_html=True)

# ----------------------------------------------------------------------------- architecture
if not detailed():
    st.stop()

st.write("")
section("How the parts fit together", "Data flows left to right. Dashed lines are offline steps that feed this "
                                     "dashboard.")
st.graphviz_chart("""
digraph G {
  rankdir=LR; nodesep=0.3; ranksep=0.45; bgcolor="transparent";
  node [shape=box style="rounded,filled" fillcolor="#ffffff" color="#d5d9df" fontname="Helvetica" fontsize=11
        fontcolor="#191919" margin="0.15,0.07"];
  edge [color="#9c9c9c" arrowsize=0.6];
  subgraph cluster_i { label="Data"; style="rounded"; color="#e4e6ea"; fontname="Helvetica"; fontcolor="#5f6368";
    cat [label="Amazon US catalog\\n16,000 products"]; logs [label="Search & click logs\\n(simulated)"]; }
  subgraph cluster_p { label="Models & indexes"; style="rounded"; color="#e4e6ea"; fontname="Helvetica"; fontcolor="#5f6368";
    clean [label="Catalog cleaning"]; sym [label="SymSpell dictionary"]; ft [label="FastText intent"];
    emb [label="Sentence-Transformers\\nembeddings"]; bm [label="BM25 index\\n+ synonyms"]; beh [label="Popularity signal"]; }
  subgraph cluster_s { label="Serving"; style="rounded"; color="#e4e6ea"; fontname="Helvetica"; fontcolor="#5f6368";
    qd [label="Qdrant" fillcolor="#e8f1fc" color="#84b9f3"]; api [label="FastAPI /search" fillcolor="#e8f1fc" color="#84b9f3"]; }
  subgraph cluster_f { label="Users & monitoring"; style="rounded"; color="#e4e6ea"; fontname="Helvetica"; fontcolor="#5f6368";
    ui [label="Streamlit app"]; prom [label="Prometheus"]; graf [label="Grafana"]; }
  ev [label="Offline evaluation\\noracle · click model · ROI" fillcolor="#fdf6f2" color="#f5b896"];
  cat -> clean -> emb -> qd; clean -> bm; logs -> sym; logs -> ft; clean -> beh; clean -> sym;
  qd -> api; bm -> api; sym -> api; ft -> api; beh -> api;
  api -> ui; api -> prom -> graf;
  logs -> ev [style=dashed]; ev -> ui [style=dashed label=" outputs/*.csv" fontsize=9 fontcolor="#5f6368"];
}
""", width="stretch")

# ----------------------------------------------------------------------------- component checks
st.write("")
if detailed():
    section("Each model on its own test data",
            "Every component is tested separately, next to the business measure it drives.")
if detailed() and output_exists("component_evaluation.csv"):
    st.dataframe(load_csv("component_evaluation.csv"), hide_index=True, column_config={
        "component": "Component", "metric": "Measure",
        "value": st.column_config.NumberColumn("Result", format="%.1f"),
        "test_size": st.column_config.NumberColumn("Test cases", format="%d"),
        "business_kpi": "Business measure it drives"})
if detailed() and output_exists("intent_metrics.csv"):
    with st.expander("Intent classifier per class (FastText alone, before the rule layer)"):
        st.dataframe(load_csv("intent_metrics.csv"), hide_index=True)
        st.caption("Help questions are the weak class for the model alone (few test examples, unusual wording). "
                   "The rule layer catches them, so the full pipeline still routes almost all help questions.")
