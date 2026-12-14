"""Shared helpers for the Streamlit frontend: paths, data loading, API client, and the design system
(colours, page layout pieces and chart styling) every page uses, so all pages look and read the same."""
from __future__ import annotations

import html
import os
import re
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

# ----------------------------------------------------------------------------- colours
# Checked with the data-viz palette validator (lightness band, colour-blind separation, contrast).
# The old system is a muted grey on purpose: the new pipeline is the one the eye should follow.
C_NEW = "#257de0"       # new pipeline (categorical slot 1)
C_ALT = "#f47230"       # a second variant, e.g. TF-IDF embeddings (slot 2)
C_LEGACY = "#9c9c9c"    # old keyword search (de-emphasised baseline)
INK, INK_2, GRID = "#191919", "#5f6368", "#ececec"
# Status colours: only where a colour means good / bad, and always next to a text label.
C_GOOD, C_SERIOUS, C_BAD, C_NEUTRAL, C_HELP = "#008a17", "#f18a59", "#dc3c3d", "#7a7a7a", "#6a4ce2"

# What happens to a search: one fixed colour per outcome, used on every page.
OUTCOME_COLORS = {
    "Relevant products": C_GOOD,
    "Sent to the help centre": C_HELP,
    "Honest 'not sold here'": C_NEUTRAL,
    "Unrelated products shown": C_SERIOUS,
    "Empty, though we sell it": C_BAD,
}

# ----------------------------------------------------------------------------- page layout
_CSS = """
<style>
.block-container {max-width: 1240px; padding-top: 3.2rem; padding-bottom: 3rem;}
h1 {font-size: 2rem !important; font-weight: 700 !important; letter-spacing: -0.02em; padding-bottom: 0.2rem !important;}
h2, h3 {letter-spacing: -0.01em;}
h3 {font-size: 1.2rem !important; padding-top: 0.4rem !important;}
[data-testid="stMetric"] {background: #ffffff; padding: 14px 18px !important;}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #5f6368;}
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {white-space: normal !important; overflow: visible !important;}
[data-testid="stMetricValue"] {font-size: 1.75rem; font-weight: 650;}
[data-testid="stCaptionContainer"] {color: #5f6368; opacity: 1;}
.stTabs [data-baseweb="tab-list"] {gap: 1.4rem;}
.stTabs [data-baseweb="tab"] p {font-size: 0.95rem; font-weight: 550;}
.lede {color: #5f6368; font-size: 1.02rem; margin: -0.3rem 0 1.2rem 0; max-width: 820px; line-height: 1.5;}
.note {border-left: 3px solid #257de0; background: #f4f8fd; padding: 0.7rem 1rem; border-radius: 0 8px 8px 0;
       margin: 0.4rem 0 1rem 0; font-size: 0.93rem; line-height: 1.55; color: #191919;}
.note.warn {border-left-color: #f18a59; background: #fdf6f2;}
.note ul {margin: 0.2rem 0 0 0; padding-left: 1.1rem;} .note li {margin: 0.15rem 0;}
.footer {color: #8a8f98; font-size: 0.8rem; border-top: 1px solid #ececec; margin-top: 3rem; padding-top: 0.9rem;}
/* search page */
.pgrid {display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 14px;}
.pcard {border: 1px solid #e4e6ea; border-radius: 12px; padding: 12px; background: #fff; display: flex;
        flex-direction: column; gap: 6px; transition: box-shadow .15s, border-color .15s;}
.pcard:hover {box-shadow: 0 4px 14px rgba(0,0,0,.07); border-color: #cfd5dd;}
.pcard .img {height: 150px; display: flex; align-items: center; justify-content: center; background: #fafafa;
             border-radius: 8px;}
.pcard .img img {max-height: 138px; max-width: 92%; object-fit: contain; mix-blend-mode: multiply;}
.pcard .t {font-size: 0.88rem; font-weight: 550; line-height: 1.35; color: #191919; display: -webkit-box;
           -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 2.4em;}
.pcard a {text-decoration: none;} .pcard a:hover .t {color: #1b64be;}
.pcard .m {font-size: 0.78rem; color: #5f6368; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.pcard .p {font-size: 1.15rem; font-weight: 700; color: #191919;}
.pcard .row {display: flex; justify-content: space-between; align-items: center; margin-top: auto;}
.tag {display: inline-block; font-size: 0.74rem; padding: 2px 8px; border-radius: 999px; font-weight: 550;}
.tag.ok {background: #e8f5ea; color: #006812;} .tag.no {background: #fdecec; color: #b42324;}
.tag.blue {background: #e8f1fc; color: #1b5fae;} .tag.orange {background: #fdf0e9; color: #a94a17;}
.trace {display: grid; grid-template-columns: 92px 1fr; row-gap: 10px; column-gap: 10px; font-size: 0.9rem;}
.trace .k {color: #5f6368;} .trace .v {color: #191919;} .trace s {color: #8a8f98;}
.empty {text-align: center; padding: 2.6rem 1rem; border: 1px dashed #d5d9df; border-radius: 12px; background: #fbfbfc;}
.empty .i {font-size: 2rem;} .empty h4 {margin: 0.4rem 0 0.3rem 0;} .empty p {color: #5f6368; margin: 0 auto; max-width: 520px;}
.steps {display: flex; gap: 6px; flex-wrap: wrap; margin: 0.4rem 0 1rem 0;}
.step {flex: 1 1 140px; border: 1px solid #e4e6ea; border-radius: 10px; padding: 8px 10px; background: #fafafa;
       font-size: 0.82rem; color: #8a8f98; position: relative;}
.step b {display: block; font-size: 0.75rem; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 2px;}
.step.on {border-color: #84b9f3; background: #f4f8fd; color: #191919;} .step.on b {color: #1b64be;}
.step .tech {display: block; margin-top: 4px; font-size: 0.72rem; color: #1b64be; font-family: ui-monospace, monospace;}
.colhead {font-weight: 650; font-size: 1rem; padding: 8px 12px; border-radius: 10px; margin-bottom: 10px;}
.colhead.old {background: #f2f2f2; color: #5f6368;} .colhead.new {background: #e8f1fc; color: #1b5fae;}
.olist {display: flex; flex-direction: column; gap: 8px;}
.orow {display: flex; gap: 10px; align-items: center; border: 1px solid #e4e6ea; border-radius: 10px; padding: 8px;
       background: #fff; font-size: 0.85rem;}
.orow img {width: 52px; height: 52px; object-fit: contain; mix-blend-mode: multiply;}
.orow .tt {display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;}
.hero {display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 0.6rem 0 1.4rem 0;}
.hero > div {border: 1px solid #e4e6ea; border-radius: 14px; padding: 18px; background: #fff;}
.hero .n {font-size: 2.3rem; font-weight: 750; color: #191919; line-height: 1.1;}
.hero .n small {font-size: 1rem; color: #8a8f98; font-weight: 500;}
.hero .l {color: #5f6368; font-size: 0.92rem; margin-top: 6px; line-height: 1.4;}
.story {display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 1.2rem;}
.story > div {border-top: 3px solid #257de0; padding: 10px 2px; font-size: 0.93rem; line-height: 1.5; color: #191919;}
.story .h {display: block; font-weight: 700; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .05em; color: #1b64be;
              margin-bottom: 4px;}
.ex {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 0.3rem 0 1rem 0;}
.ex > div {border: 1px solid #e4e6ea; border-radius: 12px; padding: 12px 14px; background: #fff; font-size: 0.88rem;}
.ex .q {font-family: ui-monospace, monospace; font-size: 0.95rem; font-weight: 600; margin-bottom: 8px;}
.ex .b {color: #b42324;} .ex .a {color: #006812;} .ex .r {color: #5f6368; margin-top: 6px; font-size: 0.82rem;}
.light {display: inline-flex; align-items: center; gap: 6px; font-weight: 600;}
.light::before {content: ""; width: 10px; height: 10px; border-radius: 50%; background: currentColor;}
.light.ok {color: #008a17;} .light.bad {color: #dc3c3d;}
.resulthead {font-size: 1.15rem; font-weight: 650; margin: 0.2rem 0 0.1rem 0;}
.resultsub {color: #5f6368; font-size: 0.9rem; margin-bottom: 0.8rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


GLOSSARY = {
    "Search pipeline": "The chain of steps the new search runs for every query: fix spelling, work out what the "
                       "shopper wants, find products, check they fit, rank them.",
    "Zero-result search": "A search that shows the shopper an empty page.",
    "Conversion": "The share of searches that end in a purchase.",
    "Click-through rate (CTR)": "The share of searches where the shopper clicks at least one product.",
    "Bounce": "A search where the shopper leaves without clicking anything.",
    "Percentage points (pp)": "The plain difference between two percentages: going from 9.6% to 12.0% is a rise "
                              "of 2.4 points.",
    "Simulated logs": "Search and click records generated by a program on the real catalog, because no shop "
                      "publishes its own. Business figures built on them are estimates.",
    "Click model": "A formula for how likely a shopper is to look at, click and buy each result, tuned so the "
                   "old search reproduces the clicks and sales in the log.",
    "nDCG@10 (ranking score)": "A score from 0 to 1 for how well the top 10 results put the best products first. "
                               "1 means every best match sits at the top.",
    "Precision@10": "The share of the top 10 results that are useful.",
    "p95 latency": "The time within which 95 out of 100 searches are answered. The target is 30 milliseconds "
                   "(0.03 seconds).",
    "Automatic judge (oracle)": "A program that grades each product against what the shopper asked for, using "
                                "only catalog facts such as type, brand, colour and price. It never looks at "
                                "either search, so it can judge both fairly.",
    "Test set and dev set": "Two separate halves of the evaluation queries. Settings are tuned on the dev half; "
                            "results are reported on the test half, which the tuning never saw.",
    "Agreement beyond chance (Cohen's κ)": "How much two judges agree after removing the agreement you would get "
                                           "by luck. 0 is luck only, 1 is perfect agreement.",
    "p-value": "The chance of seeing a gain this large if the new search were really no better. Below 0.05 is "
               "usually read as \"not luck\".",
    "What each part adds (ablation)": "Switching parts of the search on or off one at a time to see how much each "
                                      "one contributes.",
    "Relevance gate": "The check that drops weak matches. If nothing passes, the search says the store doesn't "
                      "sell the product instead of showing unrelated items.",
    "Meaning-based search (embeddings)": "Turning text into numbers so that products with similar meaning end up "
                                         "close together, even with different words (\"rucksack\" finds "
                                         "backpacks). Done with Sentence-Transformers and stored in Qdrant.",
    "Keyword search (BM25)": "Finding products that contain the query's words, scored by how rare and frequent "
                             "those words are.",
    "SymSpell": "The spelling corrector. It also splits words typed together (\"jblheadphones\").",
    "FastText (intent)": "A small text classifier that decides what kind of search it is: a product, a brand, a "
                         "price limit or a customer-service question.",
    "FastAPI": "The web service that answers search requests from the shop.",
    "Grafana": "The live monitoring screen for the running service: traffic, speed and empty searches.",
    "Share of the gain kept (realisation)": "The part of the simulated sales gain we assume would also appear in "
                                            "a real test. The team uses 10%, 25% and 50%.",
    "Contribution margin": "Profit on each extra dollar of sales after the cost of the goods.",
    "Payback": "How many months of extra profit it takes to cover the cost of building the system.",
    "ROI": "Return on investment: profit gained compared with money spent, over 12 months.",
    "NPV": "Net present value: what three years of benefit is worth in today's money, after costs.",
    "Break-even lift": "The smallest rise in conversion that still covers all costs within 12 months.",
}


def detailed() -> bool:
    """True when the reader switched on "Detailed view" (technical tabs, tables and terms)."""
    return st.session_state.get("_detailed", False)


def _sync_detail():
    st.session_state._detailed = st.session_state._detail_toggle


def glossary_button() -> None:
    with st.popover("Glossary", icon=":material/menu_book:"):
        st.markdown("**Terms used in this app**")
        for term, meaning in GLOSSARY.items():
            st.markdown(f"**{term}**  \n{meaning}")


def page_header(title: str, lede: str, badge: str | None = None, badge_color: str = "blue",
                badge_icon: str | None = None, show_detail_switch: bool = True,
                detail_adds: str | None = None) -> None:
    """Badge (what kind of data this is), glossary and detail switch, title, and the page's question.

    detail_adds: what Detailed view adds on this page, as a lower-case phrase without a full stop
    ("the payback calculator and ..."). With the
    switch off it is offered in one line under the title; with it on it is confirmed there, so the reader sees
    the switch take effect even when the extra charts are further down the page."""
    # Switch and glossary sit in a right-aligned row sized to its content, so the switch label is never cut
    # short ("Detailed ...") on a narrow window, as it was in fixed-width columns.
    left, right = st.columns([1, 1], vertical_alignment="center")
    with left:
        if badge:
            st.badge(badge, color=badge_color, icon=badge_icon)
    with right.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="medium"):
        if show_detail_switch:
            # The switch is keyed only (no value=): passing value= as well gives the widget a new identity each
            # time it flips, and a click that arrives while the page is still redrawing is then lost. Its state
            # is dropped on pages without the switch, so it is seeded again from the lasting _detailed flag.
            if "_detail_toggle" not in st.session_state:
                st.session_state._detail_toggle = detailed()
            st.toggle("Detailed view", key="_detail_toggle", on_change=_sync_detail,
                      help="Off: the main findings in plain words. On: the technical measures, method checks and full "
                           "tables behind them.", width="content")
        glossary_button()
    st.title(title, anchor=False)
    st.markdown(f'<p class="lede">{_md(lede)}</p>', unsafe_allow_html=True)
    if show_detail_switch and detail_adds:
        if detailed():
            st.info(f"**Detailed view is on.** This page now also shows {detail_adds}.", icon=":material/tune:")
        else:
            st.caption(f":material/tune: Switch on **Detailed view** (top right) for {detail_adds}.")


def section(title: str, caption: str | None = None) -> None:
    """Section title plus one line on what the chart or table below shows (read it before the chart)."""
    st.subheader(title, anchor=False)
    if caption:
        st.caption(caption)


def note(text: str, kind: str = "info") -> None:
    """The one thing to take away from the chart above. Supports **bold**, *italic*, `code` and '- ' bullets."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    bullets = [l[2:] for l in lines if l.startswith("- ")]
    head = " ".join(l for l in lines if not l.startswith("- "))
    body = _md(head)
    if bullets:
        body += "<ul>" + "".join(f"<li>{_md(b)}</li>" for b in bullets) + "</ul>"
    st.markdown(f'<div class="note {"warn" if kind == "warn" else ""}">{body}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<div class="footer">PS13 capstone · Dynamic e-commerce search and zero-result query resolution · '
                "Catalog: 16,000 real products from the Amazon US 2023 dataset (ODC-By). Search and click logs "
                "are simulated, so business figures are offline estimates, not live results.</div>",
                unsafe_allow_html=True)


def _md(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


# ----------------------------------------------------------------------------- charts
def style_fig(fig, height: int = 340, legend: bool = True):
    """Quiet chart chrome: hairline grid, no chart title (the section title above carries it),
    legend top-left, rounded bar ends, plain hover labels."""
    fig.update_layout(
        height=height, template="plotly_white", showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'Source Sans 3', 'Source Sans Pro', system-ui, sans-serif", size=13, color=INK_2),
        margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="", traceorder="normal",
                    font=dict(color=INK), itemclick=False, itemdoubleclick=False),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK, size=13)),
        barcornerradius=4, bargap=0.35, bargroupgap=0.08,
        uniformtext=dict(minsize=11, mode="hide"),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks="", title_font=dict(size=12))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks="", title_font=dict(size=12))
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    fig.for_each_trace(lambda t: t.update(textfont_color=INK) if t.type == "bar" and not t.textfont.color else None)
    return fig


def chart(fig, height: int = 340, legend: bool = True) -> None:
    st.plotly_chart(style_fig(fig, height, legend), theme=None, config={"displayModeBar": False})


def trend(new_v: float, old_v: float, lower_is_better: bool = False) -> dict:
    """st.metric arguments for a change written in words ("up 2.4 points"): arrow follows the direction, colour
    follows whether that direction is good."""
    up = new_v >= old_v
    good = up != lower_is_better
    return dict(delta_arrow="up" if up else "down", delta_color="green" if good else "red")


def dot_grid(shares: dict, colors: dict, title_for: str = "") -> None:
    """100 squares, one per search, coloured by outcome: easier to read than percentages.
    shares: label -> share of searches (0-100); squares are rounded to whole searches."""
    import plotly.graph_objects as go
    counts = {k: v for k, v in shares.items()}
    whole = {k: int(v) for k, v in counts.items()}
    for k in sorted(counts, key=lambda k: counts[k] - int(counts[k]), reverse=True)[:100 - sum(whole.values())]:
        whole[k] += 1                                    # largest remainders, so the squares add up to 100
    fig = go.Figure()
    i = 0
    for label, n in whole.items():
        cells = list(range(i, i + n))
        i += n
        fig.add_scatter(x=[c % 20 for c in cells], y=[c // 20 for c in cells], mode="markers", name=label,
                        marker=dict(symbol="square", size=17, color=colors[label], line=dict(color="white", width=1)),
                        hovertemplate=f"{label}: {n} in 100 searches<extra></extra>")
    fig.update_layout(xaxis=dict(visible=False, range=[-0.7, 19.7]),
                      yaxis=dict(visible=False, range=[4.7, -0.7], scaleanchor="x"))
    if title_for:
        st.markdown(f"**{title_for}**")
    chart(fig, 150, legend=False)


def color_key(colors: dict) -> None:
    """One legend for several charts that share the same colours."""
    items = "".join(f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:18px">'
                    f'<span style="width:12px;height:12px;border-radius:3px;background:{c}"></span>{html.escape(k)}'
                    "</span>" for k, c in colors.items())
    st.markdown(f'<div style="font-size:.88rem;color:#191919;margin:.2rem 0 .6rem 0">{items}</div>',
                unsafe_allow_html=True)


def usd(x: float) -> str:
    """US dollars, short form: $950, $26.6k, $3.48M."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.2f}M"
    if abs(x) >= 1e4:
        return f"${x / 1e3:,.1f}k"
    return f"${x:,.0f}"


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(OUTPUTS_DIR, name))


def output_exists(name: str) -> bool:
    return os.path.exists(os.path.join(OUTPUTS_DIR, name))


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
    res.setdefault("original_query", query)          # the API adds this field; the engine does not
    return res, "in-process"


def search_old(query: str, top_k: int) -> dict:
    """The old keyword search, for the side-by-side comparison on the search page."""
    try:
        r = requests.get(f"{API_URL}/search/baseline", params={"query": query, "top_k": top_k}, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        if SEARCH_MODE == "api":
            raise
    return _local_engine().baseline_search(query, top_k=top_k)


EXAMPLE_QUERIES = ["wathc", "wirelessearbuds", "billfold", "smoothie maker", "ladies hat", "jblheadphones"]


def example_cards(log: pd.DataFrame, queries: list | None = None) -> None:
    """Before/after cards for searches that used to find nothing, for the queries given (in that order)."""
    rec = log[log.outcome == "answered with relevant products"].drop_duplicates("query").set_index("query")
    picks = rec.loc[[q for q in (queries or EXAMPLE_QUERIES[:3]) if q in rec.index]].reset_index()
    how = {"Spelling mistake": "spelling fixed to", "Words stuck together": "words split into",
           "Everyday word the catalog doesn't use": "matched by meaning",
           "Filter combination too narrow": "closest match shown"}
    cards = []
    for r in picks.itertuples():
        fix = how.get(r.failure_cause, "")
        if fix.endswith("to") or fix.endswith("into"):
            fix = f"{fix} “{r.corrected_query}”"
        top = str(r.top_result)
        cards.append(f'<div><div class="q">{html.escape(r.query)}</div>'
                     f'<div class="b">✗ Old search: nothing found</div>'
                     f'<div class="a">✓ New search: {html.escape(top[:70] + ("…" if len(top) > 70 else ""))}</div>'
                     f'<div class="r">{html.escape(r.failure_cause)}: {html.escape(fix)} · '
                     f'{int(r.frequency):,} searches in the log</div></div>')
    st.markdown(f'<div class="ex">{"".join(cards)}</div>', unsafe_allow_html=True)
