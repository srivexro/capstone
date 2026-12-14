"""Search demo: what the new search did with the query, step by step, and its results next to the old search's."""
import html

import pandas as pd
import requests
import streamlit as st

from common import API_URL, detailed, page_header, search, search_old

EXAMPLES = [
    "lgo under 30", "jblheadphones", "wathc", "rucksack", "black backpack for men",
    "running shoes between 50 and 100", "track my order", "iphone", "lawn mower",
]
HELP_PAGES = {
    "/help/orders": "Track or cancel an order", "/help/refunds": "Refund status",
    "/help/returns": "Returns & return policy", "/help/payments": "Payments, cards & gift cards",
    "/help/delivery": "Shipping & delivery", "/help/exchange": "Exchanges",
    "/help/account": "Account & sign-in", "/help/contact": "Contact customer service",
}
INTENTS = {"product_search": "a product", "attribute_search": "a product with a colour or gender",
           "brand_search": "a brand", "price_filter": "a product with a price limit",
           "non_product_service_query": "a customer-service question"}
FILTER_NAMES = {"price_max": "under $", "price_min": "over $", "brand": "brand: ", "color": "colour: ",
                "gender": "for: "}
e = html.escape

page_header("Try the search",
            "Type a query the way a shopper would, typos included. The strip below shows what the new search did "
            "with it, and the two columns compare its results with the old search.",
            badge="Live demo · 16,000 Amazon US products", badge_icon=":material/storefront:",
            detail_adds="the tool behind each step, each product's relevance and final score, and the raw API "
                        "response")

if "q" not in st.session_state:
    st.session_state.q = EXAMPLES[0]


def _pick():
    if st.session_state.example:
        st.session_state.q = st.session_state.example
    st.session_state.example = None


with st.form("search", border=False):
    c1, c2, c3 = st.columns([7, 1.4, 1.2], vertical_alignment="bottom")
    query = c1.text_input("Search", key="q", label_visibility="collapsed", placeholder="Search for products",
                          icon=":material/search:")
    top_k = c2.selectbox("Results", [6, 12, 24], index=0, label_visibility="collapsed",
                         format_func=lambda n: f"{n} results")
    c3.form_submit_button("Search", type="primary", width="stretch")
st.pills("Or try one of these", EXAMPLES, key="example", on_change=_pick)

if not query.strip():
    st.stop()

q = query.strip()[:200]
try:
    res, backend = search(q, top_k)
    old = search_old(q, top_k)
except requests.RequestException:
    st.error(f"The search service at {API_URL} is not reachable. Start it with "
             "`uvicorn app.main:app --port 8000` or `docker compose -f docker/docker-compose.yml up`.")
    st.stop()

# ----------------------------------------------------------------------------- step strip
steps = []
fixed = res["corrections"]
steps.append(("You typed", f"“{e(res['original_query'])}”", True))
steps.append(("Spelling", ", ".join(f"{e(w)} → <b>{e(r)}</b>" for w, r in fixed.items()) if fixed else "nothing to fix",
              bool(fixed)))
steps.append(("Understood as", e(INTENTS.get(res["intent"], res["intent"])), True))
if res["constraints"]:
    parts = []
    for k, v in res["constraints"].items():
        v = f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, (int, float)) else v
        parts.append(f"{FILTER_NAMES.get(k, k + ': ')}{v}")
    relaxed = f" (dropped: {', '.join(res['relaxed_constraints'])})" if res["relaxed_constraints"] else ""
    steps.append(("Filters", e(", ".join(parts) + relaxed), True))
else:
    steps.append(("Filters", "none", False))
if res["redirect"]:
    outcome = "sent to the help centre"
elif res["zero_result_reason"] == "no_search_terms":
    outcome = "nothing to search for"
elif res["result_count"] == 0:
    outcome = "not sold here, said plainly"
else:
    outcome = f"{res['result_count']} products"
steps.append(("Result", f"{e(outcome)} in {res['latency_ms']:.0f} ms", True))

# Detailed view: the tool behind each step, under the plain description.
src = res.get("intent_source", "")
recovery = ", ".join(s.replace("_", " ") for s in res.get("recovery_steps") or [])
TECH = ["normaliser", "SymSpell",
        f"FastText, {res['intent_confidence']:.0%} sure" if src == "fasttext" else "rule layer",
        "rule-based extraction",
        f"Qdrant + BM25, gate 0.55{' · ' + e(recovery) if recovery else ''}"]


def step_html(i, k, v, on):
    tech = f'<span class="tech">{TECH[i]}</span>' if detailed() else ""
    return f'<div class="step {"on" if on else ""}"><b>{k}</b>{v}{tech}</div>'


st.markdown('<div class="steps">' + "".join(step_html(i, k, v, on) for i, (k, v, on) in enumerate(steps))
            + "</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- old vs new
left, right = st.columns([1, 2.3], gap="large")

with left:
    st.markdown(f'<div class="colhead old">Old search · {old["result_count"]:,} found</div>', unsafe_allow_html=True)
    if old["result_count"] == 0:
        st.markdown('<div class="empty" style="padding:1.6rem .8rem"><div class="i">∅</div><h4>Nothing found</h4>'
                    '<p>Every word had to appear in a product title exactly as typed.</p></div>',
                    unsafe_allow_html=True)
    else:
        rows = []
        for p in old["products"]:
            img = f'<img src="{e(p["image_url"])}" alt="">' if p.get("image_url") else ""
            rows.append(f'<div class="orow">{img}<div><div class="tt">{e(p["title"])}</div>'
                        f'<b>${p["price"]:,.2f}</b></div></div>')
        st.markdown(f'<div class="olist">{"".join(rows)}</div>', unsafe_allow_html=True)

with right:
    st.markdown(f'<div class="colhead new">New search · {res["result_count"]} shown</div>', unsafe_allow_html=True)
    shown = res["corrected_query"] if res["corrections"] else res["original_query"]
    if res["redirect"]:
        page = HELP_PAGES.get(res["redirect"], "Help centre")
        st.markdown(f'<div class="empty"><div class="i">💬</div><h4>This is a customer-service question</h4>'
                    f'<p>The shopper goes straight to <b>{e(page)}</b> instead of an empty product page.</p></div>',
                    unsafe_allow_html=True)
    elif res["zero_result_reason"] == "no_search_terms":
        st.markdown('<div class="empty"><div class="i">⌨️</div><h4>Nothing to search for</h4>'
                    '<p>The query has no product words, brand, colour or price in it. Try a product name, such '
                    'as “running shoes”.</p></div>', unsafe_allow_html=True)
    elif res["result_count"] == 0:
        st.markdown(f'<div class="empty"><div class="i">📦</div><h4>The shop doesn\'t sell “{e(shown)}”</h4>'
                    '<p>The search says so instead of showing unrelated products, and records the query as '
                    '<b>unmet demand</b> for the buying team (see Missed searches).</p></div>',
                    unsafe_allow_html=True)
    else:
        cards = []
        for p in res["products"]:
            img = (f'<img src="{e(p["image_url"])}" alt="" loading="lazy">' if p.get("image_url")
                   else '<span style="color:#b0b4ba">no image</span>')
            meta = " · ".join(x for x in (p["brand"], p["category"]) if x and x not in ("Unknown", "Unbranded"))
            stock = ('<span class="tag ok">In stock</span>' if p["in_stock"]
                     else '<span class="tag no">Out of stock</span>')
            body = (f'<div class="img">{img}</div><div class="t">{e(p["title"])}</div>'
                    f'<div class="m">{e(meta) or "&nbsp;"}</div>'
                    f'<div class="row"><span class="p">${p["price"]:,.2f}</span>{stock}</div>')
            if p.get("product_url"):
                body = f'<a href="{e(p["product_url"])}" target="_blank" rel="noopener">{body}</a>'
            cards.append(f'<div class="pcard" title="{e(p["title"])}">{body}</div>')
        st.markdown(f'<div class="pgrid">{"".join(cards)}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------- technical detail
if detailed():
    st.write("")
    with st.expander("Why this order? Ranking details", expanded=True):
        st.caption("Final score = 0.70 × relevance + 0.15 × in stock + 0.15 × popularity "
                   "(units bought last month, reviews and stars from the catalog).")
        if res["products"]:
            df = pd.DataFrame(res["products"])[["title", "price", "in_stock", "relevance", "score"]]
            df.index = range(1, len(df) + 1)
            st.dataframe(df, column_config={
                "title": st.column_config.TextColumn("Product", width="large"),
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "in_stock": st.column_config.CheckboxColumn("In stock"),
                "relevance": st.column_config.ProgressColumn("Relevance", min_value=0, max_value=1, format="%.2f"),
                "score": st.column_config.NumberColumn("Score", format="%.3f")})
        st.caption(f"Intent model: {res['intent_source']} ({res['intent_confidence']:.0%} confident) · "
                   f"recovery steps: {', '.join(res.get('recovery_steps') or []) or 'none'} · "
                   f"served {'by the API' if backend == 'api' else 'in-process'}")
    with st.expander("Raw API response"):
        st.json(res, expanded=False)
