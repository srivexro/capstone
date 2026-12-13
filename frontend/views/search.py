"""Shopper-facing search demo: results plus a transparent view of what the pipeline did."""
import html

import pandas as pd
import requests
import streamlit as st

from common import API_URL, search

EXAMPLES = [
    "nik shose under 3000", "nikemen", "black backpack for men", "phone between 10k and 20k",
    "iphone", "jogging shoes", "pondsdskincare", "track my order", "washing machine 9kg",
]

HELP_PAGES = {
    "/help/orders": "Track or cancel an order", "/help/refunds": "Refund status",
    "/help/returns": "Returns & return policy", "/help/payments": "Payments, EMI & cash on delivery",
    "/help/delivery": "Delivery & shipping charges", "/help/exchange": "Exchanges",
    "/help/contact": "Contact customer care",
}

st.title("Product search")
st.caption("Type the way shoppers do: typos, words stuck together, prices in words, brand nicknames.")

if "q" not in st.session_state:
    st.session_state.q = EXAMPLES[0]


with st.form("search", border=False):
    c1, c2, c3 = st.columns([6, 1.3, 1])
    query = c1.text_input("Search", key="q", label_visibility="collapsed", placeholder="Search for products")
    top_k = c2.selectbox("Results", [5, 10, 20], index=1, label_visibility="collapsed")
    c3.form_submit_button("Search", type="primary", use_container_width=True)

def _pick():
    if st.session_state.example:
        st.session_state.q = st.session_state.example
    st.session_state.example = None


st.pills("Try", EXAMPLES, key="example", on_change=_pick)

if not query.strip():
    st.stop()

try:
    res, backend = search(query.strip()[:200], top_k)
except requests.RequestException:
    st.error(f"The search API at {API_URL} is not reachable. Start it with "
             "`uvicorn app.main:app --port 8000` or `docker compose -f docker/docker-compose.yml up`.")
    st.stop()

# ----------------------------------------------------------------------------- what the pipeline did
st.divider()
left, right = st.columns([3, 1.2], gap="large")

with right:
    st.subheader("How the query was understood", divider="gray")
    if res["corrections"]:
        st.markdown("**Spelling fixed**")
        for wrong, right_ in res["corrections"].items():
            st.markdown(f"~~{html.escape(wrong)}~~ → **{html.escape(right_)}**")
    else:
        st.markdown("**Spelling**: no change")
    st.markdown(f"**Intent**: `{res['intent']}` ({res['intent_source']}, {res['intent_confidence']:.0%})")
    if res["constraints"]:
        chips = []
        for k, v in res["constraints"].items():
            label = {"price_max": "max ₹", "price_min": "min ₹"}.get(k, f"{k}: ")
            v = f"{v:,.0f}" if isinstance(v, (int, float)) else v
            chips.append(f":blue-badge[{label}{v}]")
        st.markdown("**Filters**: " + " ".join(chips))
    if res["relaxed_constraints"]:
        st.markdown("**Relaxed to avoid an empty page**: " +
                    " ".join(f":orange-badge[{c}]" for c in res["relaxed_constraints"]))
    if res.get("recovery_steps"):
        with st.expander("Recovery steps"):
            for s in res["recovery_steps"]:
                st.markdown(f"- {s}")
    st.caption(f"{res['latency_ms']:.1f} ms · served {'by the API' if backend == 'api' else 'in-process (API offline)'}")
    with st.expander("Raw API response"):
        st.json(res, expanded=False)

with left:
    shown = res["corrected_query"] if res["corrections"] else res["original_query"]
    if res["redirect"]:
        st.subheader("This looks like a customer-service question")
        page = HELP_PAGES.get(res["redirect"], "Help centre")
        st.info(f"**{page}** → `{res['redirect']}`\n\nService questions are sent to the help centre "
                "instead of showing an empty product page.", icon="💬")
        st.stop()
    if res["result_count"] == 0:
        st.subheader(f"No products for “{shown}”")
        st.warning("We don't sell this yet. The search has been logged as **unmet demand** for the "
                   "merchandising team instead of showing unrelated products.", icon="📦")
        st.stop()

    head = f"{res['result_count']} results for “{shown}”"
    st.subheader(head)
    if res["corrections"]:
        st.caption(f"Showing results for **{res['corrected_query']}**. You searched for *{res['original_query']}*.")
    if res["relaxed_constraints"]:
        st.caption("No exact match, so the closest products are shown with the "
                   f"{', '.join(res['relaxed_constraints'])} filter relaxed.")

    per_row = 3
    products = res["products"]
    for i in range(0, len(products), per_row):
        row = st.columns(per_row)
        for col, p in zip(row, products[i:i + per_row]):
            with col.container(border=True, height=225):
                st.markdown(f"**{html.escape(p['title'])}**")
                st.caption(f"{p['brand']} · {p['category']} · {p['color']}")
                st.markdown(f"### ₹{p['price']:,.0f}")
                stock = ":green[In stock]" if p["in_stock"] else ":red[Out of stock]"
                st.markdown(f"{stock} · match {p['relevance']:.2f}")

    with st.expander("Ranking details"):
        df = pd.DataFrame(products)[["title", "price", "in_stock", "relevance", "score"]]
        df.index = range(1, len(df) + 1)
        st.dataframe(df, use_container_width=True,
                     column_config={"relevance": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                    "score": st.column_config.NumberColumn(format="%.3f"),
                                    "price": st.column_config.NumberColumn(format="₹%d")})
        st.caption("score = 0.70 × relevance + 0.15 × in stock + 0.15 × smoothed purchase rate")
