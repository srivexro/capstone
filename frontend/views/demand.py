"""Missed searches: why searches found nothing in the log, what happens to them now, and what shoppers want that
the store doesn't sell."""
import plotly.graph_objects as go
import streamlit as st

from common import (C_NEW, EXAMPLE_QUERIES, OUTCOME_COLORS, chart, detailed, example_cards, load_csv, note, page_header,
                    section)

# outcome names as evaluation/log_insights.py writes them -> display names (and colours) shared with other pages
OUTCOMES = {"answered with relevant products": "Relevant products",
            "sent to the help centre": "Sent to the help centre",
            "honest 'not sold here'": "Honest 'not sold here'",
            "unrelated products shown": "Unrelated products shown",
            "still empty (we sell it)": "Empty, though we sell it"}
HONEST = "Honest 'not sold here'"

log = load_csv("zero_result_recovery_log.csv").fillna("")
log["result"] = log.outcome.map(OUTCOMES).fillna(log.outcome)
total = int(log.frequency.sum())
share = log.groupby("result").frequency.sum() / total

page_header("Searches that found nothing",
            f"With the old search, **{total:,}** searches in the log ended on an empty page. We ran each one through "
            "the new search to see why it failed, what happens to it now, and what shoppers want that the store "
            "doesn't sell.",
            badge="Simulated shoppers · real catalog", badge_color="orange", badge_icon=":material/science:",
            detail_adds="what the new search does with each kind of failed search, the numbers behind the "
                        "chart, where help questions are sent, and the full lists of fixed and still-failing "
                        "searches")

c = st.columns(4)
c[0].metric("Searches that found nothing", f"{total:,}", f"{len(log):,} different queries", delta_color="off",
            delta_arrow="off", border=True, help="Zero-result searches with the old search.")
c[1].metric("Now find relevant products", f"{share.get('Relevant products', 0):.0%}", border=True)
c[2].metric("Now go to the help centre", f"{share.get('Sent to the help centre', 0):.0%}", border=True)
c[3].metric("Now told \"not sold here\"", f"{share.get(HONEST, 0):.0%}", border=True,
            help="Unmet demand: products shoppers asked for that the store doesn't stock. These go to the buying team.")

st.write("")
section("Examples", "Real queries from the log that used to find nothing.")
example_cards(log, EXAMPLE_QUERIES[:3])

pivot = log.pivot_table(index="failure_cause", columns="result", values="frequency", aggfunc="sum", fill_value=0)
pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]

if not detailed():
    # Default view: why searches failed, and what shoppers want that the shop doesn't sell. Nothing else.
    st.write("")
    section("Why searches found nothing", "Share of the empty searches, by the reason the old search failed.")
    why = pivot.sum(axis=1) / total
    fig = go.Figure(go.Bar(y=why.index, x=why.values, orientation="h", marker_color=C_NEW,
                           text=[f"{v:.0%}" for v in why.values], textposition="outside",
                           hovertemplate="%{y}: %{x:.1%} of empty searches<extra></extra>"))
    fig.update_layout(xaxis=dict(tickformat=".0%", range=[0, why.max() * 1.18], title="share of empty searches"),
                      yaxis=dict(autorange="reversed"))
    chart(fig, 280, legend=False)
    note(f"Most empty pages came from the way shoppers typed, not from missing products. The new search now finds "
         f"relevant products for **{share.get('Relevant products', 0):.0%}** of these searches.")
    st.write("")
    section("What shoppers want that the shop doesn't sell",
            "The most-searched products the shop doesn't stock. In a live shop this list would go to the buying "
            "team as ideas for new products.")
    unmet = log[log.result == HONEST].sort_values("frequency", ascending=False).head(10)
    st.dataframe(unmet[["query", "frequency"]], hide_index=True, column_config={
        "query": "Shopper searched for",
        "frequency": st.column_config.ProgressColumn("Searches", min_value=0, max_value=int(unmet.frequency.max()),
                                                     format="%d")})
    st.stop()

st.write("")
section("Why searches found nothing, and what happens now",
        "Each bar is one reason the old search failed. The colours show what the new search does with those "
        "searches.")
fig = go.Figure()
for label, color in OUTCOME_COLORS.items():
    if label in pivot.columns:
        fig.add_bar(y=pivot.index, x=pivot[label], name=label, orientation="h",
                    marker=dict(color=color, line=dict(color="white", width=2)),
                    hovertemplate=f"<b>{label}</b><br>%{{y}}: %{{x:,}} searches<extra></extra>")
fig.update_layout(barmode="stack", barcornerradius=0, bargap=0.4, xaxis_title="searches",
                  yaxis=dict(autorange="reversed"))
chart(fig, 330)
bad = share.get("Unrelated products shown", 0) + share.get("Empty, though we sell it", 0)
note(f"**Spelling mistakes** are the largest cause, and almost all are now fixed. **{bad:.1%}** of these searches "
     "still end badly: mostly typos that are themselves real English words, and unsold products that share a "
     "word with something the store sells. The \"Still failing\" tab lists them.")

st.write("")
section("The chart in numbers", "Searches by why they failed (rows) and what the new search does now (columns).")
table = pivot[[c for c in OUTCOME_COLORS if c in pivot.columns]].copy()
table["Total"] = table.sum(axis=1)
table["Share of empty searches"] = table["Total"] / total
st.dataframe(table, column_config={
    **{c: st.column_config.NumberColumn(c, format="%,d") for c in table.columns[:-1]},
    "Share of empty searches": st.column_config.NumberColumn(format="percent")})
help_pages = (log[log.redirect != ""].groupby("redirect").frequency.sum().sort_values(ascending=False)
              .rename("Searches").rename_axis("Help page").reset_index())
if len(help_pages):
    section("Where help questions are sent", "The rules match help words (refund, track, return...) to a page.")
    st.dataframe(help_pages, hide_index=True,
                 column_config={"Searches": st.column_config.NumberColumn(format="%,d")})

st.write("")
t1, t2, t3 = st.tabs(["What shoppers want that we don't sell", "Now found", "Still failing"], key="demand_tab")
with t1:
    st.caption("Products shoppers asked for that the store doesn't stock, most searched first. In a live shop this "
               "list would come from the search service's log and go to the buying team as ideas for new products.")
    unmet = log[log.result == HONEST].sort_values("frequency", ascending=False)
    st.dataframe(unmet[["query", "frequency"]], hide_index=True, height=360, column_config={
        "query": "Shopper searched for",
        "frequency": st.column_config.ProgressColumn("Searches", min_value=0, max_value=int(unmet.frequency.max()),
                                                     format="%d")})
with t2:
    st.caption("Queries that used to show nothing and now show relevant products.")
    rec = log[log.result == "Relevant products"].sort_values("frequency", ascending=False)
    st.dataframe(rec[["query", "corrected_query", "failure_cause", "top_result", "frequency"]], hide_index=True,
                 height=360, column_config={"query": "Shopper typed", "corrected_query": "Read as",
                                            "failure_cause": "Why it failed before", "top_result": "Top result now",
                                            "frequency": st.column_config.NumberColumn("Searches", format="%d")})
with t3:
    st.caption("Searches the new search still gets wrong. These are the next things to fix.")
    still = log[log.result.isin(["Unrelated products shown", "Empty, though we sell it"])]
    st.dataframe(still.sort_values("frequency", ascending=False)
                 [["query", "corrected_query", "result", "top_result", "frequency"]], hide_index=True, height=360,
                 column_config={"query": "Shopper typed", "corrected_query": "Read as", "result": "What happens now",
                                "top_result": "Top result now",
                                "frequency": st.column_config.NumberColumn("Searches", format="%d")})
