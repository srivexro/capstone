"""Zero-result insights: why searches failed in the log and what happens to them now."""
import plotly.graph_objects as go
import streamlit as st

from common import C_BAD, C_GOOD, load_csv, style_fig

st.title("Zero results & unmet demand")
st.caption("Every query that returned nothing in the search log, replayed through the new pipeline "
           "(SIMULATED log, real catalog; `evaluation/log_insights.py`).")

log = load_csv("zero_result_recovery_log.csv").fillna("")
total = log.frequency.sum()
by_outcome = log.groupby("outcome").frequency.sum()
HONEST = "honest 'not sold here'"
OUTCOMES = {"answered with relevant products": C_GOOD, "sent to the help centre": "#6e40c9",
            "honest 'not sold here'": "#8b949e", "unrelated products shown": "#e3a008",
            "still empty (we sell it)": C_BAD}

c = st.columns(4)
c[0].metric("Zero-result searches in the log", f"{total:,}", f"{len(log):,} distinct queries", delta_color="off")
c[1].metric("Now answered with relevant products", f"{by_outcome.get('answered with relevant products', 0) / total:.0%}")
c[2].metric("Now sent to the help centre", f"{by_outcome.get('sent to the help centre', 0) / total:.0%}")
c[3].metric("Unmet demand for merchandising", f"{by_outcome.get(HONEST, 0) / total:.0%}")

pivot = log.pivot_table(index="failure_cause", columns="outcome", values="frequency", aggfunc="sum", fill_value=0)
pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]
fig = go.Figure()
for outcome, color in OUTCOMES.items():
    if outcome in pivot.columns:
        fig.add_bar(y=pivot.index, x=pivot[outcome], name=outcome, orientation="h", marker_color=color)
fig.update_layout(barmode="stack", xaxis_title="searches", title="Why searches failed, and what happens now")
st.plotly_chart(style_fig(fig, 340), use_container_width=True)
bad = by_outcome.get("unrelated products shown", 0) + by_outcome.get("still empty (we sell it)", 0)
st.caption(f"{bad / total:.1%} still end badly: mostly typos that happen to be real English words "
           "(\"wath\" is read as \"with\"), and unsold products that share a word with something we do sell "
           "(\"paint brush set\" shows cake-decorating brushes).")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Unmet demand report", divider="gray")
    st.caption("Products shoppers asked for that the catalog doesn't have, by search volume. In production "
               "this comes from the API's `out_of_catalog_query` log and goes to the buying team.")
    unmet = log[log.outcome == HONEST].sort_values("frequency", ascending=False)
    st.dataframe(unmet[["query", "frequency"]], hide_index=True, use_container_width=True,
                 column_config={"frequency": st.column_config.ProgressColumn(
                     "searches", min_value=0, max_value=int(unmet.frequency.max()), format="%d")})
with right:
    st.subheader("Recovered searches", divider="gray")
    st.caption("Queries that used to show nothing and now show relevant products.")
    rec = log[log.outcome == "answered with relevant products"].sort_values("frequency", ascending=False)
    st.dataframe(rec[["query", "corrected_query", "top_result", "frequency"]], hide_index=True,
                 use_container_width=True)

with st.expander("Searches that still end badly"):
    st.dataframe(log[log.outcome.isin(["unrelated products shown", "still empty (we sell it)"])]
                 [["query", "failure_cause", "corrected_query", "outcome", "top_result", "frequency"]],
                 hide_index=True, use_container_width=True)
