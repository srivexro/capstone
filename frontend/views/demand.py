"""Zero-result insights: where failed searches come from and what happens to them now."""
import plotly.graph_objects as go
import streamlit as st

from common import C_GOOD, load_csv, style_fig

st.title("Zero-result & unmet demand")
st.caption("Every query that returned nothing in the historical log, replayed through the new pipeline (SIMULATED).")

log = load_csv("zero_result_recovery_log.csv")
total = log.frequency.sum()
by_outcome = log.groupby("outcome").frequency.sum()

c = st.columns(4)
c[0].metric("Zero-result searches in the log", f"{total:,}")
c[1].metric("Now answered with products", f"{by_outcome.get('answered with products', 0) / total:.0%}")
c[2].metric("Now sent to the help centre", f"{by_outcome.get('redirected to help', 0) / total:.0%}")
c[3].metric("Unmet demand for merchandising", f"{by_outcome.get('honest out-of-catalog', 0) / total:.0%}")

cause_names = {"likely_typo_or_vocab_gap": "Typo / vocabulary gap", "non_product_service_query": "Help question",
               "out_of_catalog_demand": "Product not sold", "other_zero_result": "Other"}
colors = {"answered with products": C_GOOD, "redirected to help": "#6e40c9", "honest out-of-catalog": "#8b949e"}
pivot = log.pivot_table(index="failure_cause", columns="outcome", values="frequency", aggfunc="sum", fill_value=0)
pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]
fig = go.Figure()
for outcome in [o for o in colors if o in pivot.columns]:
    fig.add_bar(y=[cause_names.get(i, i) for i in pivot.index], x=pivot[outcome], name=outcome, orientation="h",
                marker_color=colors[outcome])
fig.update_layout(barmode="stack", xaxis_title="searches", title="Why searches failed, and what happens now")
st.plotly_chart(style_fig(fig, 320), use_container_width=True)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Unmet demand report", divider="gray")
    st.caption("Products shoppers asked for that the catalog doesn't have, by search volume. "
               "In production this comes from the API's `out_of_catalog_query` log.")
    unmet = log[log.outcome == "honest out-of-catalog"].sort_values("frequency", ascending=False)
    st.dataframe(unmet[["query", "frequency"]], hide_index=True, use_container_width=True,
                 column_config={"frequency": st.column_config.ProgressColumn(
                     "searches", min_value=0, max_value=int(log.frequency.max()), format="%d")})
with right:
    st.subheader("Recovered searches", divider="gray")
    st.caption("Queries that used to show nothing and now show products.")
    rec = log[log.outcome == "answered with products"].sort_values("frequency", ascending=False)
    st.dataframe(rec[["query", "corrected_query", "top_result", "frequency"]], hide_index=True,
                 use_container_width=True)

with st.expander("Check the 'product not sold' answers that now return products"):
    st.caption("A simple rule in Phase 3 tagged these as out-of-catalog. Some are really glued words "
               "(\"nikemen\"), so answering them is right. Others are answered by relaxing a filter "
               "(\"macbook m5\" shows another brand's laptop), which merchandising may still want to see.")
    odd = log[(log.failure_cause == "out_of_catalog_demand") & (log.outcome == "answered with products")]
    st.dataframe(odd[["query", "corrected_query", "top_result", "frequency"]], hide_index=True,
                 use_container_width=True)
