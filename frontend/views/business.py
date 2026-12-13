"""Business impact: baseline KPIs, simulated before/after KPIs, interactive ROI model."""
import plotly.graph_objects as go
import streamlit as st

from common import C_BAD, C_GOOD, C_LEGACY, C_NEW, FULL, LEGACY, inr, load_csv, style_fig
from evaluation import business

st.title("Business impact")
st.caption("SIMULATED: synthetic data, offline replay of historical searches through a calibrated click model. "
           "These are not live A/B-test results.")

kpi = load_csv("powerbi_kpi_summary.csv").set_index("KPI")["Value"]
sim = load_csv("business_kpi_simulation.csv").set_index("system")
old, new = sim.loc[LEGACY], sim.loc[FULL]

# ----------------------------------------------------------------------------- headline KPIs
st.subheader("Shopper outcomes per search", divider="gray")
c = st.columns(4)
c[0].metric("Conversion", f"{new.conversion_rate_pct:.2f}%",
            f"{new.conversion_rate_pct - old.conversion_rate_pct:+.2f} pp vs {old.conversion_rate_pct:.2f}%")
c[1].metric("Click-through", f"{new.ctr_pct:.1f}%", f"{new.ctr_pct - old.ctr_pct:+.1f} pp vs {old.ctr_pct:.1f}%")
c[2].metric("Bounce", f"{new.bounce_rate_pct:.1f}%", f"{new.bounce_rate_pct - old.bounce_rate_pct:+.1f} pp",
            delta_color="inverse")
c[3].metric("Answerable searches left empty", f"{new.zero_result_answerable_pct:.2f}%",
            f"{new.zero_result_answerable_pct - old.zero_result_answerable_pct:+.2f} pp", delta_color="inverse")

# what happens to each search
cats = [("Answered, relevant", None), ("Empty, but we sell it", "zero_result_answerable_pct"),
        ("Irrelevant products shown", "irrelevant_results_shown_pct"),
        ("Honest 'not sold here'", "zero_result_honest_pct"), ("Sent to help centre", "service_queries_routed_pct")]
colors = [C_GOOD, C_BAD, "#e3a008", "#8b949e", "#6e40c9"]
fig = go.Figure()
for (label, col), color in zip(cats, colors):
    if col is None:
        vals = [100 - sum(s[c_] for _, c_ in cats[1:]) for s in (old, new)]
    else:
        vals = [old[col], new[col]]
    fig.add_bar(y=["Legacy search", "New pipeline"], x=vals, name=label, orientation="h", marker_color=color,
                text=[f"{v:.1f}%" if v >= 3 else "" for v in vals], textposition="inside",
                insidetextanchor="middle", textangle=0)
fig.update_layout(barmode="stack", xaxis=dict(title="% of historical searches", range=[0, 100]),
                  title="What each search ends in")
st.plotly_chart(style_fig(fig, 280), use_container_width=True)
st.caption("The total number of empty pages goes *up* on purpose: help questions now go to the help centre, and "
           "requests for products the store doesn't sell get an honest answer instead of unrelated products.")

with st.expander("Baseline (historical log, Phase 3)"):
    b = st.columns(4)
    b[0].metric("Searches analysed", f"{kpi['Total Searches (cleaned)']:,.0f}")
    b[1].metric("Zero-result rate", f"{kpi['Zero-Result Rate (%)']:.2f}%")
    funnel = load_csv("powerbi_search_funnel.csv")
    b[2].metric("Searches with a click", f"{funnel.loc[funnel.stage == 'Clicked', 'count'].iloc[0]:,}")
    b[3].metric("Searches with a purchase", f"{funnel['count'].iloc[-1]:,}")
    f = go.Figure(go.Funnel(y=funnel.stage, x=funnel["count"], marker_color=C_LEGACY,
                            textinfo="value+percent initial"))
    st.plotly_chart(style_fig(f, 280), use_container_width=True)

# ----------------------------------------------------------------------------- ROI calculator
st.subheader("Return on investment", divider="gray")
assm = load_csv("roi_assumptions.csv").set_index("assumption")["value"]
aov_default = int(assm.filter(like="average_order_value").iloc[0])
lift_offline = float(assm["simulated_conversion_lift_pp"])

with st.container(border=True):
    st.markdown("**Assumptions**: change them to test the business case")
    a1, a2, a3, a4 = st.columns(4)
    searches = a1.number_input("Searches per month", 100_000, 50_000_000, int(assm["monthly_searches"]), 100_000)
    aov = a2.number_input("Average order value (₹)", 200, 50_000, aov_default, 100)
    build = a3.number_input("Build cost (₹)", 0, 50_000_000, int(assm["build_cost_inr"]), 100_000)
    run = a4.number_input("Run cost per month (₹)", 0, 5_000_000, int(assm["monthly_run_cost_inr"]), 10_000)
    s1, s2 = st.columns(2)
    realisation = s1.slider("Share of the simulated lift that survives a live test", 0.01, 1.0, 0.25, 0.01,
                            help=f"Simulated lift: +{lift_offline:.2f} pp conversion per search. "
                                 "Offline simulations usually overstate live results.")
    margin = s2.slider("Contribution margin on incremental sales", 0.02, 0.40, 0.12, 0.01)

a = dict(business.ASSUMPTIONS, monthly_searches=searches, build_cost_inr=build, monthly_run_cost_inr=run)
custom = business.roi_table(lift_offline / 100, aov, a, {"Your scenario": {"realisation": realisation,
                                                                           "contribution_margin": margin}}).iloc[0]
be = business.break_even_lift(aov, margin, 12, a)

m = st.columns(4)
m[0].metric("Extra orders / month", f"{custom.incremental_orders_per_month:,.0f}")
m[1].metric("Net benefit / month", inr(custom.net_benefit_inr_per_month))
m[2].metric("Payback", "never" if custom.payback_months == float("inf") or custom.net_benefit_inr_per_month <= 0
            else f"{custom.payback_months:.1f} months")
m[3].metric("12-month ROI", f"{custom.roi_12_months_pct:,.0f}%")

realised = lift_offline * realisation
ok = realised >= be
st.markdown(
    f"**Break-even test.** To recover all costs within 12 months the live conversion lift must be at least "
    f"**{be:.3f} pp**. Your scenario assumes **{realised:.2f} pp** "
    f"({realisation:.0%} of the simulated +{lift_offline:.2f} pp): "
    + (f":green[clears the bar by {realised / be:.0f}×]." if ok else ":red[below the bar].")
)

gauge = go.Figure()
gauge.add_bar(x=[be], y=["Needed to break even"], orientation="h", marker_color=C_LEGACY, text=[f"{be:.3f} pp"],
              textposition="outside")
gauge.add_bar(x=[realised], y=["Your scenario"], orientation="h", marker_color=C_NEW if ok else C_BAD,
              text=[f"{realised:.2f} pp"], textposition="outside")
gauge.add_bar(x=[lift_offline], y=["Simulated (offline)"], orientation="h", marker_color="#c9d1d9",
              text=[f"{lift_offline:.2f} pp"], textposition="outside")
gauge.update_layout(showlegend=False, xaxis_title="conversion lift, percentage points of searches",
                    xaxis_range=[0, 1.2 * max(be, realised, lift_offline)])
st.plotly_chart(style_fig(gauge, 220), use_container_width=True)

with st.expander("Reference scenarios and sensitivity (from `evaluation/run_evaluation.py`)"):
    roi = load_csv("roi_scenarios.csv")
    show = roi[["scenario", "realisation_of_offline_lift", "contribution_margin", "incremental_orders_per_month",
                "net_benefit_inr_per_month", "payback_months", "break_even_lift_pp_12m", "roi_12_months_pct"]]
    st.dataframe(show, hide_index=True, use_container_width=True,
                 column_config={"realisation_of_offline_lift": st.column_config.NumberColumn(format="percent"),
                                "contribution_margin": st.column_config.NumberColumn(format="percent"),
                                "net_benefit_inr_per_month": st.column_config.NumberColumn(format="₹%d")})
    sens = load_csv("roi_sensitivity.csv")
    base_roi = float(roi.loc[roi.scenario == "Base", "roi_12_months_pct"].iloc[0])
    t = go.Figure()
    for change, color in [("-50%", C_BAD), ("+50%", C_GOOD)]:
        d = sens[sens.change == change]
        t.add_bar(y=d.driver.str.replace("_", " "), x=d.roi_12_months_pct - base_roi, base=base_roi,
                  orientation="h", name=f"driver {change}", marker_color=color)
    t.add_vline(x=base_roi, line_color="#57606a", annotation_text=f"base {base_roi:.0f}%")
    t.update_layout(barmode="overlay", title="12-month ROI when one driver moves ±50% (base scenario)",
                    xaxis_title="12-month ROI, %")
    st.plotly_chart(style_fig(t, 330), use_container_width=True)
