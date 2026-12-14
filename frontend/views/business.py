"""Money: what happens to 100 searches before and after, a payback calculator, the team's scenarios and risks,
and the old search's starting point."""
import plotly.graph_objects as go
import streamlit as st

from common import (C_NEW, FULL, LEGACY, OUTCOME_COLORS, C_GOOD as GOOD, C_BAD as BAD, chart, detailed, dot_grid, color_key, trend,
                    load_csv, note, page_header, section, usd)
from evaluation import business

page_header("Does better search make money?",
            "We replayed 50,000 shopper searches through the old and the new search, then estimated how many more "
            "people would buy and how quickly the system pays for itself.",
            badge="Estimate from simulated shoppers", badge_color="orange", badge_icon=":material/science:",
            detail_adds="the payback calculator, the exact outcome shares, the scenario table with ROI and NPV, "
                        "the risk chart and the old search's funnel")

sim = load_csv("business_kpi_simulation.csv").set_index("system")
old, new = sim.loc[LEGACY], sim.loc[FULL]


def change(new_v, old_v, unit="%"):
    """'up from 9.6%': the arrow and colour show the direction."""
    return f"{'up' if new_v >= old_v else 'down'} from {old_v:.1f}{unit}"


# ----------------------------------------------------------------------------- headline figures
c = st.columns(4 if detailed() else 3)
c[0].metric("Searches that end in a purchase", f"{new.conversion_rate_pct:.1f}%",
            change(new.conversion_rate_pct, old.conversion_rate_pct), border=True,
            **trend(new.conversion_rate_pct, old.conversion_rate_pct),
            help="Conversion rate: the share of searches that end in a purchase.")
c[1].metric("Searches where the shopper clicks", f"{new.ctr_pct:.1f}%", change(new.ctr_pct, old.ctr_pct),
            border=True, **trend(new.ctr_pct, old.ctr_pct), help="Click-through rate (CTR): searches with at least one product click.")
if detailed():
    c[3].metric("Shoppers who leave straight away", f"{new.bounce_rate_pct:.1f}%",
                change(new.bounce_rate_pct, old.bounce_rate_pct), border=True,
                **trend(new.bounce_rate_pct, old.bounce_rate_pct, lower_is_better=True),
                help="Bounce rate: searches where the shopper leaves without clicking anything.")
c[2].metric("Empty pages for things we sell", f"{new.zero_result_answerable_pct:.1f}%",
            change(new.zero_result_answerable_pct, old.zero_result_answerable_pct), border=True,
            **trend(new.zero_result_answerable_pct, old.zero_result_answerable_pct, lower_is_better=True), help="Zero-result searches for products the store does sell.")

st.write("")
if detailed():
    tab_out, tab_roi, tab_scen, tab_log = st.tabs(["What happens to 100 searches", "Payback calculator",
                                                   "Scenarios and risks", "Before: the old search"], key="biz_tab")
else:
    # Default view: two questions, one after the other, and no tabs.
    tab_out, tab_scen = st.container(), st.container()
    tab_roi = tab_log = None

# ----------------------------------------------------------------------------- outcomes
ROWS = [("Relevant products", None), ("Empty, though we sell it", "zero_result_answerable_pct"),
        ("Unrelated products shown", "irrelevant_results_shown_pct"),
        ("Honest 'not sold here'", "zero_result_honest_pct"), ("Sent to the help centre", "help_questions_routed_pct")]


def shares(s):
    rest = {label: float(s[col]) for label, col in ROWS[1:]}
    return {"Relevant products": 100 - sum(rest.values()), **rest}


with tab_out:
    section("What happens to 100 searches",
            "Each square is one search. The colour shows what the shopper saw. Hover a square for the count.")
    color_key({k: OUTCOME_COLORS[k] for k, _ in ROWS})
    g1, g2 = st.columns(2, gap="large")
    with g1:
        dot_grid(shares(old), OUTCOME_COLORS, "Old search")
    with g2:
        dot_grid(shares(new), OUTCOME_COLORS, "New search")
    so, sn = shares(old), shares(new)
    note(f"Out of every 100 searches, the new search shows useful products for **{sn['Relevant products']:.0f}** "
         f"(old: {so['Relevant products']:.0f}). Empty pages for products the store sells drop from "
         f"{so['Empty, though we sell it']:.0f} to {sn['Empty, though we sell it']:.0f}. Service questions now go to "
         "the help centre, and requests for products the store doesn't sell get a plain \"not sold here\" instead of "
         "unrelated products.")
    if detailed():
        fig = go.Figure()
        for label, _ in ROWS:
            vals = [so[label], sn[label]]
            fig.add_bar(y=["Old keyword search", "New pipeline"], x=vals, name=label, orientation="h",
                        marker=dict(color=OUTCOME_COLORS[label], line=dict(color="white", width=2)),
                        text=[f"{v:.1f}%" if v >= 4 else "" for v in vals], textposition="inside",
                        insidetextanchor="middle", textfont=dict(color="white"),
                        hovertemplate=f"<b>{label}</b><br>%{{y}}: %{{x:.1f}}%<extra></extra>")
        fig.update_layout(barmode="stack", barcornerradius=0, bargap=0.45,
                          xaxis=dict(range=[0, 100], ticksuffix="%", title="share of logged searches"),
                          yaxis=dict(autorange="reversed"))
        section("Exact shares", "The same data as percentages, each result page graded by the automatic judge.")
        chart(fig, 250)

# ----------------------------------------------------------------------------- payback calculator
assm = load_csv("roi_assumptions.csv").set_index("assumption")["value"]
aov_default = float(assm.filter(like="average_order_value").iloc[0])
lift_offline = float(assm["simulated_conversion_lift_pp"])

def payback_calculator():
    section("How fast does it pay for itself?",
            "Change the numbers on the left; the results update. The starting values are the team's Base case.")
    inp, out = st.columns([1, 1.55], gap="large")
    with inp, st.container(border=True):
        st.markdown("**Your numbers**")
        searches = st.number_input("Searches per month", 100_000, 50_000_000, int(assm["monthly_searches"]),
                                   100_000, format="%d")
        aov = st.number_input("Average order ($)", 5.0, 500.0, aov_default, 1.0,
                              help="Starting value: the median price of products bought in the click log.")
        b1, b2 = st.columns(2)
        build = b1.number_input("Cost to build ($)", 0, 1_000_000, int(assm["build_cost_usd"]), 5_000)
        run = b2.number_input("Cost to run per month ($)", 0, 100_000, int(assm["monthly_run_cost_usd"]), 500)
        realisation = st.slider("How much of the simulated gain is real?", 0.01, 1.0,
                                float(assm["Base: realisation"]), 0.01, format="%.2f",
                                help=f"The simulation raises purchases by {lift_offline:.2f} points per 100 searches. "
                                     "Real tests usually show less than simulations, so the team assumes 10%, 25% "
                                     "or 50% of it holds up (0.10, 0.25, 0.50).")
        margin = st.slider("Profit on each extra $1 of sales", 0.02, 0.40,
                           float(assm["Base: contribution_margin"]), 0.01, format="%.2f",
                           help="Contribution margin: what is left of each sales dollar after the cost of the goods.")

    a = dict(business.ASSUMPTIONS, monthly_searches=searches, build_cost_usd=build, monthly_run_cost_usd=run)
    custom = business.roi_table(lift_offline / 100, aov, a, {"Your scenario": {
        "realisation": realisation, "contribution_margin": margin}}).iloc[0]
    be = business.break_even_lift(aov, margin, 12, a)
    realised = lift_offline * realisation
    net = custom.net_benefit_usd_per_month
    pays = net > 0 and custom.payback_months != float("inf")
    first_year_cost = build + 12 * run
    per_dollar = 12 * custom.incremental_contribution_usd_per_month / first_year_cost if first_year_cost else 0

    with out:
        m = st.columns(3)
        m[0].metric("Extra orders per month", f"{custom.incremental_orders_per_month:,.0f}", border=True)
        m[1].metric("Extra profit per month", usd(net), border=True, help="After the running cost.")
        m[2].metric("Pays for itself in",
                    (f"{custom.payback_months * 30:.0f} days" if custom.payback_months < 2
                     else f"{custom.payback_months:.1f} months") if pays else "never", border=True)
        st.markdown(f"**Every $1 spent in the first year brings back ${per_dollar:,.2f} in profit.**"
                    if first_year_cost else "**No costs entered.**")
        months = list(range(0, 13))
        cum = [-build + net * mo for mo in months]
        g = go.Figure(go.Bar(x=months, y=cum, marker_color=[BAD if v < 0 else GOOD for v in cum],
                             hovertemplate="Month %{x}: %{y:$,.0f} in total<extra></extra>"))
        if pays and custom.payback_months <= 12:
            g.add_vline(x=custom.payback_months, line_dash="dot", line_color="#5f6368",
                        annotation_text="break-even", annotation_position="top")
        g.update_layout(xaxis=dict(title="months after launch", dtick=1),
                        yaxis=dict(title="money in or out so far", tickprefix="$", tickformat="~s"))
        chart(g, 260, legend=False)
        st.caption("Red: still paying off the build cost. Green: the system has earned back what it cost.")

    if be <= 0:
        note(f"With no build or running cost, any rise in purchases is profit from the first month. Your numbers "
             f"assume **{realised:.2f} points** per 100 searches.")
    elif realised >= be:
        note(f"Your numbers assume purchases rise by **{realised:.2f} points** per 100 searches ({realisation:.0%} of "
             f"the simulated {lift_offline:.2f}). Covering every cost within a year needs only **{be:.3f} points**, "
             f"so the case holds even if the real gain is {realised / be:.0f} times smaller.")
    else:
        note(f"Your numbers assume purchases rise by **{realised:.3f} points** per 100 searches. Covering every cost "
             f"within a year needs **{be:.3f} points**, so the system would not pay back in 12 months.", kind="warn")


if tab_roi is not None:
    with tab_roi:
        payback_calculator()

DRIVERS = {"realisation": "share of the gain that is real", "monthly_searches": "searches per month",
           "delta_conversion": "simulated rise in purchases", "contribution_margin": "profit per $1 of sales",
           "aov_usd": "average order", "monthly_run_cost_usd": "cost to run per month",
           "build_cost_usd": "cost to build"}

# ----------------------------------------------------------------------------- scenarios
with tab_scen:
    roi = load_csv("roi_scenarios.csv")
    section("How quickly it pays for itself: three cases",
            "Each case assumes only part of the simulated gain is real: 10%, 25% or 50%.")
    cards = st.columns(3)
    names = {"Conservative": "Cautious", "Base": "Middle (Base)", "Optimistic": "Hopeful"}
    for col, (_, r) in zip(cards, roi.iterrows()):
        with col.container(border=True):
            st.markdown(f"**{names.get(r.scenario, r.scenario)}** · {r.realisation_of_offline_lift:.0%} of the gain "
                        f"is real, {r.contribution_margin:.0%} profit per $1")
            st.metric("Extra profit per month", usd(r.net_benefit_usd_per_month))
            pb = r.payback_months
            st.caption(f"Pays back in {pb * 30:.0f} days" if pb < 2 else f"Pays back in {pb:.1f} months")
    rel_lift = 100 * (new.conversion_rate_pct / old.conversion_rate_pct - 1)
    be_base = business.break_even_lift(aov_default, float(assm["Base: contribution_margin"]), 12, business.ASSUMPTIONS)
    note(f"The simulation raises sales by **{rel_lift:.0f}%**, more than the 15% of sales the problem statement says "
         "poor search loses. We therefore assume most of that gain would not appear in a real test, and we base the "
         f"business case on the break-even point: the system covers every cost within a year if purchases rise by "
         f"just **{be_base:.3f} points** per 100 searches, against {lift_offline:.2f} in the simulation.")

    if detailed():
        show = roi[["scenario", "realisation_of_offline_lift", "contribution_margin", "incremental_orders_per_month",
                    "net_benefit_usd_per_month", "payback_months", "roi_12_months_pct", "npv_36m_usd"]]
        st.dataframe(show, hide_index=True, column_config={
            "scenario": "Scenario",
            "realisation_of_offline_lift": st.column_config.NumberColumn("Lift realised", format="percent"),
            "contribution_margin": st.column_config.NumberColumn("Margin", format="percent"),
            "incremental_orders_per_month": st.column_config.NumberColumn("Extra orders / month", format="%,d"),
            "net_benefit_usd_per_month": st.column_config.NumberColumn("Net benefit / month", format="$%,d"),
            "payback_months": st.column_config.NumberColumn("Payback (months)", format="%.2f"),
            "roi_12_months_pct": st.column_config.NumberColumn("12-month ROI", format="%,.0f%%"),
            "npv_36m_usd": st.column_config.NumberColumn("NPV, 36 months", format="$%,d")})

if detailed():
    with tab_scen:
        st.write("")
        sens = load_csv("roi_sensitivity.csv")
        base_roi = float(roi.loc[roi.scenario == "Base", "roi_12_months_pct"].iloc[0])
        section("Which guess matters most?",
                f"First-year return of the middle case ({base_roi:,.0f}%) when one number is halved (red) or raised by "
                "half (blue). The longest bar is the biggest risk.")
        order = (sens.pivot(index="driver", columns="change", values="roi_12_months_pct")
                 .assign(span=lambda d: (d["+50%"] - d["-50%"]).abs()).sort_values("span").index)
        t = go.Figure()
        for chg, color, name in [("-50%", "#ec4647", "number halved"), ("+50%", C_NEW, "number raised by half")]:
            d = sens[sens.change == chg].set_index("driver").loc[order]
            t.add_bar(y=[DRIVERS.get(i, i.replace("_", " ")) for i in d.index], x=d.roi_12_months_pct - base_roi,
                      base=base_roi, orientation="h", name=name, marker_color=color,
                      hovertemplate="%{y}, " + name + ": return %{x:,.0f}%<extra></extra>")
        t.add_vline(x=base_roi, line_color="#5f6368", line_width=1)
        t.update_layout(barmode="overlay", xaxis=dict(title="first-year return on investment", ticksuffix="%"))
        chart(t, 300)
        note("The five sales numbers all move the return by the same amount, because the extra profit is all of them "
             "multiplied together: halving any one halves the profit. The two costs matter much less. A real test should "
             "therefore focus on measuring how much of the gain is real.")

# ----------------------------------------------------------------------------- baseline log
def old_search_funnel():
    kpi = load_csv("log_kpis.csv").set_index("kpi")["value"]
    funnel = load_csv("search_funnel.csv")
    section("Where the old search lost shoppers",
            f"Simulated search log, {kpi['first_day']} to {kpi['last_day']}, with the old keyword search in place.")
    b = st.columns(4)
    b[0].metric("Searches", f"{int(float(kpi['searches'])):,}", border=True)
    b[1].metric("Shopping visits", f"{int(float(kpi['sessions'])):,}", border=True, help="Sessions.")
    b[2].metric("Searches with an empty page", f"{float(kpi['zero_result_rate_pct']):.1f}%", border=True,
                help="Zero-result rate.")
    b[3].metric("Searches that end in a purchase", f"{float(kpi['conversion_rate_pct']):.1f}%", border=True,
                help="Conversion rate.")
    top = funnel["count"].iloc[0]
    f = go.Figure(go.Bar(y=funnel.stage, x=funnel["count"], orientation="h",
                         marker_color=["#84b9f3", "#519ced", "#2370cd", "#0f4a96"],
                         text=[f"{v:,}  ({v / top:.0%})" for v in funnel["count"]], textposition="outside",
                         hovertemplate="%{y}: %{x:,}<extra></extra>"))
    f.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, top * 1.25], title="searches"))
    chart(f, 240, legend=False)
    note(f"**{100 - 100 * funnel['count'].iloc[1] / top:.0f}%** of searches showed no results at all, and "
         f"{100 * funnel['count'].iloc[3] / top:.1f}% ended in a purchase. The new search is built to answer most of "
         "those empty searches.")


if tab_log is not None:
    with tab_log:
        old_search_funnel()
