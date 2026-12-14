"""Start page: the problem, what was built and the result, in plain words, with links to the detail pages."""
import streamlit as st

from common import FULL, LEGACY, example_cards, load_csv, page_header, section

sim = load_csv("business_kpi_simulation.csv").set_index("system")
old, new = sim.loc[LEGACY], sim.loc[FULL]
roi = load_csv("roi_scenarios.csv").set_index("scenario")
kpi = load_csv("log_kpis.csv").set_index("kpi")["value"]
log = load_csv("zero_result_recovery_log.csv").fillna("")
useful_old = 100 - old.zero_result_answerable_pct - old.irrelevant_results_shown_pct - old.zero_result_honest_pct \
    - old.help_questions_routed_pct
useful_new = 100 - new.zero_result_answerable_pct - new.irrelevant_results_shown_pct - new.zero_result_honest_pct \
    - new.help_questions_routed_pct
empty = float(kpi["zero_result_rate_pct"])

page_header("Smarter search for an online store",
            "Shoppers make typos, type words together and use everyday words. A basic shop search then shows an "
            "empty page and the sale is lost. This project builds a search that understands those queries and "
            "estimates what that is worth.",
            badge="Start here", badge_color="blue", badge_icon=":material/flag:", show_detail_switch=False)

st.markdown(
    '<div class="story">'
    f'<div><span class="h">The problem</span>With the old search, about <b>1 in {round(100 / empty)}</b> searches showed an empty '
    'page, often for products the shop does sell. Most of those shoppers left without buying.</div>'
    '<div><span class="h">What we built</span>A search that fixes spelling, splits words typed together, understands everyday '
    'words and price limits, sends service questions to the help centre, and says so plainly when the shop '
    "doesn't sell something.</div>"
    '<div><span class="h">The result</span>On the same 50,000 searches, the new search finds useful products far more often. '
    'Simulated sales rise, and the system would pay for itself within weeks even if only a small part of that '
    'gain held up in real life.</div></div>', unsafe_allow_html=True)

payback = roi.loc["Base", "payback_months"]
st.markdown(
    '<div class="hero">'
    f'<div><div class="n">{useful_old:.0f}% <small>→</small> {useful_new:.0f}%</div>'
    '<div class="l">of searches show useful products</div></div>'
    f'<div><div class="n">{old.conversion_rate_pct:.1f} <small>→</small> {new.conversion_rate_pct:.1f}</div>'
    '<div class="l">purchases per 100 searches (simulated)</div></div>'
    f'<div><div class="n">{payback * 30:.0f} <small>days</small></div>'
    '<div class="l">to pay back the build cost, assuming only a quarter of the simulated gain is real</div></div>'
    '</div>', unsafe_allow_html=True)

section("Searches that used to find nothing", "Real queries from the search log, before and after.")
example_cards(log)

section("Where to look next")
c = st.columns(5)
pages = [("views/search.py", "Try it", ":material/search:", "Type a query and compare the old and new search."),
         ("views/business.py", "Money", ":material/payments:", "Extra sales, payback and the main risks."),
         ("views/evaluation.py", "Quality", ":material/target:", "How often the right products come first."),
         ("views/demand.py", "Missed searches", ":material/search_off:", "Why searches failed and what shoppers "
                                                                          "want that the shop doesn't sell."),
         ("views/system.py", "Under the hood", ":material/dns:", "Speed, live status and how it is built.")]
for col, (path, label, icon, text) in zip(c, pages):
    with col.container(border=True, height="stretch"):
        st.page_link(path, label=label, icon=icon)
        st.caption(text)

st.caption("Product data is real (16,000 Amazon US listings from 2023). Shopper searches and clicks are simulated, "
           "so sales figures are estimates rather than measured results.")
