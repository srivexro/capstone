"""Search quality: old vs new search on the held-out test split, by query type, component by component,
embedding model choice, relevance-gate tuning, and the independent AI label check."""
import plotly.graph_objects as go
import streamlit as st

from common import C_ALT, C_LEGACY, C_NEW, FULL, LEGACY, TFIDF, chart, detailed, load_csv, trend, note, page_header, section

NO_DENSE = "Full without dense retrieval"
FAMILY = {"type": "product type", "phrase": "longer phrase", "category": "category", "gender_type": "type + gender",
          "color_type": "type + colour", "brand": "brand only", "brand_type": "brand + type",
          "price": "type + price limit", "combo": "several filters", "typo": "typo", "glued": "words stuck together",
          "synonym": "known synonym", "synonym_heldout": "unseen synonym", "out_of_catalog": "not sold here",
          "ooc_heldout": "not sold here (unseen)", "service": "help question", "service_heldout": "help (unseen)"}

summ = load_csv("eval_summary.csv").set_index("system")
old, new = summ.loc[LEGACY], summ.loc[FULL]
sig = load_csv("eval_significance.csv")
nd = sig[(sig.baseline == LEGACY) & (sig.metric == "ndcg_at_10")].iloc[0]
fam = load_csv("eval_by_family.csv")
n_test = int(fam.n_queries.sum())

page_header("Does the new search find the right products?",
            f"We tested both searches on **{n_test} queries** that were kept aside and never used for tuning. An "
            "automatic judge graded every result using catalog facts only, and an AI checked a sample of its grades.",
            badge=f"Test queries · {n_test}", badge_color="violet", badge_icon=":material/fact_check:",
            detail_adds="results for each of the 17 kinds of query, what each part of the search adds, the "
                        "embedding model and relevance-gate tests, and the full check of the automatic judge")


def pts(new_v, old_v, unit=""):
    return f"{'up' if new_v >= old_v else 'down'} from {old_v:.{2 if unit == '' else 0}f}{unit}"


c = st.columns(5 if detailed() else 3)
c[0].metric("Best products ranked first", f"{new.NDCG_at_10:.2f}", pts(new.NDCG_at_10, old.NDCG_at_10),
            border=True, **trend(new.NDCG_at_10, old.NDCG_at_10), help=f"nDCG@10 on a 0 to 1 scale: 1 means the best matches always sit at the top. 95% "
                              f"interval of the gain: {nd.ci_low:.3f} to {nd.ci_high:.3f}; the chance this gain is "
                              "luck is below 0.1%.")
c[1].metric("Useful results in the top 10", f"{new.Precision_at_10:.0%}",
            pts(100 * new.Precision_at_10, 100 * old.Precision_at_10, "%"), border=True,
            **trend(new.Precision_at_10, old.Precision_at_10),
            help=f"Precision@10. Old search {old.Precision_at_10:.0%}.")
c[2].metric("Empty pages for things we sell", f"{new.Answerable_but_empty_pct:.1f}%",
            f"down from {old.Answerable_but_empty_pct:.1f}%", border=True,
            **trend(new.Answerable_but_empty_pct, old.Answerable_but_empty_pct, lower_is_better=True), help="Queries for products the store sells that got an empty page.")
if detailed():
    c[3].metric("Unsold products answered plainly", f"{new.Out_of_catalog_honest_empty_pct:.0f}%",
              f"up from {old.Out_of_catalog_honest_empty_pct:.0f}%", border=True,
              **trend(new.Out_of_catalog_honest_empty_pct, old.Out_of_catalog_honest_empty_pct),
              help="Queries for products the store doesn't sell that correctly get \"not sold here\" "
                   "instead of unrelated products.")
    c[4].metric("Service questions sent to help", f"{new.Help_questions_routed_pct:.0f}%",
              f"up from {old.Help_questions_routed_pct:.0f}%", border=True,
              **trend(new.Help_questions_routed_pct, old.Help_questions_routed_pct),
              help="\"track my order\", \"return policy\" and similar questions sent to the right help page.")

st.write("")
GROUPS = {"Typos and words typed together": ["typo", "glued"],
          "Everyday words (\"rucksack\")": ["synonym", "synonym_heldout"],
          "Brand, colour, gender or price": ["brand", "brand_type", "color_type", "gender_type", "price", "combo"],
          "Plain product names": ["type", "phrase", "category"]}

if not detailed():
    section("Where the new search helps most",
            "How well each search puts the best products first, from 0 (never) to 1 (always), by kind of query.")
    d = fam[fam.measure == "nDCG@10"]
    rows = []
    for g, fams in GROUPS.items():
        x = d[d.family.isin(fams)]
        w = x.n_queries
        rows.append((g, (x[LEGACY] * w).sum() / w.sum(), (x[FULL] * w).sum() / w.sum()))
    fig = go.Figure()
    for i, (name, color) in enumerate([("Old search", C_LEGACY), ("New search", C_NEW)], start=1):
        fig.add_bar(y=[r[0] for r in rows], x=[r[i] for r in rows], name=name, orientation="h", marker_color=color,
                    text=[f"{r[i]:.2f}" for r in rows], textposition="outside",
                    hovertemplate=f"{name}<br>%{{y}}: %{{x:.2f}}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, xaxis=dict(range=[0, 1.12], title="best products ranked first"),
                      yaxis=dict(autorange="reversed"))
    chart(fig, 300)
    agree = load_csv("label_check_agreement.csv").iloc[0]
    note(f"The new search gains most where shoppers type the way they talk: typos, words typed together and everyday "
         f"words. For products the store doesn't sell, it now says so plainly ({new.Out_of_catalog_honest_empty_pct:.0f}% "
         f"of the time, old search {old.Out_of_catalog_honest_empty_pct:.0f}%), and it sends "
         f"{new.Help_questions_routed_pct:.0f}% of service questions to the right help page.")
    note(f"**How the results were judged.** A program graded every result against what the shopper asked for, using "
         f"only catalog facts (type, brand, colour, price), so it could judge both searches fairly. An AI checked "
         f"{int(agree.n)} of its grades and agreed with it {agree.relevant_or_not_agreement_pct:.0f}% of the time on "
         f"whether a product was relevant.")
    st.stop()

t_type, t_parts, t_label, t_emb, t_gate = st.tabs(["By kind of query", "What each part adds",
                                                    "Checking the judge", "Embedding model", "Relevance gate"],
                                                   key="eval_tab_d")

# ----------------------------------------------------------------------------- by query type
with t_type:
    def family_chart(measure: str, axis_title: str, fmt=lambda v: f"{v:.2f}"):
        d = fam[fam.measure == measure].copy()
        d["label"] = [f"{FAMILY.get(f, f)}  ({n})" for f, n in zip(d.family, d.n_queries)]
        fig = go.Figure()
        for sys_, color, name in [(LEGACY, C_LEGACY, "Old keyword search"), (FULL, C_NEW, "New pipeline")]:
            fig.add_bar(y=d.label, x=d[sys_], name=name, orientation="h", marker_color=color,
                        text=d[sys_].map(fmt), textposition="outside", textfont=dict(size=11),
                        hovertemplate=f"{name}<br>%{{y}}: %{{x:.2f}}<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.12, xaxis=dict(range=[0, 1.12], title=axis_title),
                          yaxis=dict(autorange="reversed"))
        return fig, len(d)

    section("Queries that should find products",
            "How well each search puts the best products first, from 0 (never) to 1 (always). The number of test "
            "queries is in brackets.")
    fig, n = family_chart("nDCG@10", "best products ranked first (nDCG@10, 0 to 1)")
    chart(fig, 90 + 40 * n)
    weak = fam[fam.family == "synonym_heldout"].iloc[0]
    typo = fam[fam.family == "typo"].iloc[0]
    note(f"The biggest gains are on messy queries: **typos** go from {typo[LEGACY]:.2f} to {typo[FULL]:.2f}. "
         f"The weakest kind is **everyday words the search has never seen** (\"sneaks\", \"cans\"): "
         f"{weak[FULL]:.2f} on {weak.n_queries} queries. The next step would be to add the words shoppers use from "
         "the empty-search log and to train the meaning-based model on real searches and clicks.")

    section("Queries that should get no products",
            "Share answered correctly: \"not sold here\" for products the store doesn't sell, the help page for "
            "service questions. \"Unseen\" means wording that appears in no log or word list.")
    fig, n = family_chart("share answered correctly", "share answered correctly", fmt=lambda v: f"{v:.0%}")
    chart(fig, 90 + 34 * n)

# ----------------------------------------------------------------------------- ablation
with t_parts:
    section("Adding one part at a time",
            "Start from the old search and switch on one more part per row. Longer bars mean the best products "
            "come first more often (0 to 1).")
    order = [LEGACY, "Keyword core (any word, ranked by coverage)", "+ Spelling correction (SymSpell)",
             "+ Intent routing & filters (FastText)", "+ Synonym expansion",
             "+ Dense retrieval (Sentence-Transformers)", "+ Relevance gate & relaxation", FULL]
    labels = ["Old keyword search", "Match any word, not all", "+ fix spelling", "+ understand filters",
              "+ word list of synonyms", "+ search by meaning", "+ drop weak matches", "New search (all parts)"]
    d = summ.loc[order]
    fig = go.Figure(go.Bar(x=d.NDCG_at_10, y=labels, orientation="h", text=d.NDCG_at_10.map("{:.3f}".format),
                           textposition="outside", marker_color=[C_LEGACY] + [C_NEW] * (len(order) - 1),
                           hovertemplate="%{y}: nDCG %{x:.3f}<extra></extra>"))
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1.05], title="best products ranked first (nDCG@10)"))
    chart(fig, 330, legend=False)
    nod = summ.loc[NO_DENSE]

if t_emb is not None:
    with t_parts:
        section("Removing one component at a time",
                "nDCG@10 lost when one part is switched off in the full pipeline. Longer bar = more important part.")
        loo = summ.loc[[s for s in summ.index if s.startswith("Full without ")]]
        drop = (new.NDCG_at_10 - loo.NDCG_at_10).sort_values(ascending=False)
        fig2 = go.Figure(go.Bar(x=drop.values, y=[s.replace("Full without ", "without ") for s in drop.index],
                                orientation="h", marker_color=[C_NEW if v > 0 else C_ALT for v in drop.values],
                                text=[f"{v:+.3f}" for v in drop.values], textposition="outside",
                                hovertemplate="%{y}: %{x:+.3f} nDCG lost<extra></extra>"))
        fig2.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(title="nDCG@10 lost (negative = slight gain)"))
        chart(fig2, 260, legend=False)
        note(f"""
        - **Spelling correction** and **filters** are the biggest levers: removing either costs the most.
        - **Dense retrieval** barely moves nDCG here (not significant); its value is fewer empty pages for products we sell ({nod.Answerable_but_empty_pct:.1f}% → {new.Answerable_but_empty_pct:.1f}%).
        - The **relevance gate** costs a little nDCG but turns requests for unsold products into honest empty pages.
        - The **popularity signal** shows no offline gain: the oracle does not reward popular products, so it needs live clicks to be judged.
        """)

# ----------------------------------------------------------------------------- embeddings
if t_emb is not None:
    with t_emb:
        section("Sentence-Transformers vs a simpler TF-IDF embedding",
                "The same pipeline with only the embedding model swapped. The old search is shown in grey for reference.")
        metrics = {"Precision_at_10": "Precision@10", "Recall_at_10": "Recall@10", "MRR": "MRR", "NDCG_at_10": "nDCG@10"}
        cmp = summ.loc[[LEGACY, TFIDF, FULL], list(metrics)]
        fig = go.Figure()
        for sys_, color, label in [(LEGACY, C_LEGACY, "Old keyword search"), (TFIDF, C_ALT, "TF-IDF / LSA embeddings"),
                                   (FULL, C_NEW, "Sentence-Transformers")]:
            fig.add_bar(x=list(metrics.values()), y=cmp.loc[sys_], name=label, marker_color=color,
                        hovertemplate=f"{label}<br>%{{x}}: %{{y:.3f}}<extra></extra>")
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1], title="score"))
        chart(fig, 320)
        vs = sig[sig.baseline == TFIDF].set_index("metric")
        note(f"Sentence-Transformers score slightly higher. The nDCG gain is too small to be sure of: **{vs.loc['ndcg_at_10', 'diff']:+.3f}** "
             f"(p = {vs.loc['ndcg_at_10', 'p_value']:.3f}). The precision gain is clearer: {vs.loc['precision_at_10', 'diff']:+.3f} "
             f"(p = {vs.loc['precision_at_10', 'p_value']:.3f}). They are also faster at p95 "
             f"({new.P95_latency_ms:.0f} ms vs {summ.loc[TFIDF, 'P95_latency_ms']:.0f} ms).")
        with st.expander("Significance tests (paired bootstrap, 2,000 resamples)"):
            st.dataframe(sig, hide_index=True, column_config={
                "baseline": "Compared with", "treatment": "System", "metric": "Measure",
                "diff": st.column_config.NumberColumn("Difference", format="%+.3f"),
                "ci_low": st.column_config.NumberColumn("95% CI low", format="%.3f"),
                "ci_high": st.column_config.NumberColumn("95% CI high", format="%.3f"),
                "p_value": st.column_config.NumberColumn("p-value", format="%.4f")})

# ----------------------------------------------------------------------------- gate tuning
if t_gate is not None:
    with t_gate:
        tune = load_csv("threshold_tuning_dev.csv")
        sel = tune[tune.selected].iloc[0]
        d = tune[tune.min_keyword_coverage == sel.min_keyword_coverage]
        section("How strict should the relevance gate be?",
                f"Tuned on the dev split only (keyword coverage fixed at {sel.min_keyword_coverage:.2f}). A stricter "
                "gate catches more products we don't sell, but risks empty pages for products we do sell.")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Empty pages, % of dev queries**")
            fig = go.Figure()
            fig.add_scatter(x=d.semantic_threshold, y=d.dev_out_of_catalog_empty_pct, name="not sold → honest empty",
                            line=dict(color=C_NEW, width=2), mode="lines+markers", marker_size=8,
                            hovertemplate="threshold %{x}: %{y:.0f}%<extra>not sold → honest empty</extra>")
            fig.add_scatter(x=d.semantic_threshold, y=d.dev_answerable_but_empty_pct, name="answerable → empty",
                            line=dict(color=C_ALT, width=2), mode="lines+markers", marker_size=8,
                            hovertemplate="threshold %{x}: %{y:.1f}%<extra>answerable → empty</extra>")
            fig.add_vline(x=sel.semantic_threshold, line_color="#5f6368", line_width=1,
                          annotation_text=f"chosen {sel.semantic_threshold}", annotation_position="top left")
            fig.update_layout(xaxis_title="semantic similarity threshold", yaxis=dict(ticksuffix="%", rangemode="tozero"))
            chart(fig, 300)
        with g2:
            st.markdown("**Ranking quality on dev (nDCG@10)**")
            fig = go.Figure(go.Scatter(x=d.semantic_threshold, y=d.dev_ndcg_at_10, mode="lines+markers",
                                       line=dict(color=C_NEW, width=2), marker_size=8,
                                       hovertemplate="threshold %{x}: nDCG %{y:.3f}<extra></extra>"))
            fig.add_vline(x=sel.semantic_threshold, line_color="#5f6368", line_width=1)
            fig.update_layout(xaxis_title="semantic similarity threshold", yaxis=dict(range=[d.dev_ndcg_at_10.min() - 0.01, d.dev_ndcg_at_10.max() + 0.01]))
            chart(fig, 300, legend=False)
        note(f"**Rule:** keep answerable queries left empty at or below 1%, then catch as many unsold products as "
             f"possible, then the best nDCG. Chosen: threshold **{sel.semantic_threshold}**, keyword coverage "
             f"**{sel.min_keyword_coverage:.2f}** (dev: {sel.dev_answerable_but_empty_pct:.1f}% answerable left empty, "
             f"{sel.dev_out_of_catalog_empty_pct:.0f}% of unsold products caught; test: "
             f"{new.Out_of_catalog_honest_empty_pct:.0f}% caught).")
        with st.expander("Full grid: 3 keyword-coverage levels × 6 thresholds"):
            st.dataframe(tune, hide_index=True)

# ----------------------------------------------------------------------------- label check
with t_label:
    agree = load_csv("label_check_agreement.csv")
    a = agree.iloc[0]
    empty = agree[agree.judgements.str.startswith("empty")].iloc[0]
    section("Checking the automatic judge with a second judge",
            "An AI (Claude) graded the top 5 results of 150 test queries as not relevant, partly relevant or "
            "relevant, without seeing the automatic judge's grades: three sets of 50, by kind of query.")
    k = st.columns(4)
    k[0].metric("Products judged", f"{int(a.n):,}", f"{int(a.queries)} queries with results", delta_color="off", delta_arrow="off",
                border=True)
    k[1].metric("Agree: relevant or not", f"{a.relevant_or_not_agreement_pct:.0f}%",
                f"beyond chance (κ): {a.cohen_kappa_relevant_or_not:.2f}", delta_color="off", delta_arrow="off",
                border=True, help="Cohen's κ: 0 is agreement by luck only, 1 is perfect agreement.")
    k[2].metric("Agree: exact grade", f"{a.exact_agreement_pct:.0f}%", f"beyond chance (κ): {a.cohen_kappa_3_grades:.2f}",
                delta_color="off", delta_arrow="off", border=True)
    k[3].metric("Empty pages judged right", f"{empty.exact_agreement_pct:.0f}%", f"{int(empty.n)} pages",
                delta_color="off", delta_arrow="off", border=True)

    l1, l2 = st.columns([1, 1.15], gap="large")
    with l1:
        st.markdown("**AI grade vs automatic judge**")
        st.caption("Counts of product judgements. The diagonal is agreement.")
        conf = load_csv("label_check_confusion.csv").set_index("AI label")
        names = {"0": "not relevant", "1": "partly", "2": "relevant"}
        hm = go.Figure(go.Heatmap(z=conf.values, x=[f"judge: {names.get(str(c), c)}" for c in conf.columns],
                                  y=[f"AI: {names.get(str(i), i)}" for i in conf.index], text=conf.values,
                                  texttemplate="%{text}", colorscale=[[0, "#f4f8fd"], [1, "#1757ac"]],
                                  showscale=False, xgap=2, ygap=2,
                                  hovertemplate="%{y}, %{x}: %{z}<extra></extra>"))
        hm.update_layout(yaxis=dict(autorange="reversed"))
        chart(hm, 280, legend=False)
    if l2 is not None:
        with l2:
            st.markdown("**By kind of query**")
            show = agree[~agree.judgements.str.startswith("empty")][
                ["judgements", "n", "relevant_or_not_agreement_pct", "cohen_kappa_relevant_or_not",
                 "ai_precision_at_5_pct", "oracle_precision_at_5_pct"]]
            st.dataframe(show, hide_index=True, column_config={
                "judgements": "Set", "n": "Products",
                "relevant_or_not_agreement_pct": st.column_config.NumberColumn("Agreement", format="%.0f%%"),
                "cohen_kappa_relevant_or_not": st.column_config.NumberColumn("κ", format="%.2f"),
                "ai_precision_at_5_pct": st.column_config.NumberColumn("AI P@5", format="%.0f%%"),
                "oracle_precision_at_5_pct": st.column_config.NumberColumn("Oracle P@5", format="%.0f%%")})
    note("The agreement-beyond-chance score is lower than plain agreement because almost every result is relevant, "
         "so two judges often agree by luck. Most disagreements are cases where the automatic judge accepts a word "
         "with the wrong meaning, such as a VR headset for \"blue headset\". The quality figures above are "
         "therefore slightly too high. Every "
         "disagreement is listed in `docs/label_check/disagreements.md`. These labels came from an AI, not from "
         "people.")
