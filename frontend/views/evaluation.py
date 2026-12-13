"""Search quality: old vs new search on the held-out test split, ablation, query types, gate tuning, label check."""
import plotly.graph_objects as go
import streamlit as st

from common import C_ALT, C_BAD, C_LEGACY, C_NEW, FULL, LEGACY, TFIDF, load_csv, style_fig

NO_DENSE = "Full without dense retrieval"

st.title("Search quality")
summ = load_csv("eval_summary.csv").set_index("system")
old, new = summ.loc[LEGACY], summ.loc[FULL]
sig = load_csv("eval_significance.csv")
nd = sig[(sig.baseline == LEGACY) & (sig.metric == "ndcg_at_10")].iloc[0]
fam = load_csv("eval_by_family.csv")
n_test = int(fam.n_queries.sum())

st.caption(f"OFFLINE: {n_test} held-out test queries, never used for tuning. Relevance is judged from catalog "
           "attributes by an oracle that is independent of the search engine (`evaluation/oracle.py`), and "
           "checked against AI labels on 150 queries (last tab).")

c = st.columns(5)
c[0].metric("nDCG@10", f"{new.NDCG_at_10:.3f}", f"{new.NDCG_at_10 - old.NDCG_at_10:+.3f}",
            help=f"95% bootstrap CI of the gain: {nd.ci_low:.3f} to {nd.ci_high:.3f}")
c[1].metric("Precision@10", f"{new.Precision_at_10:.2f}", f"{new.Precision_at_10 - old.Precision_at_10:+.2f}")
c[2].metric("Best result is exact", f"{new.Exact_match_at_1_pct:.0f}%",
            f"{new.Exact_match_at_1_pct - old.Exact_match_at_1_pct:+.0f} pp")
c[3].metric("Answerable → empty", f"{new.Answerable_but_empty_pct:.1f}%",
            f"{new.Answerable_but_empty_pct - old.Answerable_but_empty_pct:+.1f} pp", delta_color="inverse")
c[4].metric("p95 latency", f"{new.P95_latency_ms:.1f} ms", "target < 30 ms", delta_color="off")

c = st.columns(5)
c[0].metric("Unsold → honest empty", f"{new.Out_of_catalog_honest_empty_pct:.0f}%",
            f"{new.Out_of_catalog_honest_empty_pct - old.Out_of_catalog_honest_empty_pct:+.0f} pp")
c[1].metric("Help questions routed", f"{new.Help_questions_routed_pct:.0f}%",
            f"{new.Help_questions_routed_pct - old.Help_questions_routed_pct:+.0f} pp")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Ablation", "By query type", "Embeddings", "Relevance gate",
                                        "Label check"])

with tab1:
    order = [LEGACY, "Keyword core (any word, ranked by coverage)", "+ Spelling correction (SymSpell)",
             "+ Intent routing & filters (FastText)", "+ Synonym expansion",
             "+ Dense retrieval (Sentence-Transformers)", "+ Relevance gate & relaxation", FULL]
    d = summ.loc[order]
    fig = go.Figure(go.Bar(x=d.NDCG_at_10, y=order, orientation="h", text=d.NDCG_at_10.map("{:.3f}".format),
                           textposition="outside", marker_color=[C_LEGACY] + [C_NEW] * (len(order) - 1)))
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1], title="nDCG@10"),
                      title="Adding one component at a time")
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)

    loo = summ.loc[[s for s in summ.index if s.startswith("Full without ")]]
    drop = (new.NDCG_at_10 - loo.NDCG_at_10).sort_values(ascending=False)
    fig2 = go.Figure(go.Bar(x=drop.values, y=[s.replace("Full without ", "without ") for s in drop.index],
                            orientation="h", marker_color=[C_NEW if v > 0 else C_ALT for v in drop.values],
                            text=[f"{v:+.3f}" for v in drop.values], textposition="outside"))
    fig2.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="nDCG@10 lost when the component is removed",
                       title="Removing one component at a time")
    st.plotly_chart(style_fig(fig2, 300), use_container_width=True)
    nod = summ.loc[NO_DENSE]
    st.markdown(
        "- **Spelling correction** and **filters** are the biggest levers: removing either costs the most.\n"
        "- **Dense retrieval** barely moves nDCG on this test set (the difference is not significant). "
        f"Its value shows elsewhere: answerable queries left empty {nod.Answerable_but_empty_pct:.1f}% → "
        f"{new.Answerable_but_empty_pct:.1f}%, and everyday words the synonym list doesn't know.\n"
        "- The **relevance gate** costs a little nDCG but turns requests for products we don't sell into "
        "honest empty pages instead of unrelated products.\n"
        "- The **popularity signal** shows no gain offline; the oracle does not reward popular products, so it "
        "needs live clicks to be judged.")

with tab2:
    names = {"type": "product type", "phrase": "longer phrase", "category": "category", "gender_type": "+ gender",
             "color_type": "+ colour", "brand": "brand", "brand_type": "brand + type", "price": "+ price limit",
             "combo": "several filters", "typo": "typo", "glued": "words stuck together",
             "synonym": "known synonym", "synonym_heldout": "unseen synonym",
             "out_of_catalog": "not sold here", "ooc_heldout": "not sold (unseen)",
             "service": "help question", "service_heldout": "help (unseen)"}
    for measure, title, height in [("nDCG@10", "Product queries: ranking quality (nDCG@10)", 380),
                                   ("share answered correctly", "Queries that should get no products: "
                                                                "share answered correctly", 300)]:
        d = fam[fam.measure == measure]
        fig = go.Figure()
        for sys_, color, label in [(LEGACY, C_LEGACY, "Old keyword search"), (FULL, C_NEW, "New pipeline")]:
            fig.add_bar(x=[f"{names.get(f, f)} ({n})" for f, n in zip(d.family, d.n_queries)], y=d[sys_],
                        name=label, marker_color=color, text=d[sys_].map("{:.2f}".format), textposition="outside")
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.12], title=measure), title=title)
        st.plotly_chart(style_fig(fig, height), use_container_width=True)
    weak = fam[(fam.family == "synonym_heldout")].iloc[0]
    st.info(f"Weakest segment: everyday words the synonym list has never seen (\"sneaks\", \"cans\"), nDCG "
            f"{weak[FULL]:.2f} on {weak.n_queries} queries. Next step: grow the synonym list from the zero-result "
            "log and fine-tune the embedding model on real query-click pairs.", icon="🔍")

with tab3:
    cmp = summ.loc[[LEGACY, TFIDF, FULL], ["Precision_at_10", "Recall_at_10", "MRR", "NDCG_at_10"]]
    fig = go.Figure()
    for sys_, color, label in [(LEGACY, C_LEGACY, "Old keyword search"), (TFIDF, C_ALT, "TF-IDF / LSA embeddings"),
                               (FULL, C_NEW, "Sentence-Transformers")]:
        fig.add_bar(x=["Precision@10", "Recall@10", "MRR", "nDCG@10"], y=cmp.loc[sys_], name=label,
                    marker_color=color, text=cmp.loc[sys_].map("{:.2f}".format), textposition="outside")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1]))
    st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    st.dataframe(sig, hide_index=True, use_container_width=True,
                 column_config={"p_value": st.column_config.NumberColumn(format="%.4f")})
    vs_tfidf = sig[sig.baseline == TFIDF].set_index("metric")
    st.caption(f"Paired bootstrap, 2,000 resamples. Sentence-Transformers vs TF-IDF embeddings: nDCG "
               f"{vs_tfidf.loc['ndcg_at_10', 'diff']:+.3f} (p = {vs_tfidf.loc['ndcg_at_10', 'p_value']:.3f}), "
               f"precision {vs_tfidf.loc['precision_at_10', 'diff']:+.3f} "
               f"(p = {vs_tfidf.loc['precision_at_10', 'p_value']:.3f}); p95 latency {new.P95_latency_ms:.0f} ms vs "
               f"{summ.loc[TFIDF, 'P95_latency_ms']:.0f} ms. A small but real gain on this test set.")

with tab4:
    tune = load_csv("threshold_tuning_dev.csv")
    sel = tune[tune.selected].iloc[0]
    d = tune[tune.min_keyword_coverage == sel.min_keyword_coverage]
    fig = go.Figure()
    fig.add_scatter(x=d.semantic_threshold, y=d.dev_out_of_catalog_empty_pct, name="not sold → honest empty (%)",
                    line_color=C_ALT, mode="lines+markers")
    fig.add_scatter(x=d.semantic_threshold, y=d.dev_answerable_but_empty_pct, name="answerable → empty (%)",
                    line_color=C_BAD, mode="lines+markers")
    fig.add_scatter(x=d.semantic_threshold, y=100 * d.dev_ndcg_at_10, name="nDCG@10 × 100", line_color=C_NEW,
                    mode="lines+markers")
    fig.add_vline(x=sel.semantic_threshold, line_dash="dash", annotation_text=f"chosen {sel.semantic_threshold}")
    fig.update_layout(xaxis_title="semantic similarity threshold",
                      title=f"Tuned on the dev split only (keyword coverage {sel.min_keyword_coverage:.2f})")
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    st.markdown(f"**Rule:** keep answerable queries left empty at or below 1%, then catch as many products we "
                f"don't sell as possible, then the best nDCG. Chosen: threshold **{sel.semantic_threshold}**, "
                f"keyword coverage **{sel.min_keyword_coverage:.2f}** (dev: {sel.dev_answerable_but_empty_pct:.1f}% "
                f"answerable left empty, {sel.dev_out_of_catalog_empty_pct:.0f}% of unsold products caught). "
                f"On the test split: {new.Out_of_catalog_honest_empty_pct:.0f}% caught.")
    with st.expander("Full grid (3 keyword-coverage levels × 6 thresholds)"):
        st.dataframe(tune, hide_index=True, use_container_width=True)

with tab5:
    agree = load_csv("label_check_agreement.csv")
    a = agree.iloc[0]
    k = st.columns(4)
    k[0].metric("Products judged", f"{int(a.n):,}", f"{int(a.queries)} queries", delta_color="off")
    k[1].metric("Relevant-or-not agreement", f"{a.relevant_or_not_agreement_pct:.0f}%",
                f"Cohen's κ {a.cohen_kappa_relevant_or_not:.2f}", delta_color="off")
    k[2].metric("Exact grade agreement", f"{a.exact_agreement_pct:.0f}%",
                f"Cohen's κ {a.cohen_kappa_3_grades:.2f}", delta_color="off")
    empty = agree[agree.judgements.str.startswith("empty")].iloc[0]
    k[3].metric("Empty pages judged right", f"{empty.exact_agreement_pct:.0f}%", f"{int(empty.n)} pages",
                delta_color="off")
    st.markdown("The top 5 results of 150 test queries (three sets of 50, one per team member) were labelled "
                "0 / 1 / 2 **by an AI (Claude)** without seeing the oracle's grades. κ is lower than raw "
                "agreement because almost every result is relevant, so agreement by chance is already high.")
    show = agree[~agree.judgements.str.startswith("empty")][
        ["judgements", "n", "relevant_or_not_agreement_pct", "cohen_kappa_relevant_or_not",
         "ai_precision_at_5_pct", "oracle_precision_at_5_pct"]]
    st.dataframe(show, hide_index=True, use_container_width=True)
    conf = load_csv("label_check_confusion.csv").set_index("AI label")
    hm = go.Figure(go.Heatmap(z=conf.values, x=[f"oracle {c}" for c in conf.columns],
                              y=[f"AI {i}" for i in conf.index], text=conf.values, texttemplate="%{text}",
                              colorscale="Blues", showscale=False))
    hm.update_layout(title="AI label vs oracle grade (0 = irrelevant, 1 = partly, 2 = relevant)",
                     yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_fig(hm, 300), use_container_width=True)
    st.caption("Main disagreement: the oracle accepts a word with the wrong meaning (golf tees for \"tee\"), so "
               "offline precision is slightly overstated. Every disagreement is listed in "
               "`docs/label_check/disagreements.md`.")
