"""Model evaluation: legacy vs new pipeline on the held-out test split, ablation, query types."""
import plotly.graph_objects as go
import streamlit as st

from common import C_ALT, C_LEGACY, C_NEW, FULL, LEGACY, TFIDF, load_csv, style_fig

st.title("Search quality")
st.caption("OFFLINE: 495 held-out test queries, relevance judged from catalog attributes independently of the "
           "search engine (`evaluation/oracle.py`).")

summ = load_csv("eval_summary.csv").set_index("system")
old, new = summ.loc[LEGACY], summ.loc[FULL]
sig = load_csv("eval_significance.csv")
nd = sig[(sig.baseline == LEGACY) & (sig.metric == "ndcg_at_10")].iloc[0]

c = st.columns(5)
c[0].metric("nDCG@10", f"{new.NDCG_at_10:.3f}", f"{new.NDCG_at_10 - old.NDCG_at_10:+.3f}",
            help=f"95% bootstrap CI of the gain: {nd.ci_low:.3f} to {nd.ci_high:.3f}")
c[1].metric("Precision@10", f"{new.Precision_at_10:.2f}", f"{new.Precision_at_10 - old.Precision_at_10:+.2f}")
c[2].metric("Best result is exact", f"{new.Exact_match_at_1_pct:.0f}%",
            f"{new.Exact_match_at_1_pct - old.Exact_match_at_1_pct:+.0f} pp")
c[3].metric("Answerable → empty", f"{new.Zero_Result_Rate_pct:.1f}%",
            f"{new.Zero_Result_Rate_pct - old.Zero_Result_Rate_pct:+.1f} pp", delta_color="inverse")
c[4].metric("p95 latency (in-process)", f"{new.P95_Latency_ms:.1f} ms", "Docker: 29.4 ms", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["Ablation", "By query type", "Embeddings", "Relevance gate"])

with tab1:
    order = ["Legacy keyword search (BM25, any word)", "Lexical core (coverage ranking)",
             "+ Spelling correction (SymSpell)", "+ Intent routing & filters (FastText)", "+ Synonym expansion",
             "+ Dense retrieval (Qdrant)", "+ Relevance gate & relaxation", FULL]
    d = summ.loc[order]
    fig = go.Figure(go.Bar(x=d.NDCG_at_10, y=[s.replace(" (Sentence-Transformers)", "") for s in order],
                           orientation="h", text=d.NDCG_at_10.map("{:.3f}".format), textposition="outside",
                           marker_color=[C_LEGACY] + [C_NEW] * (len(order) - 1)))
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1], title="nDCG@10"),
                      title="Adding one component at a time")
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)

    loo = summ.loc[[s for s in summ.index if s.startswith("Full - ")]]
    drop = (new.NDCG_at_10 - loo.NDCG_at_10).sort_values(ascending=False)
    fig2 = go.Figure(go.Bar(x=drop.values, y=[s.replace("Full - ", "without ") for s in drop.index],
                            orientation="h", marker_color=[C_NEW if v > 0 else C_ALT for v in drop.values],
                            text=[f"{v:+.3f}" for v in drop.values], textposition="outside"))
    fig2.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="nDCG@10 lost when the component is removed",
                       title="Removing one component at a time")
    st.plotly_chart(style_fig(fig2, 300), use_container_width=True)
    st.markdown("- **Spelling correction** is the biggest single lever.\n"
                "- **Dense retrieval without the gate** scores higher, but shows products for *every* "
                "out-of-catalog query. The gate trades 0.03 nDCG for honest empty pages.\n"
                "- The **purchase-rate signal** shows no gain offline; it needs live clicks to be judged.")

with tab2:
    pert = load_csv("eval_by_perturbation.csv")
    names = {"clean": "clean", "typo": "typo", "glued": "glued words", "synonym_dict": "known synonym",
             "synonym_heldout": "unseen synonym", "brand_alias": "brand nickname"}
    pert = pert.set_index("perturbation").loc[list(names)]
    fig = go.Figure()
    for sys_, color, label in [(LEGACY, C_LEGACY, "Legacy"), (FULL, C_NEW, "New pipeline")]:
        fig.add_bar(x=[f"{names[p]} (n={n})" for p, n in pert.n_queries.items()], y=pert[sys_], name=label,
                    marker_color=color, text=pert[sys_].map("{:.2f}".format), textposition="outside")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1], title="nDCG@10"), title="How the query was typed")
    st.plotly_chart(style_fig(fig, 360), use_container_width=True)
    fam = load_csv("eval_by_family.csv").set_index("family")
    fig = go.Figure()
    for sys_, color, label in [(LEGACY, C_LEGACY, "Legacy"), (FULL, C_NEW, "New pipeline")]:
        fig.add_bar(x=fam.index.str.replace("_", " + "), y=fam[sys_], name=label, marker_color=color)
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.05], title="nDCG@10"), title="What the query asked for")
    st.plotly_chart(style_fig(fig, 330), use_container_width=True)
    st.info("Weakest segment: colloquial words the synonym list doesn't know (\"trainers\", \"chappals\"), "
            "nDCG 0.48. Next step: mine real logs for synonyms and fine-tune the embedding model.")

with tab3:
    cmp = summ.loc[[LEGACY, TFIDF, FULL], ["Precision_at_10", "Recall_at_10", "MRR", "NDCG_at_10"]]
    fig = go.Figure()
    for sys_, color, label in [(LEGACY, C_LEGACY, "Legacy"), (TFIDF, C_ALT, "TF-IDF / LSA embeddings"),
                               (FULL, C_NEW, "Sentence-Transformers")]:
        fig.add_bar(x=["Precision@10", "Recall@10", "MRR", "nDCG@10"], y=cmp.loc[sys_], name=label,
                    marker_color=color, text=cmp.loc[sys_].map("{:.2f}".format), textposition="outside")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.1]))
    st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    st.dataframe(sig, hide_index=True, use_container_width=True,
                 column_config={"p_value": st.column_config.NumberColumn(format="%.4f")})
    st.caption("Paired bootstrap, 2,000 resamples. Sentence-Transformers rank better (nDCG, MRR, recall); "
               "TF-IDF returns fewer but more literal matches (slightly higher precision).")

with tab4:
    tune = load_csv("threshold_tuning_dev.csv")
    fig = go.Figure()
    fig.add_scatter(x=tune.threshold, y=tune.dev_out_of_catalog_correct_pct, name="out-of-catalog → honest empty (%)",
                    line_color=C_ALT, mode="lines+markers")
    fig.add_scatter(x=tune.threshold, y=tune.dev_false_zero_pct, name="answerable → empty (%)", line_color="#cf222e",
                    mode="lines+markers")
    fig.add_scatter(x=tune.threshold, y=100 * tune.dev_ndcg_at_10, name="nDCG@10 × 100", line_color=C_NEW,
                    mode="lines+markers")
    sel = tune.loc[tune.selected, "threshold"].iloc[0]
    fig.add_vline(x=sel, line_dash="dash", annotation_text=f"chosen {sel}")
    fig.add_hline(y=80, line_dash="dot", line_color="#8b949e", annotation_text="80% target")
    fig.update_layout(xaxis_title="semantic similarity threshold", title="Tuned on the dev split only")
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    st.warning(f"On the test split the gate catches {new.Out_of_catalog_correct_zero_pct:.0f}% of out-of-catalog "
               "queries, below the 80% reached on dev. Both splits hold only 17 such queries, so this rate is "
               "uncertain and needs a larger labelled set.")
