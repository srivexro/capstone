"""
The evaluation: the old keyword search vs. the new pipeline, what each component adds (ablations),
model metrics, business KPIs and the ROI.

All ranking numbers are on the TEST split of data/eval_queries.csv (the dev split was used to tune the
relevance gate). Relevance comes from the oracle (evaluation/oracle.py), which never looks at either
search system.

Run:  python -m evaluation.run_evaluation          (a few minutes on a laptop CPU)
Writes CSVs and charts to outputs/.
"""
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from app.search_engine import ALL_FEATURES, Features, SearchEngine
from evaluation import business
from evaluation.common import DATA, OUT, Grades, engine_fn, legacy_fn, load_eval, load_products, run_system
from evaluation.metrics import paired_bootstrap

NONE = Features(spelling=False, intent_routing=False, filters=False, synonyms=False, dense=False,
                relevance_gate=False, relaxation=False, behavior=False)
LEGACY = "Old keyword search (every word must match)"
FULL = "New pipeline (full)"
TFIDF = "New pipeline with TF-IDF instead of Sentence-Transformers"
CUMULATIVE = [
    ("Keyword core (any word, ranked by coverage)", NONE),
    ("+ Spelling correction (SymSpell)", replace(NONE, spelling=True)),
    ("+ Intent routing & filters (FastText)", replace(NONE, spelling=True, intent_routing=True, filters=True)),
    ("+ Synonym expansion", replace(NONE, spelling=True, intent_routing=True, filters=True, synonyms=True)),
    ("+ Dense retrieval (Sentence-Transformers)", replace(ALL_FEATURES, relevance_gate=False, relaxation=False,
                                                         behavior=False)),
    ("+ Relevance gate & relaxation", replace(ALL_FEATURES, behavior=False)),
    (FULL, ALL_FEATURES),
]
LEAVE_ONE_OUT = [(f"Full without {name}", replace(ALL_FEATURES, **{field: False}))
                 for name, field in [("spelling correction", "spelling"), ("filters", "filters"),
                                     ("synonyms", "synonyms"), ("dense retrieval", "dense"),
                                     ("relevance gate", "relevance_gate"), ("popularity signal", "behavior")]]
FAMILY_ORDER = ["type", "phrase", "category", "gender_type", "color_type", "brand", "brand_type", "price",
                "combo", "typo", "glued", "synonym", "synonym_heldout", "out_of_catalog", "ooc_heldout",
                "service", "service_heldout"]


def summarise(per_query):
    out = []
    for name, d in per_query.groupby("system", sort=False):
        ans = d[d["expected"] == "results"]
        out.append({
            "system": name,
            "Precision_at_10": ans["precision_at_10"].mean(), "Recall_at_10": ans["recall_at_10"].mean(),
            "MRR": ans["mrr"].mean(), "NDCG_at_10": ans["ndcg_at_10"].mean(),
            "Exact_match_at_1_pct": 100 * ans["exact_at_1"].mean(),
            "Answerable_but_empty_pct": 100 * (ans["n_results"] == 0).mean(),
            "Out_of_catalog_honest_empty_pct": 100 * d.loc[d["expected"] == "zero", "correct"].mean(),
            "Help_questions_routed_pct": 100 * d.loc[d["expected"] == "redirect", "correct"].mean(),
            "Avg_latency_ms": d["latency_ms"].mean(), "P95_latency_ms": d["latency_ms"].quantile(0.95),
        })
    return pd.DataFrame(out).round(3)


def by_family(per_query, systems):
    rows = []
    for (system, family), d in per_query[per_query["system"].isin(systems)].groupby(["system", "family"]):
        exp = d["expected"].iloc[0]
        rows.append({"family": family, "system": system, "n_queries": len(d),
                     "score": d["ndcg_at_10"].mean() if exp == "results" else d["correct"].mean(),
                     "measure": "nDCG@10" if exp == "results" else "share answered correctly"})
    t = pd.DataFrame(rows).pivot_table(index=["family", "measure", "n_queries"], columns="system",
                                       values="score").reset_index().set_index("family")
    t = t.loc[[f for f in FAMILY_ORDER if f in t.index]]
    return t[["measure", "n_queries"] + systems].round(3)


def traffic_kpis(engine, grades):
    """Replays every distinct logged query (weighted by how often it was searched) through the old and the
    new system, and turns the graded result lists into CTR / bounce / conversion with the click model."""
    logs = pd.read_csv(os.path.join(DATA, "search_logs.csv")).dropna(subset=["query"])
    truth = pd.read_csv(os.path.join(DATA, "simulation_truth", "query_specs.csv")).set_index("query")
    traffic = logs["query"].value_counts()
    specs = truth.loc[traffic.index, "spec"]
    answerable = np.array([grades.all(s).max() > 0 for s in specs])
    target_ctr, target_conv = logs["clicked"].mean(), logs["purchased"].mean()

    results = {}
    for name, fn in [(LEGACY, legacy_fn(engine)), (FULL, engine_fn(engine))]:
        out = [fn(q) for q in traffic.index]
        results[name] = ([grades.of(s, ids) for s, (ids, _) in zip(specs, out)],
                         np.array([r is not None for _, r in out]))
    alpha, beta = business.calibrate(results[LEGACY][0], traffic.values, target_ctr, target_conv)

    w = traffic.values
    rows = []
    for name, (g, routed) in results.items():
        k = business.traffic_kpis(g, w, alpha, beta)
        empty = np.array([len(x) == 0 for x in g])
        rows.append({
            "system": name,
            "ctr_pct": 100 * k["ctr"], "bounce_rate_pct": 100 * k["bounce_rate"],
            "conversion_rate_pct": 100 * k["conversion_rate"],
            "zero_result_rate_pct": 100 * k["zero_result_rate"],
            "zero_result_answerable_pct": 100 * np.sum(w * (empty & answerable & ~routed)) / w.sum(),
            "zero_result_honest_pct": 100 * np.sum(w * (empty & ~answerable & ~routed)) / w.sum(),
            "help_questions_routed_pct": 100 * np.sum(w * routed) / w.sum(),
            "irrelevant_results_shown_pct": 100 * np.sum(w * (~empty & ~answerable)) / w.sum(),
        })
    kpis = pd.DataFrame(rows).round(2)
    kpis["calibration"] = (f"alpha={alpha:.3f}, beta={beta:.3f}; old search matched to the logged CTR "
                           f"{100 * target_ctr:.1f}% and conversion {100 * target_conv:.1f}%")
    return kpis


def main():
    t_start = time.time()
    products = load_products()
    test = load_eval("test")
    print(f"evaluation set, test split: {len(test)} queries")

    engine = SearchEngine(products, data_dir=DATA)
    engine.build_index()
    tfidf = SearchEngine(products, data_dir=DATA, embedding_backend="tfidf")
    tfidf.build_index()
    grades = Grades(engine.products)

    systems = [(LEGACY, legacy_fn(engine))] + [(n, engine_fn(engine, f)) for n, f in CUMULATIVE] + \
              [(n, engine_fn(engine, f)) for n, f in LEAVE_ONE_OUT] + [(TFIDF, engine_fn(tfidf))]
    for q in test["query"].head(20):   # warm-up, kept out of the latency numbers
        engine.search(q)
        tfidf.search(q)
    per_query = pd.concat([run_system(n, fn, test, grades) for n, fn in systems], ignore_index=True)
    per_query.to_csv(os.path.join(OUT, "evaluation_per_query.csv"), index=False)

    summary = summarise(per_query)
    summary.to_csv(os.path.join(OUT, "eval_summary.csv"), index=False)
    print("\n", summary.to_string(index=False))

    fam = by_family(per_query, [LEGACY, TFIDF, "Full without dense retrieval", FULL])
    fam.to_csv(os.path.join(OUT, "eval_by_family.csv"))
    print("\nby query family (test split)\n", fam.to_string())

    # ---- significance (paired bootstrap on answerable queries)
    ans = per_query[per_query["expected"] == "results"]

    def vec(system, col):
        return ans[ans["system"] == system].sort_values("query_id")[col].to_numpy()
    sig = []
    for a, b in [(LEGACY, FULL), (TFIDF, FULL), ("Full without dense retrieval", FULL)]:
        for col in ["ndcg_at_10", "mrr", "precision_at_10"]:
            sig.append({"baseline": a, "treatment": b, "metric": col, **paired_bootstrap(vec(a, col), vec(b, col))})
    sig = pd.DataFrame(sig).round(4)
    sig.to_csv(os.path.join(OUT, "eval_significance.csv"), index=False)
    print("\n", sig.to_string(index=False))

    # ---- business KPIs on the logged traffic mix
    kpis = traffic_kpis(engine, grades)
    kpis.to_csv(os.path.join(OUT, "business_kpi_simulation.csv"), index=False)
    print("\n", kpis.drop(columns="calibration").to_string(index=False), "\n", kpis["calibration"].iloc[0])

    # ---- ROI
    clicks = pd.read_csv(os.path.join(DATA, "click_logs.csv"))
    bought = clicks[clicks["purchased"] == 1].merge(engine.products[["product_id", "price"]], on="product_id")
    aov = float(bought["price"].median())
    conv = kpis.set_index("system")["conversion_rate_pct"] / 100
    delta = float(conv[FULL] - conv[LEGACY])
    roi = business.roi_table(delta, aov)
    roi.to_csv(os.path.join(OUT, "roi_scenarios.csv"), index=False)
    alt = {s: {**d, "realisation": business.ALTERNATIVE_REALISATION[s]} for s, d in business.SCENARIOS.items()}
    roi_alt = business.roi_table(delta, aov, scenarios=alt)
    roi_alt.to_csv(os.path.join(OUT, "roi_scenarios_alternative_realisation.csv"), index=False)
    business.sensitivity(delta, aov).to_csv(os.path.join(OUT, "roi_sensitivity.csv"), index=False)
    assumptions = pd.DataFrame(
        [{"assumption": k, "value": v} for k, v in business.ASSUMPTIONS.items()] +
        [{"assumption": "average_order_value_usd (median price of purchased products, click logs)",
          "value": round(aov, 2)},
         {"assumption": "simulated_conversion_lift_pp", "value": round(100 * delta, 3)}] +
        [{"assumption": f"{s}: {k}", "value": v} for s, d in business.SCENARIOS.items() for k, v in d.items()])
    assumptions.to_csv(os.path.join(OUT, "roi_assumptions.csv"), index=False)
    print(f"\naverage order value ${aov:,.2f}; simulated conversion lift {100 * delta:.2f} pp\n",
          roi.to_string(index=False), "\n\nwith the alternative realisation factors (25/50/50%):\n",
          roi_alt[["scenario", "realisation_of_offline_lift", "payback_months", "roi_12_months_pct"]]
          .to_string(index=False))

    # ---- component (model) metrics, each tied to the business KPI it moves
    typo = pd.read_csv(os.path.join(DATA, "typo_test_set.csv"))
    typo_acc = np.mean([engine.correct_query(m)[0] == engine.correct_query(c)[0]
                        for m, c in zip(typo["misspelled"], typo["correct"])])
    intent = pd.read_csv(os.path.join(OUT, "intent_metrics.csv")).set_index("intent")
    full = summary.set_index("system").loc[FULL]
    n_intent = int(intent.loc["accuracy", "test_queries"])

    def n_test(e):
        return int((test["expected"] == e).sum())
    comp = pd.DataFrame([
        {"component": "SymSpell typo correction", "metric": "accuracy", "value": 100 * typo_acc,
         "test_size": len(typo), "business_kpi": "zero-result rate (typo queries), conversion"},
        {"component": "FastText intent classifier", "metric": "macro F1", "value": 100 * intent.loc["macro avg", "f1"],
         "test_size": n_intent, "business_kpi": "help questions answered, filter precision"},
        {"component": "FastText intent classifier", "metric": "accuracy", "value": 100 * intent.loc["accuracy", "f1"],
         "test_size": n_intent, "business_kpi": "help questions answered, filter precision"},
        {"component": "Hybrid retrieval + ranking", "metric": "nDCG@10", "value": 100 * full["NDCG_at_10"],
         "test_size": n_test("results"), "business_kpi": "CTR, conversion"},
        {"component": "Hybrid retrieval + ranking", "metric": "Precision@10", "value": 100 * full["Precision_at_10"],
         "test_size": n_test("results"), "business_kpi": "bounce rate"},
        {"component": "Relevance gate", "metric": "products we don't sell: honest empty page",
         "value": full["Out_of_catalog_honest_empty_pct"], "test_size": n_test("zero"),
         "business_kpi": "trust, demand signal for buyers"},
        {"component": "Help-question routing", "metric": "routed to a help page",
         "value": full["Help_questions_routed_pct"], "test_size": n_test("redirect"),
         "business_kpi": "support contacts avoided"},
        {"component": "Whole pipeline", "metric": "latency p95 (ms)", "value": full["P95_latency_ms"],
         "test_size": len(test), "business_kpi": "sub-30 ms requirement"},
    ]).round(2)
    comp.to_csv(os.path.join(OUT, "component_evaluation.csv"), index=False)
    print("\n", comp.to_string(index=False))

    make_charts(summary, fam, kpis, roi)
    print(f"\ndone in {time.time() - t_start:.0f}s")


def make_charts(summary, fam, kpis, roi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [LEGACY] + [n for n, _ in CUMULATIVE]
    s = summary.set_index("system").loc[names]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ax[0].barh(range(len(s)), s["NDCG_at_10"], color=["#9e9e9e"] + ["#4c78a8"] * (len(s) - 2) + ["#2e7d32"])
    ax[0].set_yticks(range(len(s)), [n.replace(" (", "\n(") for n in s.index], fontsize=8)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("nDCG@10 (answerable queries)")
    ax[0].set_title("Adding one component at a time")
    for i, v in enumerate(s["NDCG_at_10"]):
        ax[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax[1].barh(range(len(s)), s["Out_of_catalog_honest_empty_pct"], color="#f58518",
               label="Products we don't sell → honest empty page")
    ax[1].barh(range(len(s)), -s["Answerable_but_empty_pct"], color="#e45756", label="Answerable → empty page")
    ax[1].set_yticks(range(len(s)), [""] * len(s))
    ax[1].invert_yaxis()
    ax[1].axvline(0, color="black", lw=0.8)
    ax[1].set_xlabel("% of queries")
    ax[1].legend(loc="lower right", fontsize=8)
    ax[1].set_title("Empty pages: wrong (left) vs. right (right)")
    fig.suptitle("Offline evaluation, test split (real catalog, simulated queries)", fontsize=9, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eval_ablation.png"), dpi=130)
    plt.close(fig)

    f = fam.drop(columns=["measure", "n_queries"])
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(f))
    w = 0.8 / f.shape[1]
    colors = ["#9e9e9e", "#bab0ac", "#72b7b2", "#2e7d32"]
    for i, col in enumerate(f.columns):
        ax.bar(x + i * w, f[col], w, label=col, color=colors[i])
    ax.set_xticks(x + w * (f.shape[1] - 1) / 2, f.index, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("nDCG@10, or share answered correctly")
    ax.set_title("Quality by query family (test split)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eval_by_family.png"), dpi=130)
    plt.close(fig)

    k = kpis.set_index("system")
    metrics = ["ctr_pct", "bounce_rate_pct", "conversion_rate_pct", "zero_result_answerable_pct"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(metrics))
    for i, (name, color) in enumerate([(LEGACY, "#9e9e9e"), (FULL, "#2e7d32")]):
        bars = ax.bar(x + i * 0.38, k.loc[name, metrics].astype(float), 0.38, label=name, color=color)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
    ax.set_xticks(x + 0.19, ["CTR", "Bounce rate", "Conversion", "Zero results\n(answerable queries)"])
    ax.set_title("Business KPIs on the logged traffic (calibrated click model, simulated)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "business_kpis.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    a = business.ASSUMPTIONS
    months = np.arange(0, a["horizon_months"] + 1)
    for _, r in roi.iterrows():
        cum = -a["build_cost_usd"] + months * r["net_benefit_usd_per_month"]
        ax.plot(months, cum / 1e3, label=f"{r['scenario']} (payback {r['payback_months']} months)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Months after launch")
    ax.set_ylabel("Cumulative net benefit ($ thousand)")
    ax.set_title("ROI scenarios (assumption-driven projection)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "roi_scenarios.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
