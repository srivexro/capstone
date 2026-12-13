"""
Phase 16 evaluation: legacy keyword search vs. the new pipeline, component ablations, embedding
comparison, business-KPI simulation and ROI scenarios.

Run:  python -m evaluation.run_evaluation          (≈5 minutes on a laptop CPU)
Writes CSVs + charts to outputs/ (eval_*, business_*, roi_*, powerbi_*).
"""
import json
import logging
import os
import time
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from app.search_engine import ALL_FEATURES, Features, SearchEngine  # noqa: E402
from evaluation import business  # noqa: E402
from evaluation.metrics import ndcg_at_k, paired_bootstrap, precision_at_k, reciprocal_rank, recall_at_k  # noqa: E402
from evaluation.oracle import LogQueryParser, catalog_attributes, grade  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "outputs")
K = 10

NONE = Features(spelling=False, intent_routing=False, filters=False, synonyms=False, dense=False,
                relevance_gate=False, relaxation=False, behavior=False)
LEGACY = "Legacy keyword search (BM25, any word)"
FULL = "Full pipeline (Sentence-Transformers)"
CUMULATIVE = [
    ("Lexical core (coverage ranking)", NONE),
    ("+ Spelling correction (SymSpell)", replace(NONE, spelling=True)),
    ("+ Intent routing & filters (FastText)", replace(NONE, spelling=True, intent_routing=True, filters=True)),
    ("+ Synonym expansion", replace(NONE, spelling=True, intent_routing=True, filters=True, synonyms=True)),
    ("+ Dense retrieval (Qdrant)", replace(ALL_FEATURES, relevance_gate=False, relaxation=False, behavior=False)),
    ("+ Relevance gate & relaxation", replace(ALL_FEATURES, behavior=False)),
    (FULL, ALL_FEATURES),
]
LEAVE_ONE_OUT = [(f"Full - {name}", replace(ALL_FEATURES, **{field: False}))
                 for name, field in [("spelling", "spelling"), ("filters", "filters"),
                                     ("synonyms", "synonyms"), ("dense retrieval", "dense"),
                                     ("relevance gate", "relevance_gate"), ("behaviour signal", "behavior")]]


class Judge:
    """Oracle grades over exactly the products the engine indexes."""

    def __init__(self, products, engine):
        attrs = catalog_attributes(products)
        self.attrs = attrs[attrs["product_id"].isin(set(engine.products["product_id"]))].reset_index(drop=True)
        self.pos = {pid: i for i, pid in enumerate(self.attrs["product_id"])}
        self._cache = {}

    def grades(self, spec_json):
        if spec_json not in self._cache:
            spec = json.loads(spec_json) if isinstance(spec_json, str) else spec_json
            self._cache[spec_json] = grade(self.attrs, spec) if spec else np.zeros(len(self.attrs), int)
        return self._cache[spec_json]

    def of(self, spec_json, ids):
        g = self.grades(spec_json)
        return [int(g[self.pos[i]]) for i in ids if i in self.pos]


def run_system(name, search_fn, eval_df, judge):
    rows = []
    for r in eval_df.itertuples(index=False):
        t0 = time.perf_counter()
        ids, redirect = search_fn(r.query)
        ms = (time.perf_counter() - t0) * 1000
        row = {"system": name, "query_id": r.query_id, "query": r.query, "family": r.family,
               "perturbation": r.perturbation, "expected": r.expected, "n_results": len(ids),
               "redirect": redirect, "latency_ms": ms}
        if r.expected == "results":
            g = judge.of(r.spec, ids)
            ideal = judge.grades(r.spec)
            row.update(precision_at_10=precision_at_k(g, K),
                       recall_at_10=recall_at_k(g, int((ideal >= 1).sum()), K),
                       mrr=reciprocal_rank(g), ndcg_at_10=ndcg_at_k(g, list(ideal), K),
                       exact_at_1=float(len(g) > 0 and g[0] == 2))
        elif r.expected == "zero":
            row["correct"] = float(len(ids) == 0)
        else:
            row["correct"] = float(redirect is not None and len(ids) == 0)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(per_query):
    out = []
    for name, d in per_query.groupby("system", sort=False):
        ans = d[d["expected"] == "results"]
        out.append({
            "system": name,
            "Precision_at_10": ans["precision_at_10"].mean(), "Recall_at_10": ans["recall_at_10"].mean(),
            "MRR": ans["mrr"].mean(), "NDCG_at_10": ans["ndcg_at_10"].mean(),
            "Exact_match_at_1_pct": 100 * ans["exact_at_1"].mean(),
            "Zero_Result_Rate_pct": 100 * (ans["n_results"] == 0).mean(),
            "Out_of_catalog_correct_zero_pct": 100 * d.loc[d["expected"] == "zero", "correct"].mean(),
            "Service_routed_pct": 100 * d.loc[d["expected"] == "redirect", "correct"].mean(),
            "Avg_Latency_ms": d["latency_ms"].mean(), "P95_Latency_ms": d["latency_ms"].quantile(0.95),
        })
    return pd.DataFrame(out).round(3)


def main():
    t_start = time.time()
    products = pd.read_csv(os.path.join(DATA, "products.csv"))
    eval_df = pd.read_csv(os.path.join(DATA, "eval_queries.csv"))
    eval_df = eval_df[eval_df["split"] == "test"].reset_index(drop=True)   # dev split was used for tuning
    print(f"eval set (test split): {len(eval_df)} queries")

    engine = SearchEngine(products, data_dir=DATA)
    engine.build_index()
    tfidf = SearchEngine(products, data_dir=DATA, embedding_backend="tfidf")
    tfidf.build_index()
    judge = Judge(products, engine)

    def legacy_fn(q, eng=engine):
        return eng.keyword_search(q, top_k=K)["product_id"].tolist(), None

    def pipeline_fn(features, eng=engine):
        def fn(q):
            r = eng.search(q, top_k=K, features=features)
            return [p["product_id"] for p in r["products"]], r["redirect"]
        return fn

    systems = [(LEGACY, legacy_fn)] + [(n, pipeline_fn(f)) for n, f in CUMULATIVE] + \
              [(n, pipeline_fn(f)) for n, f in LEAVE_ONE_OUT] + \
              [("Full pipeline (TF-IDF/LSA embeddings)", pipeline_fn(ALL_FEATURES, tfidf))]
    for q in eval_df["query"].head(20):   # warm-up
        engine.search(q)
        tfidf.search(q)
    per_query = pd.concat([run_system(n, fn, eval_df, judge) for n, fn in systems], ignore_index=True)
    per_query.to_csv(os.path.join(OUT, "evaluation_per_query.csv"), index=False)

    summary = summarise(per_query)
    summary.to_csv(os.path.join(OUT, "eval_summary.csv"), index=False)
    print("\n", summary.to_string(index=False))

    # ---- by perturbation / family (answerable queries)
    ans = per_query[per_query["expected"] == "results"]
    focus = [LEGACY, "Full pipeline (TF-IDF/LSA embeddings)", "Full - dense retrieval", FULL]
    by_pert = (ans[ans["system"].isin(focus)].pivot_table(index="perturbation", columns="system",
                                                           values="ndcg_at_10", aggfunc="mean")[focus])
    by_pert["n_queries"] = ans[ans["system"] == FULL].groupby("perturbation").size()
    by_pert.round(3).to_csv(os.path.join(OUT, "eval_by_perturbation.csv"))
    by_family = ans[ans["system"].isin([LEGACY, FULL])].pivot_table(
        index="family", columns="system", values="ndcg_at_10", aggfunc="mean")[[LEGACY, FULL]]
    by_family.round(3).to_csv(os.path.join(OUT, "eval_by_family.csv"))
    print("\nnDCG@10 by perturbation\n", by_pert.round(3).to_string())

    # ---- significance (paired bootstrap on answerable queries)
    def metric_vec(system, col):
        return ans[ans["system"] == system].sort_values("query_id")[col].to_numpy()
    sig = []
    for a, b in [(LEGACY, FULL), ("Full pipeline (TF-IDF/LSA embeddings)", FULL), ("Full - dense retrieval", FULL)]:
        for col in ["ndcg_at_10", "mrr", "precision_at_10"]:
            sig.append({"baseline": a, "treatment": b, "metric": col, **paired_bootstrap(metric_vec(a, col), metric_vec(b, col))})
    sig = pd.DataFrame(sig).round(4)
    sig.to_csv(os.path.join(OUT, "eval_significance.csv"), index=False)
    print("\n", sig.to_string(index=False))

    # ---- business KPIs on the historical traffic mix
    logs = pd.read_csv(os.path.join(DATA, "search_logs.csv")).dropna(subset=["query"]).drop_duplicates("search_id")
    target_ctr, target_conv = logs["clicked"].mean(), logs["purchased"].mean()
    traffic = logs["query"].value_counts()
    parser = LogQueryParser(judge.attrs)
    specs = {q: json.dumps(parser.parse(q) or {}, sort_keys=True) for q in traffic.index}
    service_q = {q for q in traffic.index if engine.search(q)["redirect"]}

    def traffic_grades(fn):
        return [judge.of(specs[q], fn(q)[0]) for q in traffic.index]

    legacy_g = traffic_grades(legacy_fn)
    alpha, beta = business.calibrate(legacy_g, traffic.values, target_ctr, target_conv)
    kpi_rows = []
    for name, fn in [(LEGACY, legacy_fn), ("Full pipeline (TF-IDF/LSA embeddings)", pipeline_fn(ALL_FEATURES, tfidf)),
                     (FULL, pipeline_fn(ALL_FEATURES))]:
        g = legacy_g if name == LEGACY else traffic_grades(fn)
        k = business.traffic_kpis(g, traffic.values, alpha, beta)
        answerable = np.array([judge.grades(specs[q]).max() > 0 for q in traffic.index])
        empty = np.array([len(x) == 0 for x in g])
        w = traffic.values
        k["zero_result_answerable"] = float(np.sum(w * (empty & answerable)) / w.sum())
        k["zero_result_unanswerable"] = float(np.sum(w * (empty & ~answerable)) / w.sum())
        k["junk_shown_for_unanswerable"] = float(np.sum(w * (~empty & ~answerable)) / w.sum())
        k["service_queries_routed_pct"] = 0.0 if name == LEGACY else \
            100 * traffic[list(service_q)].sum() / traffic.sum()
        kpi_rows.append({"system": name, **{kk: (100 * v if kk != "service_queries_routed_pct" else v)
                                           for kk, v in k.items()}})
    kpis = pd.DataFrame(kpi_rows).rename(columns={"ctr": "ctr_pct", "bounce_rate": "bounce_rate_pct",
                                                  "conversion_rate": "conversion_rate_pct",
                                                  "zero_result_rate": "zero_result_rate_pct",
                                                  "zero_result_answerable": "zero_result_answerable_pct",
                                                  "zero_result_unanswerable": "zero_result_honest_pct",
                                                  "junk_shown_for_unanswerable": "irrelevant_results_shown_pct"}).round(2)
    kpis["calibration"] = f"alpha={alpha:.3f}, beta={beta:.3f}; legacy matched to observed CTR " \
                          f"{100 * target_ctr:.1f}% and conversion {100 * target_conv:.1f}%"
    kpis.to_csv(os.path.join(OUT, "business_kpi_simulation.csv"), index=False)
    print("\n", kpis.drop(columns="calibration").to_string(index=False), "\n", kpis["calibration"].iloc[0])

    # ---- ROI
    clicks = pd.read_csv(os.path.join(DATA, "click_logs.csv"))
    bought = clicks[clicks["purchased"] == 1].merge(judge.attrs[["product_id", "price"]], on="product_id")
    aov = float(bought["price"].median())
    base_conv = kpis.loc[kpis["system"] == LEGACY, "conversion_rate_pct"].iloc[0] / 100
    full_conv = kpis.loc[kpis["system"] == FULL, "conversion_rate_pct"].iloc[0] / 100
    delta = full_conv - base_conv
    roi = business.roi_table(delta, aov)
    roi.to_csv(os.path.join(OUT, "roi_scenarios.csv"), index=False)
    sens = business.sensitivity(delta, aov)
    sens.to_csv(os.path.join(OUT, "roi_sensitivity.csv"), index=False)
    assumptions = pd.DataFrame(
        [{"assumption": k, "value": v} for k, v in business.ASSUMPTIONS.items()] +
        [{"assumption": "average_order_value_inr (median purchased price, click logs)", "value": round(aov)},
         {"assumption": "simulated_conversion_lift_pp", "value": round(100 * delta, 3)}] +
        [{"assumption": f"{s}: {k}", "value": v} for s, d in business.SCENARIOS.items() for k, v in d.items()])
    assumptions.to_csv(os.path.join(OUT, "roi_assumptions.csv"), index=False)
    print(f"\nAOV ₹{aov:,.0f}; simulated conversion lift {100 * delta:.2f} pp\n", roi.to_string(index=False))

    # ---- component accuracy + Power BI exports
    typo = pd.read_csv(os.path.join(DATA, "typo_test_set.csv"))
    from app.search_engine import normalize_text
    typo_acc = np.mean([engine.correct_query(m)[0] == normalize_text(c) for m, c in zip(typo["misspelled"], typo["correct"])])
    intent_acc = None
    test_path = os.path.join(OUT, "intent_test.txt")
    if engine.intent_model is not None and os.path.exists(test_path):
        _, prec, _ = engine.intent_model.test(test_path)
        intent_acc = prec
    comp = pd.DataFrame([
        {"component": "SymSpell typo correction", "metric": "Accuracy", "value_%": round(100 * typo_acc, 2), "test_set_size": len(typo)},
        {"component": "FastText intent classifier (quantized)", "metric": "Accuracy", "value_%": round(100 * intent_acc, 2) if intent_acc else None, "test_set_size": 94},
        {"component": "Service-query routing", "metric": "Routed correctly", "value_%": float(summary.loc[summary.system == FULL, "Service_routed_pct"].iloc[0]), "test_set_size": int((eval_df.expected == "redirect").sum())},
        {"component": "Out-of-catalog detection", "metric": "Correct zero results", "value_%": float(summary.loc[summary.system == FULL, "Out_of_catalog_correct_zero_pct"].iloc[0]), "test_set_size": int((eval_df.expected == "zero").sum())},
    ])
    comp.to_csv(os.path.join(OUT, "powerbi_component_evaluation.csv"), index=False)
    comp[["component", "metric", "value_%"]].rename(columns={"component": "model", "value_%": "value"}) \
        .to_csv(os.path.join(OUT, "powerbi_model_evaluation.csv"), index=False)
    summary.to_csv(os.path.join(OUT, "powerbi_model_evaluation_full.csv"), index=False)
    summary[summary["system"].isin([LEGACY, FULL])].to_csv(os.path.join(OUT, "powerbi_before_after_experiment.csv"), index=False)
    roi.to_csv(os.path.join(OUT, "powerbi_roi_scenarios.csv"), index=False)
    kpis.to_csv(os.path.join(OUT, "powerbi_business_kpis.csv"), index=False)

    make_charts(summary, by_pert, kpis, roi)
    print(f"\ndone in {time.time() - t_start:.0f}s")


def make_charts(summary, by_pert, kpis, roi):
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
    ax[0].set_title("Ablation: adding one component at a time")
    for i, v in enumerate(s["NDCG_at_10"]):
        ax[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax[1].barh(range(len(s)), s["Out_of_catalog_correct_zero_pct"], color="#f58518", label="Out-of-catalog → correct zero")
    ax[1].barh(range(len(s)), -s["Zero_Result_Rate_pct"], color="#e45756", label="Answerable → zero results")
    ax[1].set_yticks(range(len(s)), [""] * len(s))
    ax[1].invert_yaxis()
    ax[1].axvline(0, color="black", lw=0.8)
    ax[1].set_xlabel("% of queries")
    ax[1].legend(loc="lower right", fontsize=8)
    ax[1].set_title("Zero results: wrong (left) vs. correct (right)")
    fig.suptitle("SIMULATED / OFFLINE RESULTS on synthetic data", fontsize=9, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eval_ablation.png"), dpi=130)
    plt.close(fig)

    bp = by_pert.drop(columns="n_queries")
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(bp))
    w = 0.8 / bp.shape[1]
    colors = ["#9e9e9e", "#bab0ac", "#72b7b2", "#2e7d32"]
    for i, col in enumerate(bp.columns):
        ax.bar(x + i * w, bp[col], w, label=col, color=colors[i])
    ax.set_xticks(x + w * (bp.shape[1] - 1) / 2, bp.index)
    ax.set_ylabel("nDCG@10")
    ax.set_title("Ranking quality by query type (SIMULATED / OFFLINE)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eval_by_perturbation.png"), dpi=130)
    plt.close(fig)

    k = kpis.set_index("system")
    metrics = ["ctr_pct", "bounce_rate_pct", "conversion_rate_pct", "zero_result_answerable_pct"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(metrics))
    for i, (name, color) in enumerate([(LEGACY, "#9e9e9e"), (FULL, "#2e7d32")]):
        vals = k.loc[name, metrics].astype(float)
        bars = ax.bar(x + i * 0.38, vals, 0.38, label=name, color=color)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
    ax.set_xticks(x + 0.19, ["CTR", "Bounce rate", "Conversion", "Zero results\n(answerable queries)"])
    ax.set_title("Business KPIs on historical traffic (calibrated click model, SIMULATED)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "business_kpis.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    a = business.ASSUMPTIONS
    months = np.arange(0, a["horizon_months"] + 1)
    for _, r in roi.iterrows():
        cum = -a["build_cost_inr"] + months * r["net_benefit_inr_per_month"]
        ax.plot(months, cum / 1e5, label=f"{r['scenario']} (payback {r['payback_months']} mo)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Months after launch")
    ax.set_ylabel("Cumulative net benefit (₹ lakh)")
    ax.set_title("ROI scenarios (assumption-driven projection)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "roi_scenarios.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
