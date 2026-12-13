"""Search-log insights for the business dashboard.

    python -m evaluation.log_insights

Reads the simulated search log and writes three files to outputs/:

- log_kpis.csv                   baseline KPIs of the old search, straight from the log
- search_funnel.csv              searches -> results shown -> clicked -> purchased
- zero_result_recovery_log.csv   every query that returned nothing in the log, replayed through the new
                                 pipeline: why it failed and what happens to it now

The failure cause comes from the simulation truth (which family generated the query); the outcome comes from
the new pipeline, and "answered" is checked against the relevance oracle, so a page of unrelated products is
not counted as a recovery.
"""
import os
import time

import pandas as pd

from app.search_engine import SearchEngine
from evaluation.common import DATA, OUT, Grades, load_products

CAUSES = {
    "typo": "Spelling mistake",
    "glued": "Words stuck together",
    "synonym": "Everyday word the catalog doesn't use",
    "gender_type": "Filter combination too narrow",
    "color_type": "Filter combination too narrow",
    "combo": "Filter combination too narrow",
    "price": "Filter combination too narrow",
    "service": "Help question",
    "out_of_catalog": "Product we don't sell",
}


def outcome(res, grade_list, answerable):
    if res["redirect"]:
        return "sent to the help centre"
    if res["result_count"] == 0:
        return "honest 'not sold here'" if not answerable else "still empty (we sell it)"
    return "answered with relevant products" if max(grade_list) > 0 else "unrelated products shown"


def main():
    t0 = time.time()
    logs = pd.read_csv(os.path.join(DATA, "search_logs.csv")).dropna(subset=["query"])
    truth = pd.read_csv(os.path.join(DATA, "simulation_truth", "query_specs.csv")).set_index("query")

    ts = pd.to_datetime(logs["timestamp"])
    kpis = pd.DataFrame([
        ("searches", len(logs)),
        ("sessions", logs["session_id"].nunique()),
        ("distinct_queries", logs["query"].nunique()),
        ("first_day", ts.min().date().isoformat()),
        ("last_day", ts.max().date().isoformat()),
        ("zero_result_rate_pct", round(100 * (logs["result_count"] == 0).mean(), 2)),
        ("ctr_pct", round(100 * logs["clicked"].mean(), 2)),
        ("conversion_rate_pct", round(100 * logs["purchased"].mean(), 2)),
        ("purchases_per_click_pct", round(100 * logs["purchased"].sum() / max(logs["clicked"].sum(), 1), 2)),
    ], columns=["kpi", "value"])
    kpis.to_csv(os.path.join(OUT, "log_kpis.csv"), index=False)

    funnel = pd.DataFrame({
        "stage": ["Searches", "Results shown", "Clicked a product", "Purchased"],
        "count": [len(logs), int((logs["result_count"] > 0).sum()), int(logs["clicked"].sum()),
                  int(logs["purchased"].sum())],
    })
    funnel.to_csv(os.path.join(OUT, "search_funnel.csv"), index=False)

    zero = logs.loc[logs["result_count"] == 0, "query"].value_counts()
    engine = SearchEngine(load_products(), data_dir=DATA)
    engine.build_index()
    grades = Grades(engine.products)
    rows = []
    for query, freq in zero.items():
        spec = truth.loc[query, "spec"]
        family = truth.loc[query, "family"]
        res = engine.search(query, top_k=10)
        ids = [p["product_id"] for p in res["products"]]
        g = grades.of(spec, ids)
        answerable = grades.all(spec).max() > 0
        rows.append({
            "query": query, "frequency": int(freq), "family": family,
            "failure_cause": CAUSES.get(family, "Other"),
            "corrected_query": res["corrected_query"],
            "outcome": outcome(res, g if len(g) else [0], answerable),
            "top_result": res["products"][0]["title"][:90] if res["products"] else "",
            "redirect": res["redirect"] or "",
        })
    log = pd.DataFrame(rows).sort_values("frequency", ascending=False)
    log.to_csv(os.path.join(OUT, "zero_result_recovery_log.csv"), index=False)

    share = log.groupby("outcome")["frequency"].sum() / log["frequency"].sum() * 100
    print(kpis.to_string(index=False), "\n\n", funnel.to_string(index=False))
    print(f"\nzero-result searches in the log: {log['frequency'].sum():,} ({len(log):,} distinct queries)")
    print(share.round(1).to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
