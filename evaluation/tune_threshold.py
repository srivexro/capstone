"""
Tunes the relevance gate on the DEV split only.

The gate decides when the system should say "we don't sell this" instead of showing weak matches.
Two settings:
    semantic_threshold     how similar in meaning a product must be to count (dense retrieval)
    min_keyword_coverage   share of the query's words a keyword match must contain

The trade-off: a loose gate shows *something* for nearly every query (junk for products we don't sell);
a strict gate gives honest empty pages but starts refusing queries we could have answered.

Business rule used to choose:
    1. an answerable query may come back empty at most MAX_FALSE_ZERO of the time
       (every false empty page is a lost sale), then
    2. the most out-of-catalog queries answered with an honest empty page, then
    3. the best ranking quality (nDCG@10).

Run:  python -m evaluation.tune_threshold
Writes outputs/threshold_tuning_dev.csv and .png. Copy the selected values into app/search_engine.py.
"""
import os

import numpy as np
import pandas as pd

from app.search_engine import SearchEngine
from evaluation.common import DATA, OUT, Grades, engine_fn, load_eval, load_products, run_system

MAX_FALSE_ZERO = 0.01
THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
COVERAGES = [0.5, 0.67, 1.0]


def select(res: pd.DataFrame) -> pd.Series:
    ok = res[res["dev_answerable_but_empty_pct"] <= 100 * MAX_FALSE_ZERO]
    ok = ok if len(ok) else res
    return ok.sort_values(["dev_out_of_catalog_empty_pct", "dev_ndcg_at_10"], ascending=False).iloc[0]


def main():
    products = load_products()
    dev = load_eval("dev")
    engine = SearchEngine(products, data_dir=DATA)
    engine.build_index()
    grades = Grades(engine.products)

    rows = []
    for cov in COVERAGES:
        for th in THRESHOLDS:
            engine.semantic_threshold, engine.min_keyword_coverage = th, cov
            d = run_system("tuning", engine_fn(engine), dev, grades)
            ans = d[d["expected"] == "results"]
            rows.append({"min_keyword_coverage": cov, "semantic_threshold": th,
                         "dev_ndcg_at_10": ans["ndcg_at_10"].mean(),
                         "dev_precision_at_10": ans["precision_at_10"].mean(),
                         "dev_answerable_but_empty_pct": 100 * (ans["n_results"] == 0).mean(),
                         "dev_out_of_catalog_empty_pct": 100 * d.loc[d["expected"] == "zero", "correct"].mean()})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows).round(4)
    best = select(res)
    res["selected"] = (res["semantic_threshold"] == best["semantic_threshold"]) & \
                      (res["min_keyword_coverage"] == best["min_keyword_coverage"])
    res.to_csv(os.path.join(OUT, "threshold_tuning_dev.csv"), index=False)
    print(f"\nselected: SEMANTIC_THRESHOLD = {best['semantic_threshold']}, "
          f"MIN_KEYWORD_COVERAGE = {best['min_keyword_coverage']}  ({len(dev)} dev queries)")
    plot(res, best)


def plot(res, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res[res["min_keyword_coverage"] == best["min_keyword_coverage"]]
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(r["semantic_threshold"], r["dev_ndcg_at_10"], "o-", color="#2e7d32", label="nDCG@10 (answerable)")
    ax1.set_xlabel("semantic similarity threshold")
    ax1.set_ylabel("nDCG@10")
    ax2 = ax1.twinx()
    ax2.plot(r["semantic_threshold"], r["dev_out_of_catalog_empty_pct"], "s--", color="#f58518",
             label="products we don't sell: honest empty page (%)")
    ax2.plot(r["semantic_threshold"], r["dev_answerable_but_empty_pct"], "^--", color="#e45756",
             label="answerable but empty (%)")
    ax2.set_ylabel("% of queries")
    ax1.axvline(best["semantic_threshold"], color="gray", ls=":")
    fig.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0.1, 0.15))
    ax1.set_title(f"Relevance gate tuned on the dev split (keyword coverage {best['min_keyword_coverage']})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "threshold_tuning_dev.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
