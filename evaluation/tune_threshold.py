"""
Tunes the semantic relevance gate (SEMANTIC_THRESHOLD) on the DEV split only.

Trade-off: a low threshold returns *something* for almost every query (good recall on unusual
wording, but junk for products we don't sell); a high threshold refuses weak matches (honest
"out of catalog" answers, but more false zero-result pages).

Rule: pick the threshold with the best dev nDCG@10 on answerable queries, subject to correctly
answering at least 80% of dev out-of-catalog queries with zero results.

Run:  python -m evaluation.tune_threshold
"""
import logging
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from app.search_engine import SearchEngine  # noqa: E402
from evaluation.metrics import ndcg_at_k  # noqa: E402
from evaluation.run_evaluation import DATA, OUT, Judge  # noqa: E402

MIN_OOC_ACCURACY = 0.80
GRID = np.round(np.arange(0.30, 0.575, 0.025), 3)


def main():
    products = pd.read_csv(os.path.join(DATA, "products.csv"))
    dev = pd.read_csv(os.path.join(DATA, "eval_queries.csv"))
    dev = dev[dev["split"] == "dev"]
    engine = SearchEngine(products, data_dir=DATA)
    engine.build_index()
    judge = Judge(products, engine)
    ans, ooc = dev[dev["expected"] == "results"], dev[dev["expected"] == "zero"]

    rows = []
    for t in GRID:
        engine.semantic_threshold = float(t)
        nd, zero = [], []
        for r in ans.itertuples(index=False):
            ids = engine.search_ids(r.query)
            nd.append(ndcg_at_k(judge.of(r.spec, ids), list(judge.grades(r.spec))))
            zero.append(len(ids) == 0)
        ooc_ok = [len(engine.search_ids(q)) == 0 for q in ooc["query"]]
        rows.append({"threshold": t, "dev_ndcg_at_10": np.mean(nd), "dev_false_zero_pct": 100 * np.mean(zero),
                     "dev_out_of_catalog_correct_pct": 100 * np.mean(ooc_ok)})
        print(rows[-1])
    res = pd.DataFrame(rows).round(4)
    ok = res[res["dev_out_of_catalog_correct_pct"] >= 100 * MIN_OOC_ACCURACY]
    best = ok.loc[ok["dev_ndcg_at_10"].idxmax()] if len(ok) else res.loc[res["dev_ndcg_at_10"].idxmax()]
    res["selected"] = res["threshold"] == best["threshold"]
    res.to_csv(os.path.join(OUT, "threshold_tuning_dev.csv"), index=False)
    print(f"\nselected SEMANTIC_THRESHOLD = {best['threshold']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(res["threshold"], res["dev_ndcg_at_10"], "o-", color="#2e7d32", label="nDCG@10 (answerable)")
    ax1.set_xlabel("semantic similarity threshold")
    ax1.set_ylabel("nDCG@10")
    ax2 = ax1.twinx()
    ax2.plot(res["threshold"], res["dev_out_of_catalog_correct_pct"], "s--", color="#f58518",
             label="out-of-catalog correctly empty (%)")
    ax2.plot(res["threshold"], res["dev_false_zero_pct"], "^--", color="#e45756", label="answerable but empty (%)")
    ax2.set_ylabel("% of queries")
    ax1.axvline(best["threshold"], color="gray", ls=":")
    fig.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0.1, 0.15))
    ax1.set_title("Relevance-gate threshold, tuned on the dev split")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "threshold_tuning_dev.png"), dpi=130)


if __name__ == "__main__":
    main()
