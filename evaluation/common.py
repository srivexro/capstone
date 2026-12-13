"""Shared pieces of the evaluation: data loading, the grade lookup and per-query scoring."""
import json
import logging
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from evaluation.metrics import ndcg_at_k, precision_at_k, reciprocal_rank, recall_at_k  # noqa: E402
from evaluation.oracle import RelevanceJudge  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "outputs")
K = 10


def load_products():
    return pd.read_csv(os.path.join(DATA, "products.csv"), keep_default_na=False)


def load_eval(split=None):
    df = pd.read_csv(os.path.join(DATA, "eval_queries.csv"))
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


class Grades:
    """Oracle grades for exactly the products the engine indexes, cached per spec."""

    def __init__(self, products: pd.DataFrame):
        self.judge = RelevanceJudge(products)
        self.pos = {pid: i for i, pid in enumerate(products["product_id"])}
        self._cache = {}

    def all(self, spec_json: str) -> np.ndarray:
        if spec_json not in self._cache:
            self._cache[spec_json] = self.judge.grade(json.loads(spec_json))
        return self._cache[spec_json]

    def of(self, spec_json: str, ids) -> list:
        g = self.all(spec_json)
        return [int(g[self.pos[i]]) for i in ids if i in self.pos]


def score_query(row, ids, redirect, grades: Grades) -> dict:
    """Metrics for one query and one system's answer (ranked product ids + redirect)."""
    out = {"n_results": len(ids), "redirect": redirect}
    if row.expected == "results":
        g = grades.of(row.spec, ids)
        ideal = grades.all(row.spec)
        out.update(precision_at_10=precision_at_k(g, K),
                   recall_at_10=recall_at_k(g, int((ideal >= 1).sum()), K),
                   mrr=reciprocal_rank(g), ndcg_at_10=ndcg_at_k(g, list(ideal), K),
                   exact_at_1=float(len(g) > 0 and g[0] == 2),
                   irrelevant_share=float(np.mean(np.asarray(g) == 0)) if g else np.nan)
    elif row.expected == "zero":
        out["correct"] = float(len(ids) == 0)
    else:
        out["correct"] = float(redirect is not None and len(ids) == 0)
    return out


def run_system(name, search_fn, eval_df, grades: Grades) -> pd.DataFrame:
    rows = []
    for r in eval_df.itertuples(index=False):
        t0 = time.perf_counter()
        ids, redirect = search_fn(r.query)
        ms = (time.perf_counter() - t0) * 1000
        rows.append({"system": name, "query_id": r.query_id, "query": r.query, "family": r.family,
                     "expected": r.expected, "latency_ms": ms, **score_query(r, ids, redirect, grades)})
    return pd.DataFrame(rows)


def engine_fn(engine, features=None):
    def fn(q):
        r = engine.search(q, top_k=K, features=features)
        return [p["product_id"] for p in r["products"]], r["redirect"]
    return fn


def legacy_fn(engine):
    """The old keyword search: every word must match (AND), ranked by BM25. No help-page routing."""
    def fn(q):
        _, idx = engine.legacy.search(q, top_k=K)
        return engine.products["product_id"].iloc[idx].tolist(), None
    return fn
