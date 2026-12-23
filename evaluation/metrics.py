"""Offline IR metrics on graded relevance (0 = irrelevant, 1 = acceptable substitute, 2 = exact)."""
import math

import numpy as np


def precision_at_k(grades, k=10):
    """Share of the top-k results that are relevant (grade >= 1). Empty result list -> 0."""
    top = grades[:k]
    return float(np.mean(np.asarray(top) >= 1)) if len(top) else 0.0


def recall_at_k(grades, n_relevant, k=10):
    """Relevant results found in the top k, out of the most that could fit (min(|R|, k))."""
    if n_relevant == 0:
        return np.nan
    return float(np.sum(np.asarray(grades[:k]) >= 1) / min(n_relevant, k))


def reciprocal_rank(grades):
    for i, g in enumerate(grades, start=1):
        if g >= 1:
            return 1.0 / i
    return 0.0


def ndcg_at_k(grades, ideal_grades, k=10):
    """Graded nDCG with gain 2^g - 1 (exact matches count 3x a substitute)."""
    def dcg(gs):
        return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gs[:k], start=1))
    ideal = dcg(sorted(ideal_grades, reverse=True))
    return dcg(list(grades)) / ideal if ideal > 0 else 0.0


def paired_bootstrap(a, b, n=2000, seed=0):
    """Mean difference b - a with a 95% paired-bootstrap CI and a two-sided p-value (twice the smaller tail)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (b[idx] - a[idx]).mean(axis=1)
    return {"diff": float((b - a).mean()), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_value": float(min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))}
