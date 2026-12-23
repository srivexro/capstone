"""Evaluation package: IR metrics, relevance oracle, business/ROI model. No search index needed."""
import math

import numpy as np
import pandas as pd
import pytest

from evaluation import business, metrics, oracle


# ----------------------------------------------------------------------------- metrics
def test_precision_and_recall():
    g = [2, 0, 1, 0]
    assert metrics.precision_at_k(g, k=4) == 0.5
    assert metrics.precision_at_k([], k=10) == 0.0
    assert metrics.recall_at_k(g, n_relevant=4, k=4) == 0.5
    assert metrics.recall_at_k(g, n_relevant=50, k=4) == 0.5        # denominator capped at k
    assert math.isnan(metrics.recall_at_k(g, n_relevant=0))


def test_reciprocal_rank():
    assert metrics.reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank([0, 0]) == 0.0


def test_ndcg():
    assert metrics.ndcg_at_k([2, 1, 0], [2, 1, 0]) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([], [2, 2]) == 0.0
    assert metrics.ndcg_at_k([0, 0], []) == 0.0
    worse = metrics.ndcg_at_k([0, 1, 2], [2, 1, 0])
    assert 0 < worse < 1
    # exact matches are worth 3x a substitute (gain 2^g - 1)
    assert metrics.ndcg_at_k([1], [2]) == pytest.approx(1 / 3)


def test_paired_bootstrap_detects_improvement():
    rng = np.random.default_rng(1)
    a = rng.random(300)
    res = metrics.paired_bootstrap(a, a + 0.1)
    assert res["diff"] == pytest.approx(0.1)
    assert res["ci_low"] > 0 and res["p_value"] == 0.0


def test_paired_bootstrap_p_value_is_two_sided():
    """Swapping the two systems flips the sign of the difference but not the evidence for it."""
    rng = np.random.default_rng(1)
    a = rng.random(60)
    b = a + rng.normal(0.02, 0.1, 60)
    ab, ba = metrics.paired_bootstrap(a, b), metrics.paired_bootstrap(b, a)
    assert ab["p_value"] == ba["p_value"] and 0 < ab["p_value"] <= 1
    assert metrics.paired_bootstrap(a, a)["p_value"] == 1.0


# ----------------------------------------------------------------------------- oracle
@pytest.fixture(scope="module")
def judge(products):
    return oracle.RelevanceJudge(products)


def test_oracle_grades(judge, products):
    g = judge.grade({"type": "backpack", "color": "black", "price_max": 50})
    assert set(np.unique(g)) <= {0, 1, 2}
    exact = products[g == 2]
    assert len(exact) > 0
    assert (exact["color"].str.lower() == "black").all() and (exact["price"] <= 50).all()
    # some titles never say "backpack" ("Sling, Black"): the product type comes from the category
    assert exact["product_type"].str.contains("backpack").all()
    # grade 1: a backpack that misses a condition, or a related product
    assert (g == 1).sum() > 0


def test_oracle_constraint_violation_is_not_exact(judge):
    g = judge.grade({"type": "backpack", "price_max": 0.5})
    assert not (g == 2).any()


def test_oracle_out_of_catalog_and_service_are_irrelevant(judge):
    assert (judge.grade({"out_of_catalog": True, "keywords": ["lawn", "mower"]}) == 0).all()
    assert (judge.grade({"service": True}) == 0).all()


# ----------------------------------------------------------------------------- business model
def test_click_model_kpis_improve_with_relevance():
    bad = business.list_kpis([0] * 10, alpha=0.5, beta=0.1)
    good = business.list_kpis([2] * 10, alpha=0.5, beta=0.1)
    assert good[0] > bad[0] and good[1] > bad[1]


def test_break_even_lift_formula():
    a = business.ASSUMPTIONS
    lift_pp = business.break_even_lift(aov_usd=30, margin=0.1)
    contribution_12m = 12 * a["monthly_searches"] * (lift_pp / 100) * 30 * 0.1
    assert contribution_12m == pytest.approx(a["build_cost_usd"] + 12 * a["monthly_run_cost_usd"])


def test_roi_table_is_consistent():
    roi = business.roi_table(delta_conversion=0.02, aov_usd=30)
    assert list(roi["scenario"]) == list(business.SCENARIOS)
    assert roi["roi_12_months_pct"].is_monotonic_increasing          # conservative < base < optimistic
    base = roi.set_index("scenario").loc["Base"]
    assert base["payback_months"] == pytest.approx(
        business.ASSUMPTIONS["build_cost_usd"] / base["net_benefit_usd_per_month"], abs=0.01)


def test_roi_with_no_lift_never_pays_back():
    roi = business.roi_table(delta_conversion=0.0, aov_usd=30)
    assert (roi["payback_months"] == np.inf).all()
    assert (roi["roi_12_months_pct"] == -100).all()


def test_roi_with_no_costs_does_not_crash():
    """The dashboard calculator lets both costs go to $0."""
    a = dict(business.ASSUMPTIONS, build_cost_usd=0, monthly_run_cost_usd=0)
    roi = business.roi_table(delta_conversion=0.0236, aov_usd=30, assumptions=a)
    assert (roi["payback_months"] == 0).all() and (roi["roi_12_months_pct"] == np.inf).all()
    assert business.break_even_lift(30, 0.12, 12, a) == 0


def test_cohen_kappa():
    from evaluation.label_check import cohen_kappa
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2], [0, 1, 2]) == pytest.approx(1.0)
    # agreement no better than chance -> 0
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1], [0, 1]) == pytest.approx(0.0)


def test_eval_set_splits_are_disjoint_and_cover_every_family():
    from evaluation.common import load_eval
    df = load_eval()
    assert set(df["split"]) == {"dev", "test"}
    assert df["query"].is_unique
    per_family = df.groupby("family")["split"].nunique()
    assert (per_family == 2).all(), per_family[per_family < 2]
