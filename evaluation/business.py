"""
From ranking quality to business KPIs, and from KPIs to ROI.

1. Click model (position-based, the standard model in click-log research):
       P(examine rank r)          = 0.85^(r-1)
       P(click | examined, grade) = alpha × {0: 0.0625, 1: 0.4375, 2: 1.0}
       P(buy   | clicked,  grade) = beta  × {0: 0.0,    1: 0.4,    2: 1.0}
   For one result list, in closed form:
       CTR        = 1 - Π_r (1 - exam_r · click_g)
       Conversion = 1 - Π_r (1 - exam_r · click_g · buy_g)
       Bounce     = 1 - CTR (a zero-result page always bounces)
   alpha and beta are *calibrated*: the legacy engine, replayed on the historical search log,
   must reproduce the CTR and conversion actually observed in that log. The same parameters are
   then applied to the new system's result lists for the same queries.

2. ROI: incremental orders = monthly searches × Δconversion × realisation factor, valued at
   average order value × contribution margin, against build and run costs. Every assumption sits
   in ASSUMPTIONS / SCENARIOS below and is exported alongside the results.
"""
import numpy as np
import pandas as pd

EXAM_DECAY = 0.85
CLICK_SHAPE = {0: 0.0625, 1: 0.4375, 2: 1.0}
BUY_SHAPE = {0: 0.0, 1: 0.4, 2: 1.0}


def list_kpis(grades, alpha, beta, k=10):
    """Expected CTR and conversion for one ranked list of relevance grades."""
    if len(grades) == 0:
        return 0.0, 0.0
    exam = EXAM_DECAY ** np.arange(min(k, len(grades)))
    g = np.asarray(grades[:k], dtype=int)
    pc = np.clip(alpha * np.vectorize(CLICK_SHAPE.get)(g), 0, 1)
    pb = np.clip(beta * np.vectorize(BUY_SHAPE.get)(g), 0, 1)
    ctr = 1 - np.prod(1 - exam * pc)
    conv = 1 - np.prod(1 - exam * pc * pb)
    return float(ctr), float(conv)


def traffic_kpis(grade_lists, weights, alpha, beta):
    w = np.asarray(weights, float)
    vals = np.array([list_kpis(g, alpha, beta) for g in grade_lists])
    ctr = float(np.average(vals[:, 0], weights=w))
    conv = float(np.average(vals[:, 1], weights=w))
    zero = float(np.average([len(g) == 0 for g in grade_lists], weights=w))
    return {"ctr": ctr, "bounce_rate": 1 - ctr, "conversion_rate": conv, "zero_result_rate": zero}


def calibrate(grade_lists, weights, target_ctr, target_conv):
    """Bisection for alpha (matches CTR), then beta (matches conversion)."""
    def solve(fn, target, lo=1e-4, hi=1 / max(CLICK_SHAPE.values())):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
        return (lo + hi) / 2
    alpha = solve(lambda a: traffic_kpis(grade_lists, weights, a, 1.0)["ctr"], target_ctr, hi=1.0)
    beta = solve(lambda b: traffic_kpis(grade_lists, weights, alpha, b)["conversion_rate"], target_conv, hi=1.0)
    return alpha, beta


# ----------------------------------------------------------------------------------- ROI
ASSUMPTIONS = {
    # platform: a mid-size US online store, ~165k searches a day
    "monthly_searches": 5_000_000,
    # one-time build: a small team (ML, backend, data) for about three months + integration, QA, A/B test (USD)
    "build_cost_usd": 60_000,
    # monthly run: API servers + Qdrant + monitoring (~$1.5k) + part-time upkeep and relevance tuning (~$3.5k)
    "monthly_run_cost_usd": 5_000,
    "discount_rate_annual": 0.10,
    "horizon_months": 36,
}
SCENARIOS = {
    # realisation: share of the offline-simulated conversion lift assumed to show up in live use
    # (live A/B tests usually show smaller gains than offline simulations; some shoppers would
    # have found the product by browsing anyway).
    # margin: contribution margin on the extra sales.
    # Cautious set chosen by the team: 10% / 25% / 50%.
    "Conservative": {"realisation": 0.10, "contribution_margin": 0.08},
    "Base": {"realisation": 0.25, "contribution_margin": 0.12},
    "Optimistic": {"realisation": 0.50, "contribution_margin": 0.15},
}
# The less cautious set considered earlier (25% / 50% / 50%), reported alongside for comparison.
ALTERNATIVE_REALISATION = {"Conservative": 0.25, "Base": 0.50, "Optimistic": 0.50}


def break_even_lift(aov_usd, margin, months=12, assumptions=ASSUMPTIONS):
    """Conversion lift (percentage points of searches) needed to recover all costs within `months`."""
    a = assumptions
    cost = a["build_cost_usd"] + months * a["monthly_run_cost_usd"]
    return 100 * cost / (months * a["monthly_searches"] * aov_usd * margin)


def roi_table(delta_conversion, aov_usd, assumptions=ASSUMPTIONS, scenarios=SCENARIOS):
    a = assumptions
    r_m = (1 + a["discount_rate_annual"]) ** (1 / 12) - 1
    rows = []
    for name, s in scenarios.items():
        orders = a["monthly_searches"] * delta_conversion * s["realisation"]
        revenue = orders * aov_usd
        contribution = revenue * s["contribution_margin"]
        net_monthly = contribution - a["monthly_run_cost_usd"]
        payback = a["build_cost_usd"] / net_monthly if net_monthly > 0 else np.inf
        months = np.arange(1, a["horizon_months"] + 1)
        npv = float(np.sum(net_monthly / (1 + r_m) ** months) - a["build_cost_usd"])
        first_year_cost = a["build_cost_usd"] + 12 * a["monthly_run_cost_usd"]
        # no cost at all (possible in the dashboard calculator): the return is unbounded, not a crash
        roi_12m = (12 * contribution - first_year_cost) / first_year_cost if first_year_cost > 0 else np.inf
        rows.append({
            "scenario": name, "realisation_of_offline_lift": s["realisation"],
            "contribution_margin": s["contribution_margin"],
            "incremental_orders_per_month": round(orders),
            "incremental_revenue_usd_per_month": round(revenue),
            "incremental_contribution_usd_per_month": round(contribution),
            "net_benefit_usd_per_month": round(net_monthly),
            "payback_months": round(payback, 2),
            "break_even_lift_pp_12m": round(break_even_lift(aov_usd, s["contribution_margin"], 12, a), 3),
            "roi_12_months_pct": round(100 * roi_12m, 1),
            f"npv_{a['horizon_months']}m_usd": round(npv),
        })
    return pd.DataFrame(rows)


def sensitivity(delta_conversion, aov_usd, base="Base"):
    """12-month ROI when each driver moves -50% / +50% around the base scenario."""
    s0, a0 = SCENARIOS[base], ASSUMPTIONS
    rows = []
    for driver in ["monthly_searches", "delta_conversion", "aov_usd", "contribution_margin", "realisation",
                   "monthly_run_cost_usd", "build_cost_usd"]:
        for mult in (0.5, 1.5):
            a, s, dc, aov = dict(a0), dict(s0), delta_conversion, aov_usd
            if driver in a:
                a[driver] *= mult
            elif driver in s:
                s[driver] = min(1.0, s[driver] * mult)
            elif driver == "delta_conversion":
                dc *= mult
            else:
                aov *= mult
            r = roi_table(dc, aov, a, {base: s}).iloc[0]
            rows.append({"driver": driver, "change": f"{int((mult - 1) * 100):+d}%",
                         "roi_12_months_pct": r["roi_12_months_pct"], "payback_months": r["payback_months"]})
    return pd.DataFrame(rows)
