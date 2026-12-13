"""
Independent check of the ground truth: a second judge labels search results, and we measure how often
it agrees with the automatic oracle (evaluation/oracle.py).

The second judge here is an AI (Claude), not a person: this is stated wherever the numbers are used.
It labelled every result from the query text and the product listing only, without seeing the
oracle's grade.

150 queries from the TEST split, top 5 results of the new pipeline each, in three sets of 50 matched to
the team members' areas:
    set 1  business & data       frequent queries, price and brand filters
    set 2  search intelligence   typos, glued words, synonyms (incl. held-out ones)
    set 3  system & evaluation   products we don't sell, help questions, long-tail queries

Rubric (the same scale as the oracle):
    2 relevant       the kind of product asked for, and every stated condition holds
                     (brand, colour, men/women, price limit, extra words like "waterproof")
    1 partly         right kind of product but a condition fails, or a close substitute
                     (earbuds for "headphones", a sneaker for "running shoes")
    0 not relevant   anything else
An empty result page is judged separately: was showing nothing the right answer? (yes / no)

Steps:
    python -m evaluation.label_check export   -> data/label_check/judgements.csv (ai_label column empty)
    ... labels are filled in ...
    python -m evaluation.label_check score    -> outputs/label_check_agreement.csv,
                                                  docs/label_check/disagreements.md
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from evaluation.common import DATA, OUT, ROOT, Grades, load_eval, load_products

LABEL_DIR = os.path.join(DATA, "label_check")
JUDGEMENTS = os.path.join(LABEL_DIR, "judgements.csv")
PAGES = os.path.join(LABEL_DIR, "empty_pages.csv")
TOP = 5
SEED = 7
SETS = {
    1: ("business & data", {"head": ["type", "phrase", "category", "gender_type", "color_type"],
                            "filters": ["price", "brand", "brand_type", "combo"]}),
    2: ("search intelligence", {"spelling": ["typo", "glued"], "wording": ["synonym", "synonym_heldout"]}),
    3: ("system & evaluation", {"unsold": ["out_of_catalog", "ooc_heldout"],
                                "help": ["service", "service_heldout"]}),
}


def choose_queries(test: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    picked = []

    def take(families, n, order="random", exclude=()):
        d = test[test["family"].isin(families) & ~test["query_id"].isin(exclude)]
        if order == "head":
            d = d.sort_values(["searches_in_log", "query_id"], ascending=[False, True])
        elif order == "tail":
            d = d.sort_values(["searches_in_log", "query_id"], ascending=[True, True])
        else:
            d = d.iloc[rng.permutation(len(d))]
        return d.head(n)

    s1 = pd.concat([take(SETS[1][1]["head"], 25, "head"), take(SETS[1][1]["filters"], 25)])
    s2 = pd.concat([take(["typo"], 20), take(["glued"], 10), take(["synonym"], 12), take(["synonym_heldout"], 8)])
    s3 = pd.concat([take(SETS[3][1]["unsold"], 20), take(SETS[3][1]["help"], 15)])
    used = set(s1["query_id"]) | set(s2["query_id"]) | set(s3["query_id"])
    s3 = pd.concat([s3, take(["phrase", "combo", "color_type", "brand_type"], 50 - len(s3), "tail", used)])
    for i, s in [(1, s1), (2, s2), (3, s3)]:
        picked.append(s.assign(label_set=i, member_area=SETS[i][0]))
    return pd.concat(picked, ignore_index=True)


def export():
    from app.search_engine import SearchEngine
    products = load_products()
    queries = choose_queries(load_eval("test"))
    engine = SearchEngine(products, data_dir=DATA)
    engine.build_index()
    p = engine.products.set_index("product_id")
    rows, pages = [], []
    for q in queries.itertuples(index=False):
        r = engine.search(q.query, top_k=TOP)
        if not r["products"]:
            pages.append({"label_set": q.label_set, "query_id": q.query_id, "query": q.query,
                          "system_answer": f"help page {r['redirect']}" if r["redirect"] else "no products shown",
                          "ai_says_empty_is_right": ""})
        for rank, prod in enumerate(r["products"], start=1):
            x = p.loc[prod["product_id"]]
            rows.append({"label_set": q.label_set, "member_area": q.member_area, "query_id": q.query_id,
                         "query": q.query, "rank": rank, "product_id": prod["product_id"], "title": x["title"],
                         "brand": x["brand"], "color": x["color"], "gender": x["gender"],
                         "price": x["price"], "category": x["category"], "ai_label": ""})
    os.makedirs(LABEL_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(JUDGEMENTS, index=False)
    pd.DataFrame(pages).to_csv(PAGES, index=False)
    print(f"{len(queries)} queries -> {len(rows)} product judgements, {len(pages)} empty pages")
    print(queries.groupby("label_set").size().to_string())


def cohen_kappa(a, b, labels):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == k) * np.mean(b == k) for k in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score():
    products = load_products()
    grades = Grades(products)
    spec = load_eval().set_index("query_id")["spec"]
    j = pd.read_csv(JUDGEMENTS)
    if j["ai_label"].isna().any():
        sys.exit(f"{j['ai_label'].isna().sum()} judgements still have no label")
    j["ai_label"] = j["ai_label"].astype(int)
    j["oracle_grade"] = [grades.of(spec[q], [pid])[0] for q, pid in zip(j["query_id"], j["product_id"])]

    rows = []
    for name, d in [("all sets", j)] + [(f"set {i} ({SETS[i][0]})", d) for i, d in j.groupby("label_set")]:
        rows.append({
            "judgements": name, "n": len(d), "queries": d["query_id"].nunique(),
            "exact_agreement_pct": 100 * np.mean(d["ai_label"] == d["oracle_grade"]),
            "cohen_kappa_3_grades": cohen_kappa(d["ai_label"], d["oracle_grade"], [0, 1, 2]),
            "relevant_or_not_agreement_pct": 100 * np.mean((d["ai_label"] >= 1) == (d["oracle_grade"] >= 1)),
            "cohen_kappa_relevant_or_not": cohen_kappa(d["ai_label"] >= 1, d["oracle_grade"] >= 1, [True, False]),
            "ai_precision_at_5_pct": 100 * np.mean(d["ai_label"] >= 1),
            "oracle_precision_at_5_pct": 100 * np.mean(d["oracle_grade"] >= 1),
        })
    agree = pd.DataFrame(rows).round(3)
    pages = pd.read_csv(PAGES)
    if len(pages):
        ok = pages["ai_says_empty_is_right"].astype(str).str.lower().eq("yes")
        agree.loc[len(agree)] = {"judgements": "empty pages: AI says right", "n": len(pages),
                                 "queries": len(pages), "exact_agreement_pct": round(100 * ok.mean(), 1)}
    agree.to_csv(os.path.join(OUT, "label_check_agreement.csv"), index=False)
    cm = pd.crosstab(j["ai_label"].rename("AI label"), j["oracle_grade"].rename("oracle grade"))
    cm.to_csv(os.path.join(OUT, "label_check_confusion.csv"))
    print(agree.to_string(index=False), "\n\n", cm.to_string())
    write_disagreements(j, pages)


def write_disagreements(j, pages):
    names = {0: "not relevant", 1: "partly", 2: "relevant"}
    d = j[j["ai_label"] != j["oracle_grade"]]
    lines = ["# Label check: where the AI judge and the oracle disagree", "",
             "Generated by `python -m evaluation.label_check score`. The second judge is an AI (Claude), not a",
             "person. It labelled each result from the query and the product listing only, without seeing the",
             "oracle's grade. Each member can read their own set and note who they side with.", ""]
    for i, s in d.groupby("label_set"):
        lines += [f"## Set {i}: {SETS[i][0]} ({len(s)} disagreements out of {(j['label_set'] == i).sum()} judgements)",
                  "", "| query | result | price | AI | oracle |", "|---|---|---|---|---|"]
        for r in s.itertuples(index=False):
            title = str(r.title).replace("|", "/")[:90]
            lines.append(f"| {r.query} | {title} | ${r.price:.2f} | {names[r.ai_label]} | {names[r.oracle_grade]} |")
        lines.append("")
    bad = pages[~pages["ai_says_empty_is_right"].astype(str).str.lower().eq("yes")] if len(pages) else pages
    if len(bad):
        lines += ["## Empty pages the AI judge thinks were wrong", "", "| set | query | system answer |",
                  "|---|---|---|"] + [f"| {r.label_set} | {r.query} | {r.system_answer} |"
                                      for r in bad.itertuples(index=False)] + [""]
    out = os.path.join(ROOT, "docs", "label_check")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "disagreements.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    {"export": export, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
