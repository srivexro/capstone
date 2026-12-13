"""
Train the FastText intent classifier (the "what kind of search is this?" step).

Input : data/query_intent_labels.csv   query -> intent (from data/generate_search_logs.py)
        data/simulation_truth/query_specs.csv   which clean query each typo came from
Output: models/fasttext_intent.ftz     quantized model used by the API (~1-2 MB)
        models/fasttext_intent.bin     full model (large, not in git)
        outputs/intent_train.txt, outputs/intent_test.txt   FastText-format splits
        outputs/intent_metrics.csv     accuracy, precision, recall and F1 per intent + macro average
        outputs/intent_confusion.csv   confusion matrix on the test split

The intents:
    product_search            "running shoes", "sony headphones", "toys"
    brand_search              "lego"
    attribute_search          "black backpack", "sandals for women", "womens clothing"
    price_filter              "backpack under 40"
    non_product_service_query "track my order"

Text: exactly what the engine gives the classifier: the spelling-corrected query with the brand
replaced by "brandname" (SearchEngine.intent_text), so it learns "brandname headphones" ->
product_search instead of memorising brand names.

Split: 80% train / 20% test, grouped by the clean query, so "wathc" and "watch" always fall on the
same side; otherwise the test would partly check memory instead of generalisation.

Run:  python app/train_intent.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from app.search_engine import normalize_text  # noqa: E402

SEED = 42
OVERSAMPLE_RARE = 5
PARAMS = dict(epoch=35, lr=0.7, wordNgrams=2, dim=50, minCount=1, loss="softmax", thread=1, seed=SEED,
              bucket=100_000)   # word-pair hash table: 100k slots is plenty for ~700 words (full model ~25 MB)


def main():
    import fasttext
    data, out, models = (os.path.join(ROOT, d) for d in ("data", "outputs", "models"))
    os.makedirs(out, exist_ok=True)
    labels = pd.read_csv(os.path.join(data, "query_intent_labels.csv"))
    truth = pd.read_csv(os.path.join(data, "simulation_truth", "query_specs.csv"))
    labels = labels.merge(truth[["query", "clean_query"]], on="query", how="left")
    labels["clean_query"] = labels["clean_query"].fillna(labels["query"])
    # build only the engine's query-understanding part (no embeddings needed)
    from app.search_engine import SearchEngine
    engine = SearchEngine(pd.read_csv(os.path.join(data, "products.csv"), keep_default_na=False), data_dir=data)
    engine._build_synonyms()
    engine._build_symspell()

    def engine_text(q):
        corrected, _ = engine.correct_query(normalize_text(q))
        constraints, _ = engine.extract_constraints(corrected)
        return engine.intent_text(corrected, constraints)

    labels["text"] = labels["query"].map(engine_text)

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(split.split(labels, groups=labels["clean_query"]))
    train, test = labels.iloc[train_idx], labels.iloc[test_idx]

    def write(df, path):
        with open(path, "w", encoding="utf-8") as f:
            for text, intent in zip(df["text"], df["intent"]):
                f.write(f"__label__{intent} {text}\n")

    train_path, test_path = os.path.join(out, "intent_train.txt"), os.path.join(out, "intent_test.txt")
    # help questions are rare (about 40 phrasings): repeat them so the model doesn't ignore the class
    rare = train[train["intent"] == "non_product_service_query"]
    train_fit = pd.concat([train] + [rare] * (OVERSAMPLE_RARE - 1)).sample(frac=1, random_state=SEED)
    write(train_fit, train_path)
    write(test, test_path)

    model = fasttext.train_supervised(input=train_path, **PARAMS)
    model.save_model(os.path.join(models, "fasttext_intent.bin"))
    # quantized production model: much smaller, practically the same accuracy
    # qnorm=False: compressing vector lengths too (qnorm=True) wrecked the "brandname" token (F1 0.95 -> 0)
    model.quantize(input=train_path, retrain=True, qnorm=False, cutoff=50_000, thread=1)
    ftz = os.path.join(models, "fasttext_intent.ftz")
    model.save_model(ftz)

    pred = [model.predict(t)[0][0].replace("__label__", "") for t in test["text"]]
    report = classification_report(test["intent"], pred, output_dict=True, zero_division=0)
    rows = [{"intent": k, "precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"],
             "test_queries": int(v["support"])}
            for k, v in report.items() if isinstance(v, dict) and k not in ("weighted avg",)]
    metrics = pd.DataFrame(rows).round(4)
    metrics.loc[metrics["intent"] == "macro avg", "test_queries"] = len(test)
    metrics = pd.concat([metrics, pd.DataFrame([{"intent": "accuracy", "f1": round(report["accuracy"], 4),
                                                 "test_queries": len(test)}])], ignore_index=True)
    metrics.to_csv(os.path.join(out, "intent_metrics.csv"), index=False)
    order = sorted(labels["intent"].unique())
    cm = pd.DataFrame(confusion_matrix(test["intent"], pred, labels=order), index=order, columns=order)
    cm.to_csv(os.path.join(out, "intent_confusion.csv"))

    print(f"train {len(train):,} queries, test {len(test):,} queries "
          f"(grouped by clean query; {labels['clean_query'].nunique():,} groups)")
    print(f"quantized model: {os.path.getsize(ftz) / 1e6:.1f} MB")
    print(metrics.to_string(index=False))
    print("\nconfusion matrix (rows = true intent, columns = predicted):")
    print(cm.to_string())


if __name__ == "__main__":
    main()
