"""Shared fixtures. The search index is built once per test session (~20 seconds with cached
Sentence-Transformers embeddings, a few minutes the first time; set EMBEDDING_BACKEND=tfidf for a
fast run without the model)."""
import logging
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)
os.environ.setdefault("DATA_DIR", DATA_DIR)
logging.disable(logging.WARNING)


@pytest.fixture(scope="session")
def products():
    return pd.read_csv(os.path.join(DATA_DIR, "products.csv"), keep_default_na=False)


@pytest.fixture(scope="session")
def engine(products):
    from app.search_engine import SearchEngine
    eng = SearchEngine(products, data_dir=DATA_DIR)
    eng.build_index()
    return eng


@pytest.fixture(scope="session")
def client(engine):
    """API client sharing the session engine (the app's startup hook, which would build a
    second index, is not run)."""
    from fastapi.testclient import TestClient
    import app.main as main
    main.engine = engine
    return TestClient(main.app)
