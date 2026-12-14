"""FastAPI contract: endpoints, validation, metrics."""


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["products_indexed"] > 0


def test_search_get(client):
    r = client.get("/search", params={"query": "lgo under 30", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["original_query"] == "lgo under 30"
    assert body["corrected_query"] == "lego under 30"
    assert 0 < len(body["products"]) <= 3
    assert body["latency_ms"] >= 0
    p = body["products"][0]
    assert p["price"] <= 30 and p["product_url"].startswith("https://www.amazon.com/")


def test_baseline_search(client):
    """The old keyword search finds nothing for a typo that the new pipeline fixes."""
    typo = client.get("/search/baseline", params={"query": "lgo under 30", "top_k": 3}).json()
    assert typo["result_count"] == 0 and typo["products"] == []
    plain = client.get("/search/baseline", params={"query": "lego", "top_k": 3}).json()
    assert plain["result_count"] > 0 and 0 < len(plain["products"]) <= 3
    assert "lego" in plain["products"][0]["title"].lower()
    assert client.get("/search/baseline", params={"query": "   "}).status_code == 422


def test_search_post_json_body(client):
    r = client.post("/search", json={"query": "black backpack for men", "top_k": 2})
    assert r.status_code == 200
    assert len(r.json()["products"]) <= 2


def test_service_query_redirect(client):
    body = client.get("/search", params={"query": "return policy"}).json()
    assert body["redirect"] == "/help/returns" and body["products"] == []


def test_validation_errors(client):
    assert client.get("/search").status_code == 422                                   # missing query
    assert client.get("/search", params={"query": ""}).status_code == 422
    assert client.get("/search", params={"query": "   "}).status_code == 422
    assert client.get("/search", params={"query": "x" * 201}).status_code == 422
    assert client.get("/search", params={"query": "shoes", "top_k": 0}).status_code == 422
    assert client.get("/search", params={"query": "shoes", "top_k": 51}).status_code == 422
    assert client.post("/search", json={"top_k": 5}).status_code == 422


def test_metrics_exposed(client):
    client.get("/search", params={"query": "lawn mower"})
    text = client.get("/metrics").text
    assert "search_requests_total" in text
    assert 'search_zero_result_total{reason="out_of_catalog"}' in text
    assert "search_engine_latency_seconds_bucket" in text


def test_index_rebuild_disabled_outside_dev(client, monkeypatch):
    monkeypatch.setenv("ENV", "prod")
    assert client.post("/index/rebuild").status_code == 403
    monkeypatch.delenv("ENV")
    assert client.post("/index/rebuild").status_code == 403     # closed unless ENV=dev is set


def test_openapi_documents_search(client):
    spec = client.get("/openapi.json").json()
    assert "/search" in spec["paths"]
    assert "SearchResponse" in spec["components"]["schemas"]
