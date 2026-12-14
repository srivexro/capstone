# 06 The system

The search pipeline (guides 03 and 04) is a piece of Python code. This guide covers what turns it into a service a
shop could run: an API, containers, monitoring and a dashboard. Notebook Phases 12 to 15.

```mermaid
flowchart LR
    W["Shop website"] -->|"GET /search?query=..."| API["FastAPI service<br/>(search pipeline inside)"]
    API <-->|vectors and filters| QD["Qdrant server"]
    API -->|counts| PR["Prometheus"]
    PR --> GR["Grafana<br/>live screen for operations"]
    API --> ST["Streamlit<br/>app for business users"]
    OUT["Offline evaluation<br/>outputs/*.csv"] --> ST
```

## FastAPI: the search service

**What an API is.** A fixed way for one program to ask another for something. The shop's website sends
`GET /search?query=lgo under 30` and gets back the results as JSON (structured text). The website doesn't need to
know how the search works inside.

**Why FastAPI.** A popular Python web framework. It checks every request against declared rules, and it writes the
API's documentation automatically (open `http://localhost:8000/docs` while the API runs: you can try queries there).

**The endpoints**

| Request | What it does |
|---|---|
| `GET /search?query=...&top_k=10` | the full search; also available as `POST /search` with a JSON body |
| `GET /search/baseline?query=...` | the old keyword search, for side-by-side comparison in the dashboard |
| `GET /health` | "are you ready?"; returns 503 until the index is built, about 20 seconds after start |
| `GET /metrics` | the counters Prometheus collects |
| `POST /index/rebuild` | rebuild the index; only allowed when the setting `ENV=dev` is on |

**Input checks.** An empty query, a query over 200 characters, or `top_k` outside 1 to 50 is refused with error 422
and a clear message. This protects the service from bad or abusive requests.

**Every answer explains itself:** the corrected query, the corrections, the intent, the filters, any filters dropped,
the recovery steps, the reason for an empty page (`service_query` or `out_of_catalog`) and the help page. Support
staff and merchandisers can see why a search behaved as it did.

Full reference: `docs/API.md`.

## Docker: running it anywhere

**What Docker is.** A tool that packs a program with everything it needs (Python, libraries, the model, the data)
into a "container" that runs the same way on any computer. "It worked on my laptop" stops being a problem.

**The containers** (`docker/docker-compose.yml`)

| Container | Port | Job |
|---|---|---|
| search-api | 8000 | the FastAPI service with the pipeline |
| qdrant | 6333, 6334 | the vector database server |
| frontend | 8501 | the Streamlit dashboard |
| prometheus | 9090 | collects the API's counters (monitoring profile) |
| grafana | 3000 | shows them live (monitoring profile) |
| elasticsearch | 9200 | optional keyword index (elasticsearch profile) |

Start everything with one command:

```
docker compose -f docker/docker-compose.yml --profile monitoring up --build
```

**Speed in Docker.** 600 logged searches were sent to the running stack (`python -m evaluation.replay_traffic`):

| Measure | Value |
|---|---|
| 95 of 100 searches answered within (pipeline) | 28.8 ms (target 30 ms) |
| Middle search (p50) | 22.3 ms |
| 95 of 100 including the network round trip | 33.3 ms |

**A real problem we fixed.** At first the Docker p95 was 78 ms. The maths libraries started one thread per processor
core for every tiny calculation, and coordinating those threads cost more than the calculation. Setting them to one
thread (`OMP_NUM_THREADS=1` and two similar settings) brought it down to 28.8 ms. This is a good viva story: it
shows we measured, found a cause and fixed it.

**Why the laptop figure differs.** On the laptop, p95 moves between about 25 and 38 ms depending on what else is
running. Quote the Docker figure: it measures the real service on its own.

## Prometheus and Grafana: monitoring

**Prometheus** asks the API for its counters every 15 seconds and stores them over time. **Grafana** draws them on
a live screen. Both start automatically, already set up, with the monitoring profile.

**What the API counts**

| Counter | Meaning |
|---|---|
| `search_requests_total` | searches received |
| `search_zero_result_total{reason}` | empty answers, split by reason: help question or not sold here |
| `search_recovery_applied_total` | searches the old search would have failed but the new one answered |
| `search_intent_total{intent}` | searches by kind |
| `search_engine_latency_seconds` | time inside the pipeline, as a histogram |

**The six Grafana panels:** searches per second, zero-result rate by reason, recovered searches as a share of all
searches, latency against the 30 ms target, the mix of search kinds, and the error rate.

**Why "by reason" matters.** A rise in "not sold here" is a business signal: shoppers want something new. A rise in
errors or latency is a technical problem. One combined number would hide the difference.

## Streamlit: the dashboard for business users

A web app (`streamlit run frontend/streamlit_app.py`, port 8501) with six pages:

| Page | What it shows |
|---|---|
| Overview | the problem, what was built, three headline numbers, real before-and-after searches |
| Try it | type a query: the steps the search took, and the old and new results side by side |
| Money | what happens to 100 searches, a payback calculator with sliders, the three scenarios, the riskiest assumption |
| Quality | the test results by kind of query, what each part adds, the AI check of the judge |
| Missed searches | why searches found nothing, what happens to them now, the unmet-demand list |
| Under the hood | live status lights, speed, the seven steps, the architecture diagram |

Every page starts in plain language. A "Detailed view" switch adds the technical charts and tables, and a Glossary
button explains each term. It uses the live API when it runs, and builds the search engine itself otherwise.

**Why Streamlit and Grafana, and not Power BI?** Problem Statement 13 names Grafana; the course asks for a front end
or dashboard. Neither mentions Power BI. Grafana serves operations (is the service healthy now?), Streamlit serves
the business (is it worth it, and does it work?). Both run in the same Docker stack and read live data, so nothing
has to be exported by hand.

## Tests and code quality

| Item | Where |
|---|---|
| 100 automated tests: API contract, query understanding, search behaviour, metrics and ROI maths | `tests/`, run with `pytest` |
| Python packages with versions | `requirements.txt` (API) and `frontend/requirements.txt` |
| API reference and the generated OpenAPI file | `docs/API.md`, `docs/openapi.json` |

The tests answer "how do you know it still works after a change?": every change is checked by running them.
