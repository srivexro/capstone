"""Send logged searches to the running API, so Grafana has live traffic to show.

    python -m evaluation.replay_traffic --n 600 --rate 10
    python -m evaluation.replay_traffic --api http://localhost:8000 --out outputs/monitoring_snapshot.csv

Queries are drawn from data/search_logs.csv in proportion to how often they were searched, so the mix of
typos, help questions and unsold products matches the log. Writes a small summary (count, zero-result
share by reason, latency percentiles as seen by the client and inside the pipeline) to --out.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import requests

from evaluation.common import DATA, OUT


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default=os.getenv("SEARCH_API_URL", "http://localhost:8000"))
    ap.add_argument("--n", type=int, default=600, help="number of searches to send")
    ap.add_argument("--rate", type=float, default=10, help="searches per second (0 = as fast as possible)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(OUT, "monitoring_snapshot.csv"))
    args = ap.parse_args()

    requests.get(f"{args.api}/health", timeout=5).raise_for_status()
    queries = pd.read_csv(os.path.join(DATA, "search_logs.csv"))["query"].dropna()
    sample = queries.sample(args.n, replace=True, random_state=args.seed).tolist()

    rows = []
    with requests.Session() as s:
        for i, q in enumerate(sample, 1):
            t0 = time.perf_counter()
            r = s.get(f"{args.api}/search", params={"query": q, "top_k": 10}, timeout=10).json()
            rows.append({"client_ms": 1000 * (time.perf_counter() - t0), "pipeline_ms": r["latency_ms"],
                         "result_count": r["result_count"], "reason": r["zero_result_reason"] or "",
                         "recovered": r["recovery_applied"]})
            if args.rate > 0:
                time.sleep(max(0.0, 1 / args.rate - (time.perf_counter() - t0)))
            if i % 100 == 0:
                print(f"  {i}/{args.n} sent")

    d = pd.DataFrame(rows)
    summary = pd.DataFrame([
        ("searches sent", len(d)),
        ("products returned (%)", round(100 * (d.result_count > 0).mean(), 1)),
        ("sent to help centre (%)", round(100 * (d.reason == "service_query").mean(), 1)),
        ("honest 'not sold here' (%)", round(100 * (d.reason == "out_of_catalog").mean(), 1)),
        ("recovered by the pipeline (%)", round(100 * d.recovered.mean(), 1)),
        ("pipeline latency p50 (ms)", round(np.percentile(d.pipeline_ms, 50), 1)),
        ("pipeline latency p95 (ms)", round(np.percentile(d.pipeline_ms, 95), 1)),
        ("client round trip p95 (ms)", round(np.percentile(d.client_ms, 95), 1)),
    ], columns=["measure", "value"])
    summary.to_csv(args.out, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
