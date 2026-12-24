"""Time a running server: /predict with real-length texts, then its answers under parallel load.

  python hosting/load_test.py                                   # http://127.0.0.1:8000
  python hosting/load_test.py https://<name>.onrender.com --requests 30 --users 3

Uses the texts in tests/parity_texts.json, so nothing private is sent.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TEXTS = Path(__file__).resolve().parents[1] / "tests" / "parity_texts.json"


def predict(url: str, text: str) -> float:
    """Milliseconds for one answer. Raises if it is not a 200."""
    body = json.dumps({"text": text}).encode()
    request = urllib.request.Request(
        f"{url}/predict", body, {"Content-Type": "application/json"}, method="POST"
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as r:
        r.read()
    return (time.perf_counter() - start) * 1000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--users", type=int, default=3, help="requests at the same time")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    texts = [t for t in json.loads(TEXTS.read_text("utf-8")) if 250 <= len(t) <= 20_000]
    texts = [texts[i % len(texts)] for i in range(args.requests)]
    predict(url, texts[0])  # wakes a sleeping server
    for users in (1, args.users):
        start = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            ms = list(pool.map(lambda t: predict(url, t), texts))
        rate = len(ms) / (time.perf_counter() - start)
        p50, p95 = np.percentile(ms, (50, 95))
        print(f"{users} at a time: p50 {p50:.0f} ms, p95 {p95:.0f} ms, {rate:.2f} requests/s")


if __name__ == "__main__":
    main()
