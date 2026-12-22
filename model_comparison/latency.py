"""Time every model on the same 200 texts, one at a time, on this machine's CPU.

Run it with nothing else running. Adds the times to data/comparison/v4/scores/<name>.json.

    python -m model_comparison.latency
"""

import argparse
import json
import os
import time
from collections.abc import Callable

import joblib
import numpy as np

from model_comparison.data import OUT, SEED, load
from model_comparison.linear import CurrentRecipe, ServedBundle  # noqa: F401 (needed to unpickle)
from model_comparison.results import SCORES


def scorer(name: str, meta: dict) -> Callable[[list[str]], np.ndarray]:
    if name == "served_v2":
        return ServedBundle("v2").decision_function
    if "base_model" not in meta:
        return joblib.load(OUT / "models" / f"{name}.joblib").decision_function
    import torch
    from transformers import AutoTokenizer

    from model_comparison import transformer as t

    torch.set_num_threads(os.cpu_count() or 1)
    base = meta["base_model"]
    if meta["settings"]["mode"] in ("train", "saved"):
        base = OUT / "models" / name
        model = t.TwoLabel(base)
    elif base.startswith("desklib/"):
        model = t.Desklib(base)
    else:
        model = t.TwoLabel(base)
    tok, length = AutoTokenizer.from_pretrained(base), meta["settings"]["max_len"]
    return lambda texts: t.score(model, tok, texts, length)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", help="time just these models")
    only = ap.parse_args().only
    texts = list(load("test").sample(200, random_state=SEED)["text"])
    for path in sorted(SCORES.glob("*.json")):
        if only and path.stem not in only:
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        if "combines" in meta or path.stem.endswith("_on_v3"):  # sum of parts, or already timed
            continue
        score = scorer(path.stem, meta)
        score(texts[:3])
        ms = []
        for text in texts:
            t0 = time.perf_counter()
            score([text])
            ms.append((time.perf_counter() - t0) * 1000)
        meta["latency_ms_p50"], meta["latency_ms_p95"] = (
            round(float(np.percentile(ms, q)), 1) for q in (50, 95)
        )
        path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(path.stem, meta["latency_ms_p50"], meta["latency_ms_p95"])


if __name__ == "__main__":
    main()
