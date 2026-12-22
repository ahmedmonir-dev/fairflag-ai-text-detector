"""Add two models' scores, each divided by its spread on validation texts.

Nothing is fitted beyond that spread. Costs both models' time and size.

    python -m model_comparison.combine linear_wc distilroberta_12k
"""

import argparse
import json

import numpy as np

from model_comparison.results import SCORES, save_scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs=2)
    ap.add_argument("--name", default="combined")
    args = ap.parse_args()
    models = args.models
    parts = [np.load(SCORES / f"{m}.npz") for m in models]
    metas = [json.loads((SCORES / f"{m}.json").read_text(encoding="utf-8")) for m in models]
    scores = {k: sum(p[k] / p["val"].std() for p in parts) for k in ("val", "test")}
    meta = {
        "combines": models,
        "train_rows": " + ".join(str(m["train_rows"]) for m in metas),
        "size_mb": round(sum(m["size_mb"] for m in metas), 1),
    }
    save_scores(args.name, scores, meta)


if __name__ == "__main__":
    main()
