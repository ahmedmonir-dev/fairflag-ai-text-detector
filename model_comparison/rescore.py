"""Bring models from the v3 comparison into this one, so both use the same cuts.

Scores them on this dataset's validation split. The test sets are the same files,
which is checked by hash, so their test scores are copied. v3-trained models get
the suffix _on_v3. A public detector keeps its name.

    python -m model_comparison.rescore linear_wc distilroberta_12k fakespot_public
"""

import argparse
import json

import numpy as np

from model_comparison.data import OUT, load
from model_comparison.linear import CurrentRecipe, ServedBundle  # noqa: F401 (to unpickle)
from model_comparison.results import save_scores

OLD = OUT.parent / "v3"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+")
    names = ap.parse_args().models
    old, new = (
        json.loads((d / "manifest.json").read_text(encoding="utf-8"))["splits"] for d in (OLD, OUT)
    )
    if old["test"]["sha256"] != new["test"]["sha256"]:
        raise SystemExit("The test sets differ, so old test scores can't be reused.")
    val = list(load("val")["text"])
    # A group may never be in one dataset's training split and the other's validation split.
    seen = set(load("val")["text"]) & set(load_old_train())
    if seen:
        raise SystemExit(f"{len(seen)} validation texts were in the v3 training split.")
    for name in names:
        meta = json.loads((OLD / "scores" / f"{name}.json").read_text(encoding="utf-8"))
        scores = dict(np.load(OLD / "scores" / f"{name}.npz"))
        scores["val"] = score(name, meta, val)
        trained = "base_model" not in meta or meta["settings"]["mode"] == "train"
        save_scores(f"{name}_on_v3" if trained else name, scores, meta | {"scored_from": str(OLD)})
        print(name, "done", flush=True)


def load_old_train() -> list[str]:
    import pandas as pd

    return list(pd.read_parquet(OLD / "train.parquet")["text"])


def score(name: str, meta: dict, texts: list[str]) -> np.ndarray:
    if "base_model" not in meta:
        import joblib

        return joblib.load(OLD / "models" / f"{name}.joblib").decision_function(texts)
    from transformers import AutoTokenizer

    from model_comparison import transformer as t

    own = meta["settings"]["mode"] == "train"
    base = OLD / "models" / name if own else meta["base_model"]
    model = t.TwoLabel(base).to(t.DEVICE)
    return t.score(model, AutoTokenizer.from_pretrained(base), texts, meta["settings"]["max_len"])


if __name__ == "__main__":
    main()
