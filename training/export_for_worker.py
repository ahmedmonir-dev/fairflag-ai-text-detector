"""
Export the linear model named in artifacts/models/WORKER for the Cloudflare Worker.

Writes:
  worker/model/model.json          vocabulary, IDF, SVM weights, scaler, calibration
  worker/test/parity_cases.json    texts + the scores Python gives for them;
                                   the Worker's tests must reproduce them

Usage (from the repo root):
  python training/export_for_worker.py            # write the files
  python training/export_for_worker.py --check    # fail if they are out of date
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_bundle import ModelBundle, read_current  # noqa: E402

MODELS_DIR = ROOT / "artifacts" / "models"
MODEL_JSON = ROOT / "worker" / "model" / "model.json"
PARITY_JSON = ROOT / "worker" / "test" / "parity_cases.json"
PARITY_TEXTS = ROOT / "tests" / "parity_texts.json"


def build_model_json(b: ModelBundle) -> dict:
    vocab_size = len(b.vectorizer.vocabulary_)
    terms = [None] * vocab_size
    for t, i in b.vectorizer.vocabulary_.items():
        terms[i] = t

    coef = b.svm.coef_.ravel()
    n_sel = len(b.selected_indices)
    # TF-IDF weights mapped back to vocabulary positions (sparse: only selected terms)
    order = np.argsort(b.selected_indices)
    idx = b.selected_indices[order]
    w = coef[:n_sel][order]
    keep = w != 0

    v = b.vectorizer
    assert v.sublinear_tf and v.norm == "l2" and v.ngram_range == (1, 2)
    assert v.token_pattern == r"(?u)\b\w\w+\b" and v.stop_words == "english"
    assert not v.lowercase and v.strip_accents is None

    return {
        "version": b.version,
        "stop_words": sorted(ENGLISH_STOP_WORDS),
        "vocab": terms,
        "idf": [float(x) for x in v.idf_],
        "coef_tfidf": {"idx": [int(i) for i in idx[keep]], "w": [float(x) for x in w[keep]]},
        "numeric": {
            "keep": list(b.card["numeric_keep"]),
            "mean": [float(x) for x in b.scaler.mean_],
            "scale": [float(x) for x in b.scaler.scale_],
            "weight": b.numeric_weight,
            "coef": [float(x) for x in coef[n_sel:]],
        },
        "intercept": float(b.svm.intercept_[0]),
        "calibration": ({"a": b.cal_a, "b": b.cal_b} if b.calibrated else None),
    }


def build_parity(b: ModelBundle) -> dict:
    texts = json.loads(PARITY_TEXTS.read_text(encoding="utf-8"))
    X = b.featurize(texts)
    scores = b.decision(X)
    probs = b.prob_ai(scores)
    return {
        "version": b.version,
        "cases": [
            {"text": t, "score": float(s), "prob_ai": float(p)}
            for t, s, p in zip(texts, scores, probs)
        ],
    }


def dump(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    bundle = ModelBundle.load(MODELS_DIR / read_current(MODELS_DIR, "WORKER"))
    outputs = {MODEL_JSON: dump(build_model_json(bundle)), PARITY_JSON: dump(build_parity(bundle))}

    if args.check:
        stale = [
            p
            for p, text in outputs.items()
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        if stale:
            sys.exit(
                "Out of date (run training/export_for_worker.py): "
                + ", ".join(str(p.relative_to(ROOT)) for p in stale)
            )
        print(f"Worker files match model {bundle.version}")
        return

    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(text.encode()) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
