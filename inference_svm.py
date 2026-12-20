# inference_svm.py
"""
SVM inference for the AI vs Human text detector.

The artifacts (TF-IDF vectorizer, numeric scaler, Linear SVM and the list of
chi-squared selected terms) are loaded once, the first time they are needed,
and reused for every request.

Run directly for a quick check:
    python inference_svm.py "some text to classify"
"""

import hashlib
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from scipy.sparse import csr_matrix, hstack

from preprocess_utils import NUMERIC_COLS, clean_text, compute_numeric_features

logger = logging.getLogger(__name__)

# ======== PATHS ========
# Resolved from this file's folder, so the app works whatever the working
# directory is. ARTIFACTS_DIR can point somewhere else (for example a mounted
# disk with a newer model).
PROJECT_ROOT = Path(__file__).resolve().parent
ART = Path(os.environ.get("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
MODEL_DIR = ART / "models"

TFIDF_PATH = ART / "tfidf_vectorizer_small.pkl"
SCALER_PATH = ART / "numeric_scaler.pkl"
MODEL_PATH = MODEL_DIR / "linear_svm_combo.joblib"
TFIDF_SELECTED_TERMS_PATH = ART / "tfidf_selected_terms.csv"

MODEL_NAME = "linear_svm_combo"

# Same 7 numeric features used in TFIDF.py
NUMERIC_KEEP = [
    "stopword_ratio",
    "stopword_count",
    "sentence_count",
    "unique_words",
    "punct_ratio",
    "type_token_ratio",
    "avg_word_len",
]

NUMERIC_WEIGHT = 0.30  # same weighting as TFIDF.py


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_artifacts():
    """Load every artifact once and return them in a dict."""
    logger.info("Loading model artifacts from %s", ART)
    vectorizer = load(TFIDF_PATH)
    scaler = load(SCALER_PATH)
    clf = load(MODEL_PATH)

    numeric_index_map = {name: i for i, name in enumerate(NUMERIC_COLS)}
    selected_numeric_indices = [numeric_index_map[f] for f in NUMERIC_KEEP]

    selected_terms = (
        pd.read_csv(TFIDF_SELECTED_TERMS_PATH)["term"].astype(str).tolist()
    )
    vocab = vectorizer.vocabulary_
    tfidf_selected_indices = [vocab[t] for t in selected_terms if t in vocab]
    missing = len(selected_terms) - len(tfidf_selected_indices)
    if missing:
        logger.warning("%d selected terms are missing from the vocabulary", missing)

    expected = len(tfidf_selected_indices) + len(selected_numeric_indices)
    if getattr(clf, "n_features_in_", expected) != expected:
        raise RuntimeError(
            f"Model expects {clf.n_features_in_} features, "
            f"pipeline builds {expected}. Artifacts do not match."
        )

    # Short fingerprint of the model file, so logs and /health say exactly
    # which model answered.
    model_version = _file_sha256(MODEL_PATH)[:12]
    logger.info(
        "Model %s loaded: %d TF-IDF terms + %d numeric features, version %s",
        MODEL_NAME,
        len(tfidf_selected_indices),
        len(selected_numeric_indices),
        model_version,
    )

    return {
        "vectorizer": vectorizer,
        "scaler": scaler,
        "clf": clf,
        "tfidf_selected_indices": tfidf_selected_indices,
        "selected_numeric_indices": selected_numeric_indices,
        "model_version": model_version,
    }


def model_info() -> dict:
    a = load_artifacts()
    return {"model": MODEL_NAME, "model_version": a["model_version"]}


# ======== FEATURE PIPELINE ========
def featurize_texts(text_list):
    """
    Convert raw texts into the final feature matrix:
    TF-IDF (20,000 chi-squared selected terms) + 7 weighted numeric features.
    """
    a = load_artifacts()
    cleaned = [clean_text(t) for t in text_list]

    X_tfidf = a["vectorizer"].transform(cleaned)[:, a["tfidf_selected_indices"]]

    # compute_numeric_features cleans the text itself and needs the RAW text
    # for the uppercase features (passing cleaned text made upper_count 0).
    raw_numeric = np.vstack([compute_numeric_features(t) for t in text_list])
    scaled_numeric = a["scaler"].transform(raw_numeric)
    selected_numeric = scaled_numeric[:, a["selected_numeric_indices"]] * NUMERIC_WEIGHT

    return hstack([X_tfidf, csr_matrix(selected_numeric)], format="csr")


def predict_text(text):
    """
    Returns:
      pred        -> 0/1 (1 = AI-generated)
      label       -> human-readable label
      score       -> SVM margin (positive = AI)
      confidence  -> sigmoid of the margin. This is a squashed margin, not a
                     calibrated probability.
    """
    a = load_artifacts()
    X = featurize_texts([text])

    score = float(a["clf"].decision_function(X)[0])
    pred = int(a["clf"].predict(X)[0])

    prob_ai = 1.0 / (1.0 + np.exp(-score))
    confidence = float(prob_ai if pred == 1 else 1.0 - prob_ai)

    label = "AI-generated" if pred == 1 else "Human-written"
    return pred, label, score, confidence


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample = " ".join(sys.argv[1:]) or input("Enter your text:\n\n")
    pred, label, score, confidence = predict_text(sample)
    print(f"{label}  (score {score:.4f}, confidence {confidence * 100:.2f}%)")
