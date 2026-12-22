"""
One-off: repackage the original (v1) artifacts into the versioned bundle format.

The math is unchanged:
- the 15-column StandardScaler is cut down to the 7 columns the model uses
  (StandardScaler treats each column independently, so the numbers are identical)
- the chi-squared term list becomes indices into the vectorizer vocabulary

Already run: the result is artifacts/models/v1. The original files it reads
(artifacts/tfidf_vectorizer_small.pkl, numeric_scaler.pkl, tfidf_selected_terms.csv,
models/linear_svm_combo.joblib) were removed afterwards and are in git history
(commit d109166). To rerun, restore them with:
    git checkout d109166 -- artifacts
Then, from the repo root:  python training/package_v1.py
"""

import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_bundle import NUMERIC_KEEP, ModelBundle  # noqa: E402
from preprocess_utils import NUMERIC_COLS  # noqa: E402

OLD = ROOT / "artifacts"
OUT = OLD / "models" / "v1"


def main() -> None:
    vectorizer = load(OLD / "tfidf_vectorizer_small.pkl")
    scaler15 = load(OLD / "numeric_scaler.pkl")
    svm = load(OLD / "models" / "linear_svm_combo.joblib")
    terms = pd.read_csv(OLD / "tfidf_selected_terms.csv")["term"].astype(str)
    selected = np.array([vectorizer.vocabulary_[t] for t in terms], dtype=np.int64)

    keep = [NUMERIC_COLS.index(f) for f in NUMERIC_KEEP]
    scaler7 = copy.deepcopy(scaler15)
    scaler7.mean_ = scaler15.mean_[keep]
    scaler7.var_ = scaler15.var_[keep]
    scaler7.scale_ = scaler15.scale_[keep]
    scaler7.n_features_in_ = len(keep)

    card = {
        "version": "v1",
        "description": "Original model (Fundamentals of ML course project), repackaged.",
        "numeric_keep": NUMERIC_KEEP,
        "numeric_weight": 0.30,
        "calibration": None,
        "svm_params": {
            k: (v if not isinstance(v, np.generic) else v.item())
            for k, v in svm.get_params().items()
        },
        "sklearn_version": sklearn.__version__,
        "known_issues": [
            "Numeric scaler was fit on all rows, including the test split (small leakage).",
            "Confidence is a sigmoid of the SVM margin, not a calibrated probability.",
        ],
        "source_sha256": hashlib.sha256(
            (OLD / "models" / "linear_svm_combo.joblib").read_bytes()
        ).hexdigest(),
    }
    ModelBundle(vectorizer, selected, scaler7, svm, card).save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
