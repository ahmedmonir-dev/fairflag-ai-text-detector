# model_bundle.py
"""
One versioned model = one folder under artifacts/models/<version>/:

    vectorizer.joblib      TfidfVectorizer (vocabulary + IDF, fit on the train split)
    selected_indices.npy   columns kept by chi-squared selection (into the vocabulary)
    scaler.joblib          StandardScaler over the NUMERIC_KEEP features (train split only)
    svm.joblib             LinearSVC
    model_card.json        version, parameters, calibration, metrics, data fingerprint

artifacts/models/CURRENT holds the name of the version the API serves, so a
rollback is a one-line change. artifacts/models/WORKER names the version of the
Cloudflare Worker, which can only run the linear models in this file. Versions
with a transformer are loaded by combined_bundle.py.

Training (training/train.py), serving (inference_svm.py) and the export for the
Cloudflare Worker (training/export_for_worker.py) all build features through
ModelBundle.featurize, so the three can't drift apart.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from joblib import dump, load
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from preprocess_utils import NUMERIC_COLS, clean_text, compute_numeric_features

# The 7 stylistic features the model uses, in this order.
NUMERIC_KEEP = [
    "stopword_ratio",
    "stopword_count",
    "sentence_count",
    "unique_words",
    "punct_ratio",
    "type_token_ratio",
    "avg_word_len",
]
_KEEP_IDX = [NUMERIC_COLS.index(f) for f in NUMERIC_KEEP]


def numeric_features(raw_texts: Sequence[str]) -> np.ndarray:
    """(n, 7) array of the kept stylistic features, computed from raw text."""
    return np.vstack([compute_numeric_features(t)[_KEEP_IDX] for t in raw_texts])


def read_current(models_dir: Path, pointer: str = "CURRENT") -> str:
    return (Path(models_dir) / pointer).read_text(encoding="utf-8").strip()


class ModelBundle:
    name = "linear_svm_combo"

    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        selected_indices: np.ndarray,
        scaler: StandardScaler,
        svm: LinearSVC,
        card: dict,
    ) -> None:
        self.vectorizer = vectorizer
        self.selected_indices = np.asarray(selected_indices, dtype=np.int64)
        self.scaler = scaler
        self.svm = svm
        self.card = card
        self.numeric_weight = float(card["numeric_weight"])
        cal = card.get("calibration") or {}
        self.cal_a = cal.get("a")
        self.cal_b = cal.get("b")

    # ---------- persistence ----------

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        path = Path(path)
        card = json.loads((path / "model_card.json").read_text(encoding="utf-8"))
        bundle = cls(
            vectorizer=load(path / "vectorizer.joblib"),
            selected_indices=np.load(path / "selected_indices.npy"),
            scaler=load(path / "scaler.joblib"),
            svm=load(path / "svm.joblib"),
            card=card,
        )
        bundle._check()
        return bundle

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        dump(self.vectorizer, path / "vectorizer.joblib")
        np.save(path / "selected_indices.npy", self.selected_indices)
        dump(self.scaler, path / "scaler.joblib")
        dump(self.svm, path / "svm.joblib")
        (path / "model_card.json").write_text(json.dumps(self.card, indent=2), encoding="utf-8")

    def _check(self):
        expected = len(self.selected_indices) + len(NUMERIC_KEEP)
        if self.svm.n_features_in_ != expected:
            raise RuntimeError(
                f"Model expects {self.svm.n_features_in_} features, "
                f"bundle builds {expected}. Artifacts do not match."
            )
        if self.scaler.n_features_in_ != len(NUMERIC_KEEP):
            raise RuntimeError("Scaler does not match NUMERIC_KEEP.")

    @property
    def version(self) -> str:
        return self.card["version"]

    @property
    def calibrated(self) -> bool:
        return self.cal_a is not None

    # ---------- features and scores ----------

    def featurize(
        self, raw_texts: Sequence[str], cleaned_texts: Sequence[str] | None = None
    ) -> csr_matrix:
        """
        raw_texts: original texts (stylistic features need them).
        cleaned_texts: optional, pass when already cleaned to save time.
        """
        if cleaned_texts is None:
            cleaned_texts = [clean_text(t) for t in raw_texts]
        X_tfidf = self.vectorizer.transform(cleaned_texts)[:, self.selected_indices]
        num = self.scaler.transform(numeric_features(raw_texts)) * self.numeric_weight
        return hstack([X_tfidf, csr_matrix(num)], format="csr")

    def decision(self, X: csr_matrix) -> np.ndarray:
        """SVM margin: positive = AI."""
        return self.svm.decision_function(X)

    def prob_ai(self, scores: ArrayLike) -> np.ndarray:
        """
        Probability that the text is AI-generated.
        Calibrated models use Platt scaling: P = 1 / (1 + exp(a * score + b)).
        Uncalibrated (v1) falls back to the old sigmoid of the margin.
        """
        scores = np.asarray(scores, dtype=float)
        if self.calibrated:
            return 1.0 / (1.0 + np.exp(self.cal_a * scores + self.cal_b))
        return 1.0 / (1.0 + np.exp(-scores))

    def predict(self, raw_text: str) -> tuple[int, float, float]:
        """Returns (label 0/1, score, prob_ai) for one text."""
        score = float(self.decision(self.featurize([raw_text]))[0])
        p = float(self.prob_ai([score])[0])
        # Label from the probability, so the label and the confidence never disagree.
        label = int(p >= 0.5) if self.calibrated else int(score > 0)
        return label, score, p
