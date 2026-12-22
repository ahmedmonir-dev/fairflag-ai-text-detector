"""Train or load the linear candidates and score the frozen texts.

served_v2  : artifacts/models/v2 as it is. Its training rows include copies of
             these val and test essays, so only its out-of-domain scores are fair.
svm_recipe : the same recipe, retrained on this split. The fair baseline.
linear_wc  : words with stop words and punctuation (1-2) plus character 3-5-grams.

  python -m model_comparison.linear svm_recipe
"""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from model_bundle import ModelBundle, numeric_features
from model_comparison.data import OUT, ROOT, SEED, load
from model_comparison.results import save_scores

MODELS = OUT / "models"
CHOICES = ("served_v2", "svm_recipe", "linear_wc")


class CurrentRecipe:
    """The features and settings of training/train.py, fitted on another split."""

    def fit(self, texts: list[str], y: np.ndarray) -> "CurrentRecipe":
        from training.train import CHI2_TOPK, NUMERIC_WEIGHT, SVM_PARAMS, VECT_PARAMS

        self.weight = NUMERIC_WEIGHT
        self.words = make_pipeline(TfidfVectorizer(**VECT_PARAMS), SelectKBest(chi2, k=CHI2_TOPK))
        x = self.words.fit_transform(texts, y)
        num = numeric_features(texts)
        self.scaler = StandardScaler().fit(num)
        self.svm = LinearSVC(**SVM_PARAMS).fit(self._join(x, num), y)
        return self

    def _join(self, x: csr_matrix, num: np.ndarray) -> csr_matrix:
        return hstack([x, csr_matrix(self.scaler.transform(num) * self.weight)], format="csr")

    def decision_function(self, texts: list[str]) -> np.ndarray:
        return self.svm.decision_function(
            self._join(self.words.transform(texts), numeric_features(texts))
        )


class ServedBundle:
    def __init__(self, version: str) -> None:
        self.bundle = ModelBundle.load(ROOT / "artifacts" / "models" / version)

    def decision_function(self, texts: list[str]) -> np.ndarray:
        return self.bundle.decision(self.bundle.featurize(texts))


def word_char_model() -> object:
    shared = dict(lowercase=False, min_df=5, max_df=0.95, sublinear_tf=True, dtype=np.float32)
    return make_pipeline(
        make_union(
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=100_000,
                token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                **shared,
            ),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=100_000, **shared),
        ),
        LinearSVC(C=1.0, random_state=SEED),
    )


def single_text_latency(score: object, texts: list[str]) -> list[float]:
    score(texts[:1])
    out = []
    for t in texts:
        t0 = time.perf_counter()
        score([t])
        out.append((time.perf_counter() - t0) * 1000)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=CHOICES)
    name = ap.parse_args().name
    t0 = time.time()
    if name == "served_v2":
        model = ServedBundle("v2")
        folder = ROOT / "artifacts" / "models" / "v2"
        size = sum(f.stat().st_size for f in folder.iterdir())
    else:
        train = load("train")
        model = CurrentRecipe() if name == "svm_recipe" else word_char_model()
        model.fit(list(train["text"]), train["label"].to_numpy())
        MODELS.mkdir(parents=True, exist_ok=True)
        path = Path(MODELS / f"{name}.joblib")
        joblib.dump(model, path, compress=3)
        size = path.stat().st_size
    fit_s = time.time() - t0
    frames = {s: load(s) for s in ("val", "test", "ood")}
    scores = {s: model.decision_function(list(d["text"])) for s, d in frames.items()}
    latency = single_text_latency(model.decision_function, list(frames["test"]["text"][:200]))
    save_scores(
        name,
        scores,
        {
            "train_seconds": round(fit_s, 1) if name != "served_v2" else None,
            "size_mb": round(size / 1e6, 1),
            "latency_ms_p50": round(float(np.percentile(latency, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(latency, 95)), 2),
            "latency_device": "CPU",
        },
    )
    print(name, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
