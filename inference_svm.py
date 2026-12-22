# inference_svm.py
"""
SVM inference for the AI vs Human text detector (Python / Flask path).

Serves the model version named in artifacts/models/CURRENT (override with the
MODEL_VERSION environment variable, for example to roll back to v1). The
bundle is loaded once and reused for every request.

Run directly for a quick check:
    python inference_svm.py "some text to classify"
"""

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

from model_bundle import ModelBundle, read_current

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "artifacts" / "models"))
MODEL_NAME = "linear_svm_combo"


@lru_cache(maxsize=1)
def load_bundle() -> ModelBundle:
    version = os.environ.get("MODEL_VERSION") or read_current(MODELS_DIR)
    bundle = ModelBundle.load(MODELS_DIR / version)
    logger.info(
        "Model %s loaded: version %s, %s",
        MODEL_NAME,
        bundle.version,
        "calibrated" if bundle.calibrated else "uncalibrated",
    )
    return bundle


def model_info() -> dict:
    b = load_bundle()
    return {"model": MODEL_NAME, "model_version": b.version, "calibrated": b.calibrated}


def predict_text(text: str) -> tuple[int, str, float, float]:
    """
    Returns:
      pred        -> 0/1 (1 = AI-generated)
      label       -> human-readable label
      score       -> SVM margin (positive = AI)
      confidence  -> probability of the predicted class (calibrated from v2 on)
    """
    label, score, prob_ai = load_bundle().predict(text)
    confidence = prob_ai if label == 1 else 1.0 - prob_ai
    name = "AI-generated" if label == 1 else "Human-written"
    return label, name, score, confidence


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample = " ".join(sys.argv[1:]) or input("Enter your text:\n\n")
    pred, label, score, confidence = predict_text(sample)
    print(f"{label}  (score {score:.4f}, confidence {confidence * 100:.2f}%)")
