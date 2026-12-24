# inference_svm.py
"""
Inference for the AI vs Human text detector (Python / Flask path).

Serves the model version named in artifacts/models/CURRENT (override with the
MODEL_VERSION environment variable, for example to roll back to v2). The
bundle is loaded once and reused for every request. v3 can also
answer "Not sure"; v1 and v2 always choose a side.

Run directly for a quick check:
    python inference_svm.py "some text to classify"
"""

import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

from combined_bundle import CombinedBundle
from model_bundle import ModelBundle, read_current

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "artifacts" / "models"))
LABELS = {1: "AI-generated", 0: "Human-written", None: "Not sure"}

# Limits of every page and API that takes a text.
MIN_TEXT_CHARS = 250
MAX_TEXT_CHARS = 20_000  # about 3,000 words


def load_version(version: str) -> ModelBundle | CombinedBundle:
    """Load a saved version, whichever kind of model it is."""
    path = MODELS_DIR / version
    card = json.loads((path / "model_card.json").read_text(encoding="utf-8"))
    kind = CombinedBundle if card.get("type") == "combined" else ModelBundle
    return kind.load(path)


@lru_cache(maxsize=1)
def load_bundle() -> ModelBundle | CombinedBundle:
    version = os.environ.get("MODEL_VERSION") or read_current(MODELS_DIR)
    bundle = load_version(version)
    logger.info(
        "Model %s loaded: version %s, %s",
        bundle.name,
        bundle.version,
        "calibrated" if bundle.calibrated else "uncalibrated",
    )
    return bundle


def model_info() -> dict:
    b = load_bundle()
    return {"model": b.name, "model_version": b.version, "calibrated": b.calibrated}


def predict_text(text: str) -> tuple[int | None, str, float, float | None, float]:
    """
    Returns:
      pred        -> 0/1 (1 = AI-generated), or None when the model is not sure
      label       -> human-readable label
      score       -> raw model score (higher = more likely AI)
      confidence  -> probability of the predicted class (calibrated from v2 on), None when not sure
      prob_ai     -> probability of AI, always given: under "not sure" it shows the lean
    """
    label, score, prob_ai = load_bundle().predict(text)
    confidence = {1: prob_ai, 0: 1.0 - prob_ai, None: None}[label]
    return label, LABELS[label], score, confidence, prob_ai


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample = " ".join(sys.argv[1:]) or input("Enter your text:\n\n")
    pred, label, score, confidence, prob_ai = predict_text(sample)
    sure = (
        f", {prob_ai:.0%} AI, not a verdict"
        if confidence is None
        else f", confidence {confidence * 100:.2f}%"
    )
    print(f"{label}  (score {score:.4f}{sure})")
