# combined_bundle.py
"""
A linear model and a fine-tuned transformer that vote together, as one versioned model
in artifacts/models/<version>/:

    linear.joblib          TF-IDF on words and characters + LinearSVC
    config.json, tokenizer.json, tokenizer_config.json
    model.safetensors      the transformer's weights. Too large for Git, so they are not
                           committed: model_card.json holds their SHA-256
    model_card.json        version, spreads, cuts, calibration, metrics, data fingerprint

The score is the sum of both models' scores, each divided by its spread on validation
texts. Above the upper cut the answer is "AI-generated", below the lower cut
"Human-written", and in between "Not sure". The cuts come from validation texts too.

Needs requirements-transformer.txt.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import ArrayLike

from data_pipeline.text import normalise

LINEAR = "linear.joblib"
WEIGHTS = "model.safetensors"


class CombinedBundle:
    name = "linear_plus_transformer"

    def __init__(self, linear: object, transformer: object, tokenizer: object, card: dict) -> None:
        import torch

        self.linear = linear
        self.transformer = transformer.eval()
        self.tokenizer = tokenizer
        self.card = card
        self.human_cut = float(card["cuts"]["human"])
        self.ai_cut = float(card["cuts"]["ai"])
        self.cal_a = float(card["calibration"]["a"])
        self.cal_b = float(card["calibration"]["b"])
        # bfloat16 is several times faster where the CPU supports it and very slow elsewhere.
        self.fast = "AVX512" in torch.backends.cpu.get_cpu_capability()

    @classmethod
    def load(cls, path: str | Path) -> "CombinedBundle":
        path = Path(path)
        card = json.loads((path / "model_card.json").read_text(encoding="utf-8"))
        weights = path / WEIGHTS
        if not weights.exists():
            raise RuntimeError(
                f"{weights} is missing. The weights are too large for Git: copy the file there, "
                "or serve an older model with MODEL_VERSION=v2."
            )
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != card["weights_sha256"]:
                raise RuntimeError(f"{weights} is not the file described in model_card.json.")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(
                f"Model {card['version']} needs: pip install -r requirements-transformer.txt"
            ) from e
        return cls(
            joblib.load(path / LINEAR),
            AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True),
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            card,
        )

    @property
    def version(self) -> str:
        return self.card["version"]

    @property
    def calibrated(self) -> bool:
        return True

    def _transformer_score(self, text: str) -> float:
        """Log-odds of AI. Reads only the first max_tokens tokens."""
        import torch

        enc = self.tokenizer(
            text, truncation=True, max_length=self.card["max_tokens"], return_tensors="pt"
        )
        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=self.fast):
            z = self.transformer(**enc).logits[0].float()
        return float(z[1] - z[0])

    def decision(self, raw_texts: Sequence[str]) -> np.ndarray:
        """Combined score, higher = more likely AI."""
        texts = [normalise(t) for t in raw_texts]
        spread = self.card["spread"]
        slow = np.array([self._transformer_score(t) for t in texts])
        return (
            self.linear.decision_function(texts) / spread["linear"] + slow / spread["transformer"]
        )

    def prob_ai(self, scores: ArrayLike) -> np.ndarray:
        """Platt scaling: P = 1 / (1 + exp(a * score + b))."""
        return 1.0 / (1.0 + np.exp(self.cal_a * np.asarray(scores, dtype=float) + self.cal_b))

    def label(self, score: float) -> int | None:
        """1 = AI, 0 = human, None = not sure."""
        if score > self.ai_cut:
            return 1
        return 0 if score < self.human_cut else None

    def predict(self, raw_text: str) -> tuple[int | None, float, float]:
        """Returns (label or None, score, prob_ai) for one text."""
        score = float(self.decision([raw_text])[0])
        return self.label(score), score, float(self.prob_ai(score))
