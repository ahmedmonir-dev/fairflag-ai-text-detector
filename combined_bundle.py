# combined_bundle.py
"""
A linear model and a fine-tuned transformer that vote together, as one versioned model
in artifacts/models/<version>/:

    linear.joblib          TF-IDF on words and characters + LinearSVC
    config.json, tokenizer.json, tokenizer_config.json
    model.safetensors      the transformer's weights. Too large for Git, so they are not
                           committed: model_card.json holds their SHA-256
    model.int8.onnx        instead of model.safetensors in a compressed version, made by
                           model_comparison/compress.py. Small enough for Git
    model_card.json        version, spreads, cuts, calibration, metrics, data fingerprint

The score is the sum of both models' scores, each divided by its spread on validation
texts. Above the upper cut the answer is "AI-generated", below the lower cut
"Human-written", and in between "Not sure". The cuts come from validation texts too.

A version with model.safetensors needs requirements-transformer.txt (PyTorch). A version with
model.int8.onnx needs requirements-serve.txt, which fits in 512 MB of memory.
"""

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import joblib
import numpy as np
from numpy.typing import ArrayLike

from data_pipeline.text import normalise

LINEAR = "linear.joblib"
WEIGHTS = "model.safetensors"
ONNX_WEIGHTS = "model.int8.onnx"


def weights_name(card: dict) -> str:
    """The weights file of a version, from its model card."""
    return card.get("weights_file", WEIGHTS)


class TorchScorer:
    """Log-odds of AI from the original weights, on PyTorch."""

    def __init__(self, path: Path, max_tokens: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.max_tokens = max_tokens
        # bfloat16 is several times faster where the CPU supports it and very slow elsewhere.
        self.fast = "AVX512" in torch.backends.cpu.get_cpu_capability()

    def __call__(self, text: str) -> float:
        import torch

        enc = self.tokenizer(text, truncation=True, max_length=self.max_tokens, return_tensors="pt")
        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=self.fast):
            z = self.model(**enc).logits[0].float()
        return float(z[1] - z[0])


class OnnxScorer:
    """Log-odds of AI from the compressed weights, on ONNX Runtime. No PyTorch."""

    def __init__(self, path: Path, max_tokens: int, weights: str = ONNX_WEIGHTS) -> None:
        # ONNX Runtime reports usage to Microsoft by default. Must be set before the import.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("MODEL_THREADS", "1"))
        # Without the arena, memory goes back after each request instead of staying at its peak.
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(path / weights), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_tokens)

    def __call__(self, text: str) -> float:
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        return float(self.session.run(None, {"input_ids": ids})[0][0])


class CombinedBundle:
    name = "linear_plus_transformer"

    def __init__(self, linear: object, transformer: Callable[[str], float], card: dict) -> None:
        self.linear = linear
        self.transformer = transformer
        self.card = card
        self.human_cut = float(card["cuts"]["human"])
        self.ai_cut = float(card["cuts"]["ai"])
        self.cal_a = float(card["calibration"]["a"])
        self.cal_b = float(card["calibration"]["b"])

    @classmethod
    def load(cls, path: str | Path) -> "CombinedBundle":
        path = Path(path)
        card = json.loads((path / "model_card.json").read_text(encoding="utf-8"))
        weights = path / weights_name(card)
        if not weights.exists():
            raise RuntimeError(
                f"{weights} is missing. The weights are too large for Git: copy the file there, "
                "or serve an older model with MODEL_VERSION=v2."
            )
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != card["weights_sha256"]:
                raise RuntimeError(f"{weights} is not the file described in model_card.json.")
        onnx = weights.suffix == ".onnx"
        try:
            transformer = (OnnxScorer if onnx else TorchScorer)(path, card["max_tokens"])
        except ImportError as e:
            needs = "requirements-serve.txt" if onnx else "requirements-transformer.txt"
            raise RuntimeError(f"Model {card['version']} needs: pip install -r {needs}") from e
        return cls(joblib.load(path / LINEAR), transformer, card)

    @property
    def version(self) -> str:
        return self.card["version"]

    @property
    def calibrated(self) -> bool:
        return True

    def decision(self, raw_texts: Sequence[str]) -> np.ndarray:
        """Combined score, higher = more likely AI."""
        texts = [normalise(t) for t in raw_texts]
        spread = self.card["spread"]
        slow = np.array([self.transformer(t) for t in texts])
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
