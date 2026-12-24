r"""Make a small copy of a combined model for a server without PyTorch, as a new version.

The transformer goes to ONNX with 8-bit weights: about a quarter of the size, on ONNX Runtime. The
calculations between the weights stay exact enough that the copy keeps the cuts, the calibration and
the test results of the original. That is checked, not assumed: the copy is scored on every
validation and test text, and refused if it changes over 1% of the answers on either, turns one AI
answer into human or back, or flags over 5% of the human texts in any test set.

    pip install -r model_comparison/requirements.txt
    python -m model_comparison.compress v3 --scores combined     # writes artifacts/models/v3-int8

About 25 minutes on 4 cores. Needs data/comparison/v4 with the scores of the original.

Tried first: ONNX Runtime's dynamic quantisation, which also rounds the values between the layers.
It is 3 times faster, but its scores move 5 to 7 times as much, it changed 3% to 5% of the
validation answers, and with new cuts it flagged 6.2% of the human texts in one test set.
"""

import argparse
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed

from combined_bundle import LINEAR, ONNX_WEIGHTS, CombinedBundle, OnnxScorer
from evaluation.suites import sha256_file
from model_comparison.data import ROOT, load
from model_comparison.package import MAX_TEST_FPR
from model_comparison.results import (
    SCORES,
    answers,
    decide,
    save_scores,
    summarise,
    validation_summary,
)

MAX_CHANGED = 0.01  # share of answers that may differ from the original


def export(source: Path, target: Path) -> None:
    """Write the transformer in source as one ONNX file with 8-bit weights, giving log-odds."""
    import onnx
    import torch
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    from transformers import AutoModelForSequenceClassification

    class RoundedEmbedding(torch.nn.Module):
        """The word vectors in 8 bits, each with its own scale. They are half of the file."""

        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-9) / 127
            self.register_buffer("table", torch.round(weight / scale).to(torch.int8))
            self.register_buffer("scale", scale)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.table[ids].float() * self.scale[ids]

    class LogOdds(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = AutoModelForSequenceClassification.from_pretrained(
                source, local_files_only=True, attn_implementation="eager", dtype=torch.float32
            ).eval()
            words = self.model.get_input_embeddings().weight.data
            self.model.set_input_embeddings(RoundedEmbedding(words))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            z = self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits
            return z[:, 1] - z[:, 0]

    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "model.onnx"
        torch.onnx.export(
            LogOdds(),
            (torch.arange(10, 210)[None],),
            str(full),
            input_names=["input_ids"],
            output_names=["log_odds"],
            dynamic_axes={"input_ids": {1: "tokens"}},
            opset_version=17,
            dynamo=False,
        )
        quantizer = MatMulNBitsQuantizer(
            onnx.load(full), bits=8, block_size=32, is_symmetric=True, accuracy_level=4
        )
        quantizer.process()
        quantizer.model.save_model_to_file(str(target))


def _score_chunk(folder: Path, max_tokens: int, texts: list[str]) -> list[float]:
    scorer = OnnxScorer(folder, max_tokens)
    return [scorer(t) for t in texts]


def score(folder: Path, max_tokens: int, texts: list[str]) -> np.ndarray:
    jobs = os.cpu_count() or 1
    chunks = np.array_split(np.arange(len(texts)), jobs * 4)
    parts = Parallel(jobs)(
        delayed(_score_chunk)(folder, max_tokens, [texts[i] for i in c]) for c in chunks
    )
    return np.concatenate(parts)


def compare(copy: np.ndarray, original: np.ndarray, cuts: tuple[float, float]) -> dict:
    """How far the scores of the copy are from those of the original."""
    a, b = decide(copy, *cuts), decide(original, *cuts)
    return {
        "texts": len(a),
        "answers_changed": float((a != b).mean()),
        "ai_and_human_swapped": int(((a != b) & (a >= 0) & (b >= 0)).sum()),
        "largest_score_change": float(np.abs(copy - original).max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", help="a combined version with model.safetensors in its folder")
    ap.add_argument("--scores", required=True, help="score file of that version")
    args = ap.parse_args()
    source = ROOT / "artifacts" / "models" / args.version
    name = f"{args.version}-int8"
    out = source.with_name(name)
    if out.exists():
        raise SystemExit(f"{out} already exists: versions are never overwritten.")
    original = json.loads((source / "model_card.json").read_text(encoding="utf-8"))
    saved = np.load(SCORES / f"{args.scores}.npz")
    cuts = (original["cuts"]["human"], original["cuts"]["ai"])

    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        work = Path(tmp) / name
        work.mkdir()
        for f in (LINEAR, "tokenizer.json"):
            shutil.copy(source / f, work / f)
        export(source, work / ONNX_WEIGHTS)

        # As CombinedBundle.decision does it. These texts are normalised already.
        linear = joblib.load(work / LINEAR)
        spread = original["spread"]
        scores, same = {}, {}
        for split, key in (("val", "validation"), ("test", "frozen_tests")):
            texts = list(load(split)["text"])
            slow = score(work, original["max_tokens"], texts)
            scores[split] = (
                linear.decision_function(texts) / spread["linear"] + slow / spread["transformer"]
            )
            same[key] = compare(scores[split], saved[split], cuts)
            print(key, same[key], flush=True)
        save_scores(name, scores, {"size_mb": round((work / ONNX_WEIGHTS).stat().st_size / 1e6, 1)})
        test = load("test")
        summary = summarise(answers(decide(scores["test"], *cuts), test))
        del summary["outside_auc"]  # answers() has no AUC. The card of the original has it.
        worst = summary["worst_domain_flagged"]
        if worst > MAX_TEST_FPR:
            raise SystemExit(f"Flags {worst:.1%} of the human texts in {summary['worst_domain']}.")
        for key, s in same.items():
            if s["answers_changed"] > MAX_CHANGED or s["ai_and_human_swapped"]:
                raise SystemExit(f"Too far from {args.version} on the {key} texts.")

        kept = ("type", "parts", "max_tokens", "linear_sha256", "spread", "cuts", "calibration")
        card = {
            "version": name,
            **{k: original[k] for k in kept},
            "compressed_from": {
                "version": args.version,
                "weights_sha256": original["weights_sha256"],
                **same,
            },
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "weights_file": ONNX_WEIGHTS,
            "weights_sha256": sha256_file(work / ONNX_WEIGHTS),
            "data": original["data"],
            "metrics": {
                "validation": validation_summary(scores["val"], load("val"), cuts),
                "frozen_tests": summary,
            },
        }
        path = work / "model_card.json"
        path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        bundle = CombinedBundle.load(work)
        refs = json.loads((ROOT / "tests" / "reference_texts.json").read_text(encoding="utf-8"))
        card["reference_predictions"] = [
            dict(zip(("label", "score", "prob_ai"), bundle.predict(t), strict=True)) for t in refs
        ]
        path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        work.rename(out)
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
