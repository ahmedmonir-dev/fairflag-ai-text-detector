r"""Turn the chosen combined model into a versioned model for the API.

Reads its saved scores. The cuts and the calibration come from the validation split only.
Refuses a model that flags over 5% of the human texts in any frozen test set.

    python -m model_comparison.package combined --version v3
    python -m evaluation --versions v1 v2 --scores v3=data/comparison/v4/v3-scores.csv \
        --update-readme
"""

import argparse
import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.linear_model import LogisticRegression

from combined_bundle import LINEAR, WEIGHTS, CombinedBundle
from evaluation.suites import sha256_file
from model_comparison.data import OUT, ROOT, load
from model_comparison.results import SCORES, decide, score_model

MAX_TEST_FPR = 0.05  # the target in CLAUDE.md, for every kind of human writing
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", WEIGHTS)


def calibrate(s: np.ndarray, val: pd.DataFrame) -> dict:
    """Platt scaling in which every kind of writing, and each side of it, counts the same."""
    cell = val.groupby(["domain", "label"])["label"].transform("size").to_numpy()
    spread = s.std()
    lr = LogisticRegression(C=1e6).fit(s[:, None] / spread, val["label"], sample_weight=1 / cell)
    return {
        "method": "platt, validation split, domains weighted equally",
        "a": -float(lr.coef_[0, 0] / spread),
        "b": -float(lr.intercept_[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", help="score file of a linear model plus a transformer")
    ap.add_argument("--version", required=True)
    args = ap.parse_args()
    out = ROOT / "artifacts" / "models" / args.version
    if out.exists():
        raise SystemExit(f"{out} already exists: versions are never overwritten.")
    val, test = load("val"), load("test")
    result = score_model(args.name, val, test)
    worst = result["summary"]["worst_domain_flagged"]
    if worst > MAX_TEST_FPR:
        raise SystemExit(
            f"{args.name} flags {worst:.1%} of the human texts in "
            f"{result['summary']['worst_domain']}. The limit is {MAX_TEST_FPR:.0%}."
        )
    s = np.load(SCORES / f"{args.name}.npz")
    linear, transformer = result["combines"]
    meta = json.loads((SCORES / f"{transformer}.json").read_text(encoding="utf-8"))
    source = OUT / "models" / transformer
    card = {
        "version": args.version,
        "type": "combined",
        "parts": {"linear": linear, "transformer": meta["base_model"]},
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "max_tokens": meta["settings"]["max_len"],
        "weights_sha256": sha256_file(source / WEIGHTS),
        "linear_sha256": sha256_file(OUT / "models" / f"{linear}.joblib"),
        "spread": {
            k: float(np.load(SCORES / f"{m}.npz")["val"].std())
            for k, m in (("linear", linear), ("transformer", transformer))
        },
        "cuts": {
            "human": min(result["cuts"]),
            "ai": max(result["cuts"]),
            "rule": "validation split: at most 1% of human texts called AI and at most 5% of AI "
            "texts called human, each in the worst kind of writing",
        },
        "calibration": calibrate(s["val"], val),
        "data": {
            "dataset": json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))["dataset"],
            "train_rows": result["train_rows"],
            "validation_rows": len(val),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "metrics": {"validation": result["validation"], "frozen_tests": result["summary"]},
    }
    out.mkdir(parents=True)
    shutil.copy(OUT / "models" / f"{linear}.joblib", out / LINEAR)
    for f in FILES:
        shutil.copy(source / f, out / f)
    path = out / "model_card.json"
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    bundle = CombinedBundle.load(out)
    refs = json.loads((ROOT / "tests" / "reference_texts.json").read_text(encoding="utf-8"))
    card["reference_predictions"] = [
        dict(zip(("label", "score", "prob_ai"), bundle.predict(t), strict=True)) for t in refs
    ]
    path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    # For `python -m evaluation --scores`: the served answer, not only the probability.
    pd.DataFrame(
        {
            "id": test["id"],
            "prob_ai": bundle.prob_ai(s["test"]),
            "flagged": (decide(s["test"], *result["cuts"]) == 1).astype(int),
        }
    ).to_csv(Path(OUT) / f"{args.version}-scores.csv", index=False)
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
