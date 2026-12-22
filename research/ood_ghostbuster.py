"""Score every saved text of the Ghostbuster corpus with one model version.

This is an out-of-distribution test: none of it was used in training.
  git clone --depth 1 https://github.com/vivek3141/ghostbuster-data.git data/ghostbuster
  python research/ood_ghostbuster.py --version v2
FPR = share of human texts flagged as AI. TPR = share of AI texts caught.
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--version", default="v2")
ap.add_argument("--data", default=str(ROOT / "data" / "ghostbuster"))
args = ap.parse_args()
import glob
import re
import sys

import numpy as np

sys.path.insert(0, str(ROOT))
from sklearn.metrics import roc_auc_score

from model_bundle import ModelBundle

b = ModelBundle.load(ROOT / "artifacts" / "models" / args.version)


def rd(d):
    fs = sorted(
        f
        for f in glob.glob(f"{args.data}/{d}/**/*.txt", recursive=True)
        if "logprobs" not in f
        and "headlines" not in f
        and not re.search(r"-(ada|davinci|babbage|curie)\.txt$", f)
    )
    t = [open(f, encoding="utf-8", errors="replace").read() for f in fs]
    n = len(t)
    t = [x for x in t if len(x.strip()) >= 250]
    return n, t


sc = {}
for d in [
    "essay/human",
    "essay/gpt",
    "essay/claude",
    "essay/gpt_prompt1",
    "essay/gpt_prompt2",
    "essay/gpt_semantic",
    "essay/gpt_writing",
    "reuter/human",
    "reuter/gpt",
    "reuter/claude",
    "wp/human",
    "wp/gpt",
    "wp/claude",
    "other/bawe",
    "other/ets",
    "other/lang8",
    "other/pelic",
    "other/toefl91",
    "other/undetectable",
    "other/gptzero",
]:
    n, t = rd(d)
    if not t:
        print(d, n, "none")
        continue
    s = b.decision(b.featurize(t))
    p = b.prob_ai(s)
    sc[d] = s
    human = any(k in d for k in ["human", "bawe", "ets", "lang8", "pelic", "toefl"])
    print(
        f"{d:22s} files={n} used={len(t)} flagged_AI={np.mean(p >= 0.5):.3f} {'(FPR)' if human else '(TPR)'} conf>0.9_wrong={np.mean((p >= 0.9) if human else (p <= 0.1)):.3f}"
    )
for dom in ["essay", "reuter", "wp"]:
    for g in ["gpt", "claude"]:
        h, a = sc[dom + "/human"], sc[f"{dom}/{g}"]
        y = np.r_[np.zeros(len(h)), np.ones(len(a))]
        s = np.r_[h, a]
        bal = (np.mean(b.prob_ai(h) < 0.5) + np.mean(b.prob_ai(a) >= 0.5)) / 2
        thr = np.quantile(h, 0.99)
        print(
            dom,
            g,
            "AUC",
            round(roc_auc_score(y, s), 3),
            "balanced acc",
            round(bal, 3),
            "TPR@1%FPR",
            round(np.mean(a > thr), 3),
        )
