"""Which fix helps? Grouped split, deduplication, wider features, outside data.

Needs data/groups.npy (near_duplicates.py) and data/ghostbuster (see
ood_ghostbuster.py). Slow: about 25 minutes on 2 cores. Results: research/RESULTS.md
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import glob
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from model_bundle import numeric_features
from preprocess_utils import clean_text

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:.0f}s]", *a, flush=True)
df = pd.read_csv(ROOT / "data" / "AI_Human_Cleaned.csv")
y = df.generated.astype(int).to_numpy()
T = df.clean_text.astype(str).to_numpy()
g = np.load(ROOT / "data" / "groups.npy")
rng = np.random.default_rng(42)
u, c = np.unique(g, return_counts=True)
big = u[c.argmax()]
rest = rng.permutation(u[u != big])
teg = set(rest[: len(rest) // 5])
first = pd.Series(np.arange(len(g))).groupby(g).first().to_numpy()  # one per cluster
te = np.array([i for i in first if g[i] in teg])
trall = np.flatnonzero(~np.isin(g, list(teg)))
trd = np.array([i for i in first if g[i] not in teg])
bigrow = rng.choice(np.flatnonzero(g == big), 8000, replace=False)
trd = np.r_[trd, bigrow]
log("test", len(te), "AI", y[te].mean(), "train all", len(trall), "train dedup", len(trd))


def rd(d):
    fs = sorted(
        f
        for f in glob.glob(f"{ROOT}/data/ghostbuster/{d}/**/*.txt", recursive=True)
        if "logprobs" not in f and "headlines" not in f
    )
    return [
        x
        for x in (clean_text(open(f, encoding="utf-8", errors="replace").read()) for f in fs)
        if len(x) >= 250
    ]


D = {
    d: rd(d)
    for d in [
        f"{a}/{b}"
        for a in ("essay", "reuter", "wp")
        for b in ("human", "gpt", "claude", "gpt_prompt1", "gpt_writing")
    ]
    + ["other/toefl91", "other/ets", "other/pelic", "other/lang8", "other/bawe"]
}


def mk(kind):
    if kind == "word":
        return TfidfVectorizer(
            lowercase=False,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.9,
            max_features=30000,
            sublinear_tf=True,
        )
    if kind == "wordstop":
        return TfidfVectorizer(
            lowercase=False,
            ngram_range=(1, 3),
            min_df=5,
            max_df=0.95,
            max_features=100000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b|[^\w\s]",
        )


def run(name, txt, yy, kind, C=10, doms=("essay", "reuter", "wp"), w=None):
    v = mk(kind)
    X = v.fit_transform(txt)
    N = numeric_features(txt)
    s = StandardScaler().fit(N)
    m = LinearSVC(C=C, random_state=42, max_iter=5000, class_weight="balanced").fit(
        hstack([X, csr_matrix(s.transform(N) * 0.3)], format="csr"), yy, sample_weight=w
    )
    f = lambda t: m.decision_function(
        hstack([v.transform(t), csr_matrix(s.transform(numeric_features(t)) * 0.3)], format="csr")
    )
    a = f(list(T[te]))
    yt = y[te]
    log(
        f"## {name}: grouped test acc {np.mean((a > 0) == yt):.4f} FPR {np.mean(a[yt == 0] > 0):.4f} FNR {np.mean(a[yt == 1] <= 0):.4f} AUC {roc_auc_score(yt, a):.4f}"
    )
    for d in doms:
        h = f(D[d + "/human"])
        for q in ("gpt", "claude"):
            k = f(D[f"{d}/{q}"])
            print(
                f"   {d}/{q}: FPR {np.mean(h > 0):.3f} TPR {np.mean(k > 0):.3f} AUC {roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(k))], np.r_[h, k]):.3f} TPR@1%FPR {np.mean(k > np.quantile(h, 0.99)):.3f}"
            )
    print(
        "   non-native/other FPR:",
        {k[6:]: round(float(np.mean(f(D[k]) > 0)), 3) for k in D if k.startswith("other")},
        flush=True,
    )


run("A v2 recipe, group split, all copies", list(T[trall]), y[trall], "word")
run("B dedup", list(T[trd]), y[trd], "word")
run("B2 dedup, words+stopwords+punct 1-3g, C=1", list(T[trd]), y[trd], "wordstop", 1)
for hold in ("essay", "reuter", "wp"):
    ex = []
    ey = []
    for d in ("essay", "reuter", "wp"):
        if d == hold:
            continue
        ex += D[d + "/human"] * 3
        ey += [0] * 3 * len(D[d + "/human"])
        for q in ("gpt", "claude", "gpt_prompt1"):
            ex += D[f"{d}/{q}"]
            ey += [1] * len(D[f"{d}/{q}"])
    yy = np.r_[y[trd], ey]
    w = np.r_[np.ones(len(trd)), np.full(len(ey), 3.0)]
    run(
        f"C dedup + 2 outside domains, held out {hold}",
        list(T[trd]) + ex,
        yy,
        "word",
        doms=(hold,),
        w=w,
    )
    run(
        f"C2 same, stopwords+punct 1-3g C=1, held out {hold}",
        list(T[trd]) + ex,
        yy,
        "wordstop",
        1,
        doms=(hold,),
        w=w,
    )
