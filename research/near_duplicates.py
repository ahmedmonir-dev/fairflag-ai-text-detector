"""Group near-duplicate essays: MinHash on 5-word shingles, 12 bands of 2, union-find.

Writes data/groups.npy (one group id per row of AI_Human_Cleaned.csv) and prints
how many test essays have a group member in the train split. About 2 minutes.
One group is very large (~65k rows) because union-find chains essays that quote
the same source passages; keep it in train.
  python research/near_duplicates.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

t0 = time.time()
df = pd.read_csv(ROOT / "data" / "AI_Human_Cleaned.csv")
y = df.generated.astype(int).to_numpy()
T = df.clean_text.astype(str).tolist()
n = len(T)
rng = np.random.default_rng(1)
K = 24
A = (rng.integers(1, 2**63, K, dtype=np.uint64) * np.uint64(2) + np.uint64(1))[:, None]
B = rng.integers(0, 2**63, K, dtype=np.uint64)[:, None]
P = np.array([pow(1099511628211, k, 2**64) for k in range(5)], dtype=np.uint64)
wid = {}
r2 = np.random.default_rng(2)
pool = r2.integers(0, 2**63, 8_000_000, dtype=np.uint64)
sig = np.empty((n, K), np.uint64)
for i, x in enumerate(T):
    a = pool[
        np.fromiter((wid.setdefault(w, len(wid)) for w in x.split()), dtype=np.int64) % 8_000_000
    ]
    if len(a) < 5:
        a = np.r_[a, np.zeros(5 - len(a), np.uint64)]
    m = len(a) - 4
    h = np.zeros(m, np.uint64)
    for k in range(5):
        h += a[k : k + m] * P[k]
    h ^= h >> np.uint64(29)
    sig[i] = ((A * h + B) ^ ((A * h + B) >> np.uint64(31))).min(1)
print("sig", time.time() - t0, flush=True)
par = np.arange(n)


def f(i):
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


for b in range(0, K, 2):  # 12 bands x 2 rows on 5-word shingles
    key = sig[:, b] * np.uint64(1099511628211) + sig[:, b + 1]
    o = np.argsort(key, kind="stable")
    k = key[o]
    for j in np.flatnonzero(k[1:] == k[:-1]):
        a, c = f(o[j]), f(o[j + 1])
        if a != c:
            par[max(a, c)] = min(a, c)
g = np.array([f(i) for i in range(n)])
np.save(ROOT / "data" / "groups.npy", g)
u, c = np.unique(g, return_counts=True)
print("clusters", len(u), "largest", np.sort(c)[-8:], "singletons", (c == 1).sum())
lab = pd.DataFrame({"g": g, "y": y}).groupby("g").y.agg(["mean", "size"])
print(
    "mixed-label clusters",
    ((lab["mean"] > 0) & (lab["mean"] < 1)).sum(),
    "human clusters",
    (lab["mean"] == 0).sum(),
    "AI clusters",
    (lab["mean"] == 1).sum(),
)
tr, te = train_test_split(np.arange(n), stratify=y, test_size=0.2, random_state=42)
inn = np.isin(g[te], g[tr])
print(
    "test essays whose cluster is also in train",
    inn.mean(),
    "human",
    inn[y[te] == 0].mean(),
    "AI",
    inn[y[te] == 1].mean(),
)
# show a random mid-size human cluster
for lb in (0, 1):
    cand = [x for x, s in zip(u, c) if 5 <= s <= 30 and y[x] == lb]
    x = cand[len(cand) // 2]
    ids = np.flatnonzero(g == x)[:3]
    print("--- label", lb)
    for i in ids:
        print(len(T[i]), T[i][:230].replace("\n", " "))
print(time.time() - t0)
