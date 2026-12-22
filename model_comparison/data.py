"""One frozen set of texts that every model is trained and scored on.

Provisional: built from the current student-essay dataset until the v3 dataset
is ready. The split is by near-duplicate group (data/groups.npy, written by
research/near_duplicates.py), so copies of one essay never sit on both sides.

Writes data/comparison/{train,val,test,ood}.parquet and manifest.json:
  train, val, test : text (cleaned), raw, label, domain, group
  ood              : Ghostbuster. TEST ONLY: never train, select or set thresholds on it.

    python -m model_comparison.data --ghostbuster data/ghostbuster
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess_utils import clean_text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "comparison"
SEED = 42
MIN_CHARS = 250
FROM_LARGEST_GROUP = 8000

HUMAN_SETS = {
    "essay/human": "essays",
    "reuter/human": "news",
    "wp/human": "stories",
    "other/toefl91": "toefl (non-native)",
    "other/ets": "ets (non-native)",
    "other/lang8": "lang8 (non-native)",
    "other/pelic": "pelic (non-native)",
    "other/bawe": "bawe (university)",
}
AI_SETS = {
    f"{folder}/{gen}": f"{domain} {gen}"
    for folder, domain in (("essay", "essays"), ("reuter", "news"), ("wp", "stories"))
    for gen in ("gpt", "claude")
}


def grouped_split(groups: np.ndarray, seed: int = SEED) -> dict[str, np.ndarray]:
    """Row indices for train/val/test (80/10/10 of groups), one row per group.

    The largest group chains thousands of different essays through shared source
    passages, so it stays in train and gives FROM_LARGEST_GROUP random rows.
    """
    rng = np.random.default_rng(seed)
    ids, counts = np.unique(groups, return_counts=True)
    largest = ids[counts.argmax()]
    first = pd.Series(np.arange(len(groups))).groupby(groups).first()
    order = rng.permutation(ids[ids != largest])
    tenth = len(order) // 10
    big_rows = np.flatnonzero(groups == largest)
    extra = rng.choice(big_rows, min(FROM_LARGEST_GROUP, len(big_rows)), replace=False)
    return {
        "test": np.sort(first[order[:tenth]].to_numpy()),
        "val": np.sort(first[order[tenth : 2 * tenth]].to_numpy()),
        "train": np.sort(np.concatenate([first[order[2 * tenth :]].to_numpy(), extra])),
    }


def read_ghostbuster(root: Path) -> pd.DataFrame:
    rows = []
    for sets, label in ((HUMAN_SETS, 0), (AI_SETS, 1)):
        for folder, domain in sets.items():
            for f in sorted((root / folder).rglob("*.txt")):
                # Skip Ghostbuster's own model outputs, which sit beside the texts.
                if "logprobs" in f.parts or "headlines" in str(f):
                    continue
                if re.search(r"-(ada|davinci|babbage|curie)$", f.stem):
                    continue
                raw = f.read_text(encoding="utf-8", errors="replace")
                text = clean_text(raw)
                if len(text) >= MIN_CHARS:
                    rows.append((text, raw, label, domain, f.relative_to(root).as_posix()))
    return pd.DataFrame(rows, columns=["text", "raw", "label", "domain", "group"])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_hash(df: pd.DataFrame) -> str:
    """Hash of the content, which does not change with the parquet version."""
    h = hashlib.sha256()
    for t, y in zip(df["text"], df["label"]):
        h.update(f"{y}\t{t}\n".encode())
    return h.hexdigest()


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"{name}.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ghostbuster", type=Path, default=ROOT / "data" / "ghostbuster")
    args = ap.parse_args()
    src = ROOT / "data" / "AI_Human_Cleaned.csv"
    df = pd.read_csv(src)
    groups = np.load(ROOT / "data" / "groups.npy")
    if len(groups) != len(df):
        raise SystemExit("groups.npy does not match the dataset; run research/near_duplicates.py")
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {}
    for name, idx in grouped_split(groups).items():
        t = df["clean_text"].iloc[idx].astype(str).to_numpy()
        parts[name] = pd.DataFrame(
            {
                "text": t,
                "raw": t,  # the source file only has cleaned text
                "label": df["generated"].iloc[idx].astype(int).to_numpy(),
                "domain": "student essays",
                "group": groups[idx].astype(str),
            }
        )
    parts["ood"] = read_ghostbuster(args.ghostbuster)
    manifest = {"provisional": True, "seed": SEED, "source_sha256": sha256(src), "splits": {}}
    for name, d in parts.items():
        d.to_parquet(OUT / f"{name}.parquet", index=False)
        manifest["splits"][name] = {
            "rows": len(d),
            "ai": int(d["label"].sum()),
            "sha256": text_hash(d),
        }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(parts["ood"].groupby(["domain", "label"]).size())


if __name__ == "__main__":
    main()
