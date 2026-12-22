"""Rebuild a training dataset from its pinned sources and print its hash.

    python -m data_pipeline.build                # v3
    python -m data_pipeline.build --version v4   # v3 plus texts by newer AI models

Needs data/AI_Human_Cleaned.csv (Cleaning.py) and data/test_texts/ (the frozen evaluation suites:
*.jsonl and split.csv). Everything else is downloaded to data/raw/ on the first run. Writes
data/<version>/{train,validation}.csv and the version's manifest in data_pipeline/. Fails if any
training text is a near-copy of a test text.
"""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline import labels, sources
from data_pipeline.balance import MAX_PER_LABEL, balance, stable_rank
from data_pipeline.neardup import (
    SAME_TEXT,
    SAME_WORDS,
    TEST_OVERLAP,
    assign_groups,
    max_overlap,
    max_word_similarity,
)
from data_pipeline.text import build_vocabulary, long_enough, normalise, unknown_word_share

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = {
    "v3": Path(__file__).with_name("manifest.json"),
    "v4": Path(__file__).with_name("manifest_v4.json"),
}
MAX_UNKNOWN = 0.10  # altered copies replace letters inside common words
VALIDATION_SHARE = 0.10
# The final check uses other settings than the filter, so it can catch the filter's mistakes. Below
# 20%, matches are essays quoting the same prompt or source article.
CHECK_WORDS, CHECK_OVERLAP = 8, 0.20
OUT_COLUMNS = ["text", "label", "domain", "source", "generator", "group", "split"]
_START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - _START:5.0f}s] {message}", flush=True)


def normalise_all(texts: pd.Series, workers: int) -> list[str]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(normalise, texts, chunksize=2000))


def content_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the rows themselves, so file format and row order don't matter."""
    rows = sorted(
        json.dumps(list(r), ensure_ascii=False)
        for r in df[OUT_COLUMNS].astype(str).itertuples(index=False)
    )
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def load_test_texts(raw_dir: Path, extra_dir: Path, workers: int) -> pd.DataFrame:
    frames = [sources.load_ghostbuster(raw_dir), sources.load_mage_ood(raw_dir)]
    for path in sorted(extra_dir.glob("*.jsonl")):
        extra = pd.read_json(path, lines=True)[["text"]]
        frames.append(extra.assign(suite=path.stem))
    tests = pd.concat(frames, ignore_index=True)
    tests["text"] = normalise_all(tests["text"], workers)
    tests = tests[tests["text"].str.len() > 0].drop_duplicates("text").reset_index(drop=True)
    log(f"{len(tests):,} test texts to keep out: {tests['suite'].value_counts().to_dict()}")
    return tests


def load_candidates(
    data_dir: Path, raw_dir: Path, workers: int, version: str = "v3"
) -> pd.DataFrame:
    base = sources.load_base(data_dir / "AI_Human_Cleaned.csv")
    held_out = pd.read_csv(data_dir / "test_texts" / "split.csv")["row"]
    base = base.drop(index=held_out)
    log(f"{len(held_out):,} rows of the original dataset are held out for evaluation")
    frames = [
        sources.load_elife(raw_dir),
        sources.load_openstax(raw_dir),
        sources.load_raid(raw_dir),
        sources.load_asap(raw_dir),
        base,
    ]
    if version == "v4":
        frames += [sources.load_hape2(raw_dir), sources.load_dropslop(raw_dir)]
    df = pd.concat(frames, ignore_index=True)
    df["text"] = normalise_all(df["text"], workers)
    df["n_words"] = df["text"].str.count(" ") + 1
    return df


def drop(df: pd.DataFrame, bad: "np.ndarray | pd.Series", why: str, report: dict) -> pd.DataFrame:
    bad = np.asarray(bad)
    report[why] = {k: int(v) for k, v in df.loc[bad, "source"].value_counts().sort_index().items()}
    log(f"dropped {int(bad.sum()):,}: {why}")
    return df[~bad].reset_index(drop=True)


def build(
    df: pd.DataFrame, tests: pd.DataFrame, workers: int = 4, max_per_label: int = MAX_PER_LABEL
) -> tuple[pd.DataFrame, dict]:
    """Candidates and test texts in, finished dataset and drop counts out."""
    report: dict = {"candidates": df["source"].value_counts().sort_index().to_dict()}
    df = drop(df, ~df["text"].map(long_enough), "too short", report)

    # Rank copies: unaltered sources first, then the copy with the fewest unknown words.
    reference = df["source"].isin(["elife", "openstax", "asap2"])
    vocabulary = build_vocabulary(df.loc[reference, "text"])
    is_base = (df["source"] == "base").to_numpy()
    unknown = np.zeros(len(df))
    share = partial(unknown_word_share, vocabulary=vocabulary)
    with ProcessPoolExecutor(workers) as pool:
        unknown[is_base] = list(pool.map(share, df.loc[is_base, "text"], chunksize=5000))
    bad = is_base & (unknown > MAX_UNKNOWN)
    df = drop(df.assign(unknown=unknown), bad, "altered spelling", report)

    df["rank"] = [stable_rank(t) for t in df["text"]]
    df["base_last"] = df["source"] == "base"
    df = df.sort_values(["base_last", "unknown", "rank", "parent"]).reset_index(drop=True)
    group = assign_groups(df["text"], workers)
    label = df["label"].to_numpy()
    mixed = np.unique(group[label != label[group]])
    df = drop(
        df.assign(kept=group == np.arange(len(df)), mixed=np.isin(group, mixed)),
        np.isin(group, mixed),
        "same text labelled both human and AI",
        report,
    )
    df = drop(df, ~df["kept"], "near-copy of a kept text", report)

    overlap = max_overlap(df["text"], tests["text"], 3, workers)
    df = drop(df, overlap >= TEST_OVERLAP, "near-copy of a test text", report)
    # Only the in-domain test texts come from the dataset with altered copies.
    in_domain = tests.loc[tests["suite"].str.startswith("in_domain"), "text"]
    similar = np.zeros(len(df))
    if len(in_domain):
        essays = (df["domain"] == "essay").to_numpy()
        similar[essays] = max_word_similarity(
            df.loc[essays, "text"], in_domain, vocabulary, workers
        )
    df = drop(df, similar >= SAME_WORDS, "altered copy of a test text", report)
    report["distinct texts"] = df["source"].value_counts().sort_index().to_dict()

    before = df["source"].value_counts()
    df = balance(df, max_per_label)
    left_out = (before - df["source"].value_counts().reindex(before.index, fill_value=0)).to_dict()
    report["left out to balance domain and length"] = dict(sorted(left_out.items()))
    log(f"balanced to {len(df):,} texts")

    df["group"] = df["parent"]
    in_validation = {
        g: stable_rank(g, seed=1) < VALIDATION_SHARE * 2**64 for g in df["group"].unique()
    }
    df["split"] = np.where(df["group"].map(in_validation), "validation", "train")
    df = df.sort_values(["split", "rank", "group"]).reset_index(drop=True)

    worst = max_overlap(df["text"], tests["text"], CHECK_WORDS, workers)
    copies = int((worst >= CHECK_OVERLAP).sum())
    report["check"] = {
        "rule": f"shares {CHECK_OVERLAP:.0%} or more of {CHECK_WORDS}-word sequences",
        "near-copies of test texts": copies,
        "highest overlap": round(float(worst.max(initial=0)), 4),
    }
    return df[[*OUT_COLUMNS, "n_words"]], report


def length_auc(df: pd.DataFrame) -> float:
    """How well length alone separates the labels; 0.5 is chance."""
    ranks = df["n_words"].rank()
    ai = df["label"] == labels.AI
    n_ai, n_human = int(ai.sum()), int((~ai).sum())
    return float((ranks[ai].sum() - n_ai * (n_ai + 1) / 2) / (n_ai * n_human))


def summary(df: pd.DataFrame) -> dict:
    def counts(by: str) -> dict:
        table = df.groupby([by, "label"]).size().unstack(fill_value=0)
        return {k: {"human": int(r.get(0, 0)), "ai": int(r.get(1, 0))} for k, r in table.iterrows()}

    return {
        "rows": len(df),
        "by split": counts("split"),
        "by domain": counts("domain"),
        "by source": counts("source"),
        "by generator": counts("generator"),
        "length AUC": {d: round(length_auc(g), 3) for d, g in df.groupby("domain")}
        | {"all": round(length_auc(df), 3)},
    }


def main(argv: list[str] | None = None, exit_with: Callable[[int], None] = sys.exit) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--version", choices=sorted(MANIFESTS), default="v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--update-manifest", action="store_true", help="accept a new hash after a planned change"
    )
    args = ap.parse_args(argv)
    raw_dir, out_dir = args.data_dir / "raw", args.data_dir / args.version
    manifest_path = MANIFESTS[args.version]

    tests = load_test_texts(raw_dir, args.data_dir / "test_texts", args.workers)
    candidates = load_candidates(args.data_dir, raw_dir, args.workers, args.version)
    df, report = build(candidates, tests, args.workers)

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, part in df.groupby("split"):
        part[OUT_COLUMNS].to_csv(out_dir / f"{split}.csv", index=False, lineterminator="\n")
    digest = content_hash(df)
    manifest = {
        "dataset_sha256": digest,
        "test_texts_sha256": hashlib.sha256("\n".join(sorted(tests["text"])).encode()).hexdigest(),
        "settings": {
            "same text at 3-word overlap": SAME_TEXT,
            "test copy at 3-word overlap": TEST_OVERLAP,
            "altered test copy at word similarity": SAME_WORDS,
            "max share of unknown words": MAX_UNKNOWN,
            "max texts per domain and label": MAX_PER_LABEL,
        },
        **summary(df),
        "dropped": report,
    }
    expected = None
    if manifest_path.exists():
        expected = json.loads(manifest_path.read_text())["dataset_sha256"]
    print(json.dumps(manifest, indent=2))
    print(f"\ndataset sha256: {digest}")
    copies = report["check"]["near-copies of test texts"]
    print(f"near-copies of test texts: {copies}")
    if copies:
        print("FAILED: training data contains near-copies of test texts")
        return exit_with(1)
    if expected in (None, digest) or args.update_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print("matches the manifest" if expected == digest else "manifest written")
        return exit_with(0)
    print(f"FAILED: the manifest expects {expected}. Use --update-manifest after a planned change.")
    return exit_with(1)


if __name__ == "__main__":
    main()
