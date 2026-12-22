"""Build the frozen test suites and record the SHA-256 of each file in evaluation/manifest.json.

  python research/near_duplicates.py      # data/groups.npy, about 90 s
  git clone https://github.com/vivek3141/ghostbuster-data.git data/ghostbuster
  python -m evaluation.build_suites       # about 2 min on 4 cores

MAGE: put test_ood_set_gpt.csv and test_ood_set_gpt_para.csv from
https://huggingface.co/datasets/yaful/MAGE (revision in MAGE_REVISION) in data/mage/.

The texts stay in data/, which git ignores. Only the manifest is committed. If a manifest exists,
the build must reproduce it exactly; pass --refreeze to replace it on purpose.
"""

import argparse
import json
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

from evaluation.overlap import fit_words, has_altered_copy, max_overlap, word_similarity
from evaluation.suites import (
    DATASET,
    GROUPS,
    MANIFEST,
    MAX_CHARS,
    MIN_CHARS,
    ROOT,
    SUITES_DIR,
    sha256_file,
)
from preprocess_utils import clean_text

# A text counts as a copy when one other text holds at least this share of its 8-word sequences.
COPY = 0.5
# The row split v1 and v2 were trained with.
OLD_SPLIT = dict(test_size=0.20, random_state=42)

# folder in the Ghostbuster repository -> (label, domain, source)
GHOSTBUSTER = {
    "essay/human": (0, "essays", "human"),
    "essay/gpt": (1, "essays", "GPT-3.5"),
    "essay/claude": (1, "essays", "Claude"),
    "reuter/human": (0, "news", "human"),
    "reuter/gpt": (1, "news", "GPT-3.5"),
    "reuter/claude": (1, "news", "Claude"),
    "wp/human": (0, "stories", "human"),
    "wp/gpt": (1, "stories", "GPT-3.5"),
    "wp/claude": (1, "stories", "Claude"),
    "other/bawe": (0, "university assignments (BAWE)", "human"),
}
NON_NATIVE = {
    "other/toefl91": (0, "TOEFL essays (TOEFL-91)", "human"),
    "other/ets": (0, "TOEFL essays (ETS)", "human"),
    "other/lang8": (0, "learner posts (Lang-8)", "human"),
    "other/pelic": (0, "learner classwork (PELIC)", "human"),
}
# attack folder -> (name in the report, strength used). "0" is the same text untouched.
ATTACKS = {
    "char_basic": ("100 character typos", 100),
    "char_space": ("100 spaces added or removed", 100),
    "char_cap": ("100 letters change case", 100),
    "word_syn": ("100 words replaced by synonyms", 100),
    "word_adj": ("100 neighbouring words swapped", 100),
    "sent_adj": ("10 neighbouring sentences swapped", 10),
    "sent_paraph": ("10 sentences paraphrased", 10),
    "para_adj": ("10 neighbouring paragraphs swapped", 10),
    "para_paraph": ("10 paragraphs paraphrased", 10),
}

MAGE_REVISION = "342663f0a2b775455c023f5d36a1341ff0ec5402"
MAGE_DOMAINS = {
    "cnn": "news (CNN, MAGE)",
    "dialogsum": "dialogue (DialogSum, MAGE)",
    "imdb": "film reviews (IMDb, MAGE)",
    "pubmed": "medical answers (PubMedQA, MAGE)",
}
MAGE_SOURCES = {
    "human": "human",
    "gpt4": "GPT-4",
    "gpt4_para": "GPT-4, then paraphrased",
    "human_para": "human text paraphrased by GPT-3.5",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def ghostbuster_texts(root: Path, folders: dict[str, tuple[int, str, str]]) -> Iterator[dict]:
    """One record per text. Files are named by number; other files hold language-model scores."""
    for folder, (label, domain, source) in folders.items():
        for path in sorted((root / folder).rglob("*.txt")):
            if {"logprobs", "headlines"} & set(path.parts) or not re.fullmatch(r"\d+", path.stem):
                continue
            rel = path.relative_to(root / folder)
            # Texts of one journalist go together, and so do a human text and the AI texts
            # written from the same prompt.
            unit = rel.parts[0] if folder.startswith("reuter/") else path.stem
            yield {
                "id": f"{folder}/{rel.with_suffix('')}",
                "text": read_text(path),
                "label": label,
                "domain": domain,
                "source": source,
                "group": f"{domain}:{unit}",
            }


def attack_texts(root: Path) -> Iterator[dict]:
    """The same 200 Ghostbuster texts before and after each attack."""
    labels = read_text(root / "perturb" / "labels.txt").split()
    for folder, (name, strength) in ATTACKS.items():
        for i, label in enumerate(labels):
            for level, state in ((0, "before"), (strength, "after")):
                yield {
                    "id": f"perturb/{folder}/{level}/{i}",
                    "text": read_text(root / "perturb" / folder / str(level) / f"{i}.txt"),
                    "label": int(label),
                    "domain": name,
                    "source": state,
                    "group": str(i),
                }
    for path in sorted((root / "other" / "undetectable").glob("*.txt")):
        if re.fullmatch(r"\d+", path.stem):
            yield {
                "id": f"other/undetectable/{path.stem}",
                "text": read_text(path),
                "label": 1,
                "domain": "rewritten by Undetectable AI",
                "source": "after",
                "group": f"undetectable:{path.stem}",
            }


def from_mage_label(label: int) -> int:
    """MAGE uses 0 = machine and 1 = human, the opposite of this repo."""
    return {0: 1, 1: 0}[int(label)]


def mage_texts(root: Path) -> Iterator[dict]:
    """MAGE's two sets from unseen domains and an unseen model (GPT-4)."""
    for name in ("test_ood_set_gpt", "test_ood_set_gpt_para"):
        df = pd.read_csv(root / f"{name}.csv")
        for i, (text, label, src) in enumerate(
            df[["text", "label", "src"]].itertuples(index=False)
        ):
            domain, source = src.split("_", 1)
            if source == "human" and name.endswith("para"):
                continue  # the same human texts as in the first file
            label = from_mage_label(label)
            if label != int(source != "human"):
                raise ValueError(f"{name} row {i}: label {label} does not fit source {src}")
            yield {
                "id": f"mage/{name}/{i}",
                "text": str(text),
                "label": label,
                "domain": MAGE_DOMAINS[domain],
                "source": MAGE_SOURCES[source],
                "group": f"mage:{name}:{i}",
            }


def servable(records: Iterator[dict]) -> tuple[pd.DataFrame, int]:
    """Keep texts the API would accept. Attack pairs are kept or dropped as a pair."""
    df = pd.DataFrame(records)
    ok = df["text"].str.strip().str.len().between(MIN_CHARS, MAX_CHARS)
    if "after" in set(df["source"]):
        ok = ok.groupby([df["domain"], df["group"]]).transform("all")
    return df[ok].reset_index(drop=True), int((~ok).sum())


def in_domain_pool(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rows that no shipped model saw, not even as a near copy.

    v1 and v2 were trained on a random 80% of the rows. A group counts only if all of its rows
    fell in the other 20%. These rows then stay out of training for every later version too, so
    old and new models are compared on the same essays and nobody has seen them.
    """
    train, test = train_test_split(np.arange(len(y)), stratify=y, **OLD_SPLIT)
    return np.sort(test[~np.isin(groups[test], groups[train])])


def build_split(
    pool: np.ndarray, copied: np.ndarray, texts: np.ndarray, groups: np.ndarray, workers: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Half the unseen rows (by group) are validation, half are test.

    `copied` marks pool rows that share long passages with a training row. Rows whose words match
    a training row, although letters were changed, are found here. Both stay out of every split
    as "unused". Returns the split and the group ids, with altered copies in the pool merged.
    """
    training = list(texts[np.setdiff1d(np.arange(len(texts)), pool)])
    words = fit_words(training)
    altered = has_altered_copy(words, list(texts[pool]), training, workers)
    print(f"Pool rows: {len(pool):,}, exact copies {copied.sum():,}, altered {altered.sum():,}")
    split = pd.Series("unused", index=pd.Index(pool, name="row"), name="split")

    kept = pool[~copied & ~altered]
    pairs = word_similarity(words, list(texts[kept]), list(texts[kept]), workers)
    ids = np.unique(groups[kept], return_inverse=True)[1]
    same_group = csr_matrix((np.ones(len(kept)), (np.arange(len(kept)), ids)))
    _, merged = connected_components(pairs + same_group @ same_group.T, directed=False)
    groups = groups.copy()
    groups[kept] = pd.Series(kept).groupby(merged).transform("min").to_numpy()

    units = np.random.default_rng(42).permutation(np.unique(groups[kept]))
    in_val = np.isin(groups[kept], units[: len(units) // 2])
    val, test = kept[in_val], kept[~in_val]
    test_copied = max_overlap(list(texts[test]), list(texts[val]), workers) >= COPY
    split[val] = "validation"
    split[test[~test_copied]] = "test"
    return split.reset_index(), groups


def in_domain_suite(
    rows: np.ndarray, texts: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"row/{r}" for r in rows],
            "text": texts[rows],
            "label": y[rows],
            "domain": "student essays (training dataset)",
            "source": np.where(y[rows] == 1, "AI", "human"),
            "group": groups[rows].astype(str),
        }
    )


def git_commit(path: Path) -> str:
    cmd = ["git", "-C", str(path), "rev-parse", "HEAD"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ghostbuster", type=Path, default=ROOT / "data" / "ghostbuster")
    ap.add_argument("--mage", type=Path, default=ROOT / "data" / "mage")
    ap.add_argument("--refreeze", action="store_true", help="replace an existing manifest")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    df = pd.read_csv(DATASET)
    texts = df["clean_text"].astype(str).to_numpy()
    y = df["generated"].astype(int).to_numpy()
    groups = np.load(GROUPS)

    outside_suites = {
        "ghostbuster": servable(ghostbuster_texts(args.ghostbuster, GHOSTBUSTER)),
        "non_native": servable(ghostbuster_texts(args.ghostbuster, NON_NATIVE)),
        "mage_ood": servable(mage_texts(args.mage)),
        "attacks": servable(attack_texts(args.ghostbuster)),
    }
    # Compare every candidate test text with every training row, in one pass.
    pool = in_domain_pool(y, groups)
    training = np.setdiff1d(np.arange(len(y)), pool)
    candidates = list(texts[pool])
    for suite, _ in outside_suites.values():
        candidates += [clean_text(t) for t in suite["text"]]
    print(f"Comparing {len(candidates):,} candidates with {len(training):,} training rows")
    copied = max_overlap(candidates, list(texts[training]), args.workers) >= COPY

    split, groups = build_split(pool, copied[: len(pool)], texts, groups, args.workers)
    print("In-domain rows kept out of training:", split["split"].value_counts().to_dict())

    suites: dict[str, tuple[pd.DataFrame, dict]] = {}
    for part in ("validation", "test"):
        rows = split.loc[split["split"] == part, "row"].to_numpy()
        suites[f"in_domain_{part}"] = (in_domain_suite(rows, texts, y, groups), {"use": part})
    commit = git_commit(args.ghostbuster)
    ghostbuster = f"https://github.com/vivek3141/ghostbuster-data at {commit} (CC BY 3.0)"
    mage = f"https://huggingface.co/datasets/yaful/MAGE at {MAGE_REVISION} (Apache 2.0)"
    start = len(pool)
    for name, (suite, dropped) in outside_suites.items():
        copy = copied[start : start + len(suite)]
        start += len(suite)
        suites[name] = (
            suite[~copy],
            {
                "use": "test",
                "origin": mage if name == "mage_ood" else ghostbuster,
                "dropped_by_length": dropped,
                "copies_of_training_texts_removed": int(copy.sum()),
            },
        )

    SUITES_DIR.mkdir(parents=True, exist_ok=True)
    split.to_csv(SUITES_DIR / "split.csv", index=False, lineterminator="\n")
    files = {"split.csv": {"use": "rows of the dataset kept out of training"}}
    for name, (suite, info) in suites.items():
        path = SUITES_DIR / f"{name}.jsonl"
        suite.to_json(path, orient="records", lines=True, force_ascii=False)
        n_ai = int(suite["label"].sum())
        files[path.name] = info | {"human": len(suite) - n_ai, "ai": n_ai}
    for name, entry in files.items():
        entry["sha256"] = sha256_file(SUITES_DIR / name)
        print(name, {k: v for k, v in entry.items() if k != "origin"})

    manifest = {
        "dataset_sha256": sha256_file(DATASET),
        "groups_sha256": sha256_file(GROUPS),
        "split_counts": split["split"].value_counts().to_dict(),
        "files": files,
    }
    if MANIFEST.exists() and not args.refreeze:
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
            raise SystemExit("The suites differ from evaluation/manifest.json (use --refreeze).")
        print("Suites match evaluation/manifest.json")
        return
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST}")


if __name__ == "__main__":
    main()
