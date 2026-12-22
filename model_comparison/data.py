"""The texts every model is trained and scored on.

  train, val : the v3 dataset (data_pipeline), split by near-duplicate group
  test       : every frozen suite in evaluation/manifest.json. TEST ONLY: never
               train, select or set a threshold on it.

`text` went through data_pipeline's normalise(), as the training text did.
`raw` is the original, for detectors that were trained on ordinary text.

    python -m model_comparison.data --v3 data/v3
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "comparison"
SEED = 42
SPLITS = ("train", "val", "test")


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
    from data_pipeline.text import normalise

    from evaluation.run import load_suites
    from evaluation.suites import read_manifest

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v3", type=Path, default=ROOT / "data" / "v3")
    args = ap.parse_args()
    parts = {
        "train": pd.read_csv(args.v3 / "train.csv"),
        "val": pd.read_csv(args.v3 / "validation.csv"),
        "test": load_suites(read_manifest()),
    }
    parts["test"]["raw"] = parts["test"]["text"]
    parts["test"]["text"] = parts["test"]["text"].map(normalise)
    shared = set(parts["train"]["group"]) & set(parts["val"]["group"])
    if shared:
        raise SystemExit(f"{len(shared)} groups are in both train and validation")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "splits": {}}
    for name, d in parts.items():
        d["group"] = d["group"].astype(str)
        d.to_parquet(OUT / f"{name}.parquet", index=False)
        manifest["splits"][name] = {
            "rows": len(d),
            "ai": int(d["label"].sum()),
            "sha256": text_hash(d),
        }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(parts["val"].groupby(["domain", "label"]).size().unstack())


if __name__ == "__main__":
    main()
