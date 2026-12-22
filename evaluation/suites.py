"""Where the frozen suites live, and how to read them only if they are unchanged."""

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUITES_DIR = ROOT / "data" / "suites"
MANIFEST = Path(__file__).resolve().parent / "manifest.json"
DATASET = ROOT / "data" / "AI_Human_Cleaned.csv"
GROUPS = ROOT / "data" / "groups.npy"

# The limits of the served API. A text outside them never gets a prediction.
MIN_CHARS, MAX_CHARS = 250, 20_000


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def verified_path(name: str, manifest: dict | None = None, suites_dir: Path = SUITES_DIR) -> Path:
    """Path of a suite file, after checking its SHA-256 against the manifest."""
    entry = (manifest or read_manifest())["files"][name]
    path = suites_dir / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Build it: python -m evaluation.build_suites")
    if sha256_file(path) != entry["sha256"]:
        raise SystemExit(f"{path} differs from evaluation/manifest.json. Test suites are frozen.")
    return path


def read_suite(
    name: str, manifest: dict | None = None, suites_dir: Path = SUITES_DIR
) -> pd.DataFrame:
    """Columns: id, text, label (1 = AI), domain, source, group."""
    return pd.read_json(
        verified_path(name, manifest, suites_dir),
        lines=True,
        dtype={"id": str, "text": str, "label": int, "group": str},
        convert_dates=False,
    )


def read_split(manifest: dict | None = None, suites_dir: Path = SUITES_DIR) -> pd.Series:
    """Dataset rows that must stay out of training: row number -> validation, test or unused."""
    path = verified_path("split.csv", manifest, suites_dir)
    return pd.read_csv(path).set_index("row")["split"]
