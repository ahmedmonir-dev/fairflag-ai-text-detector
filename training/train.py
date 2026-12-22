"""
Train, calibrate, evaluate and save a new version of the linear model.

Replaces the old three-step chain (TFIDF.py -> train_linear_svm.py -> a
separate scaler script) with one reproducible run:

  1. Load data/AI_Human_Cleaned.csv (written by Cleaning.py) and, optionally,
     user feedback. Feedback only ever goes into the TRAIN split.
  2. Split by near-duplicate group. data/suites/split.csv (written by
     evaluation/build_suites.py) lists the rows kept for validation and test,
     and no copy of them is left in TRAIN. Every version uses the same rows.
  3. Fit TF-IDF, chi-squared selection and the numeric scaler on TRAIN only.
  4. Train LinearSVC (C=10, as chosen by the earlier grid search).
  5. Calibrate: 3-fold out-of-fold SVM scores on TRAIN -> Platt scaling. The
     folds keep groups together, so no score comes from a memorised copy.
  6. Evaluate on VALIDATION, next to the linear model in production.
  7. Save to artifacts/models/<version>/ with a model card.
  8. With --promote, point artifacts/models/WORKER at the new version only
     if it passes the gate (not worse than production beyond a tolerance).

This script never opens a test suite to score a model. For the results to
report, run `python -m evaluation --versions <version>` afterwards. The gate
only covers essays like the training data and says nothing about other writing.

Usage (from the repo root):
  python training/train.py --version v2
  python training/train.py --version v4 --feedback feedback_store.csv --promote
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.overlap import max_overlap  # noqa: E402
from evaluation.suites import GROUPS, read_manifest, read_split, read_suite  # noqa: E402
from model_bundle import NUMERIC_KEEP, ModelBundle, numeric_features, read_current  # noqa: E402
from preprocess_utils import clean_text  # noqa: E402

MODELS_DIR = ROOT / "artifacts" / "models"

VECT_PARAMS = dict(
    lowercase=False,  # input is already lowercased by clean_text
    stop_words="english",
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.90,
    max_features=30000,
    sublinear_tf=True,
    norm="l2",
)
CHI2_TOPK = 20000
NUMERIC_WEIGHT = 0.30
SVM_PARAMS = dict(C=10.0, loss="squared_hinge", max_iter=10000, random_state=42, dual="auto")
CALIBRATION_FOLDS = dict(n_splits=3, shuffle=True, random_state=42)
COPY = 0.5  # feedback sharing this much of its 8-word sequences with a held-out text is dropped

# Promotion gate: the new model may not be worse than production by more than this.
# The validation set holds few human essays, so one extra false positive must fit the tolerance.
GATE = {"false_positive_rate": 0.01, "accuracy": 0.001, "roc_auc": 0.0005}
LOWER_IS_BETTER = {"false_positive_rate"}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: average gap between confidence and accuracy."""
    p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def evaluate(y: np.ndarray, scores: np.ndarray, prob_ai: np.ndarray, label: str) -> dict:
    pred = (prob_ai >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_ai": float(precision_score(y, pred)),
        "recall_ai": float(recall_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        # Human essays wrongly flagged as AI: the costly error for this product.
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "brier": float(brier_score_loss(y, prob_ai)),
        "ece": ece(y, prob_ai),
        "n": int(len(y)),
        "label": label,
    }


def shortcut_diagnostics(bundle: ModelBundle, texts: list[str], y: np.ndarray) -> dict:
    """
    The v1 model learned `student_name` (an anonymisation placeholder that only
    appears in human essays) as a sign of human writing. Remove it and see how
    many predictions flip: a large drop means the model leans on a dataset artifact.
    """
    has = np.array(["student_name" in t for t in texts])
    out = {"essays_with_placeholder": int(has.sum())}
    if has.any():
        sub = [t for t, h in zip(texts, has) if h]
        ys = y[has]
        before = bundle.prob_ai(bundle.decision(bundle.featurize(sub, sub))) >= 0.5
        stripped = [t.replace("student_name", " ").replace("  ", " ") for t in sub]
        after = bundle.prob_ai(bundle.decision(bundle.featurize(stripped, stripped))) >= 0.5
        out.update(
            {
                "share_human_among_them": float(1 - ys.mean()),
                "accuracy_with_placeholder": float((before == ys).mean()),
                "accuracy_placeholder_removed": float((after == ys).mean()),
                "predictions_flipped": int((before != after).sum()),
            }
        )
    return out


def load_feedback(path: str | Path) -> pd.DataFrame:
    """Feedback CSV from the API or the Worker: timestamp, true_label, [model_version,] text."""
    fb = pd.read_csv(path)
    fb = fb.dropna(subset=["text", "true_label"])
    fb["raw"] = fb["text"].astype(str)
    fb["clean_text"] = fb["raw"].map(clean_text)
    fb["generated"] = fb["true_label"].astype(int)
    fb = fb[fb["clean_text"].str.len() >= 250]
    # One label per text: the most recent correction wins.
    fb = fb.drop_duplicates(subset=["clean_text"], keep="last")
    return fb[["raw", "clean_text", "generated"]].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="new version name, e.g. v2")
    ap.add_argument("--data", default=str(ROOT / "data" / "AI_Human_Cleaned.csv"))
    ap.add_argument("--feedback", help="feedback CSV to add to the training split")
    ap.add_argument("--promote", action="store_true", help="update WORKER if the gate passes")
    args = ap.parse_args()

    out_dir = MODELS_DIR / args.version
    if out_dir.exists():
        sys.exit(f"{out_dir} already exists: versions are never overwritten.")
    t0 = time.time()

    # 1) Data
    log(f"Loading {args.data}")
    df = pd.read_csv(args.data)
    texts = df["clean_text"].astype(str).to_numpy()
    y_all = df["generated"].astype(int).to_numpy()
    log(f"{len(df):,} essays, {y_all.mean():.1%} AI")

    # 2) Split by near-duplicate group. The held-out rows are the same for every version.
    manifest = read_manifest()
    if sha256_file(args.data) != manifest["dataset_sha256"]:
        sys.exit(f"{args.data} is not the dataset in evaluation/manifest.json. Rebuild the suites.")
    if sha256_file(GROUPS) != manifest["groups_sha256"]:
        sys.exit(f"{GROUPS} differs from evaluation/manifest.json. Rebuild the suites.")
    groups = np.load(GROUPS)
    held_out = read_split(manifest)
    idx_va = held_out.index[held_out == "validation"].to_numpy()
    idx_tr = np.setdiff1d(np.arange(len(df)), held_out.index.to_numpy())
    if np.isin(groups[idx_tr], groups[held_out.index]).any():
        sys.exit("A near-duplicate group is on both sides of the split.")
    tr_text, va_text = list(texts[idx_tr]), list(texts[idx_va])
    y_tr, y_va, g_tr = y_all[idx_tr], y_all[idx_va], groups[idx_tr]
    tr_raw = list(tr_text)  # the dataset only has cleaned text; kept features are identical

    n_feedback = 0
    if args.feedback:
        fb = load_feedback(args.feedback)
        # Corrections of held-out texts, or near copies of them, may not enter training.
        frozen = list(texts[held_out.index])
        for name in manifest["files"]:
            if name.endswith(".jsonl") and not name.startswith("in_domain"):
                frozen += [clean_text(t) for t in read_suite(name, manifest)["text"]]
        leak = max_overlap(list(fb["clean_text"]), frozen) >= COPY
        if leak.any():
            log(f"Dropping {int(leak.sum())} feedback rows that copy a held-out text")
        fb = fb[~leak]
        known = dict(zip(tr_text, range(len(tr_text))))
        relabel = fb["clean_text"].map(known)
        # A correction for an essay already in train replaces its label.
        for i, lab in zip(relabel.dropna().astype(int), fb.loc[relabel.notna(), "generated"]):
            y_tr[i] = lab
        new = fb[relabel.isna()]
        tr_text += new["clean_text"].tolist()
        tr_raw += new["raw"].tolist()
        y_tr = np.concatenate([y_tr, new["generated"].to_numpy()])
        # Each new essay is its own group (negative ids are not used by near_duplicates.py).
        g_tr = np.concatenate([g_tr, -1 - np.arange(len(new))])
        n_feedback = len(fb)
        log(f"Feedback: {len(fb)} rows ({len(new)} new essays, {len(fb) - len(new)} relabels)")

    log(f"Train {len(tr_text):,} / validation {len(va_text):,}")

    # 3) Features, all fit on TRAIN only
    log("Fitting TF-IDF")
    vectorizer = TfidfVectorizer(**VECT_PARAMS)
    Xtr_tfidf = vectorizer.fit_transform(tr_text)
    vectorizer.stop_words_ = None  # huge set of pruned terms, not needed for transform
    log("Chi-squared selection")
    selector = SelectKBest(chi2, k=CHI2_TOPK).fit(Xtr_tfidf, y_tr)
    selected = np.flatnonzero(selector.get_support())
    log("Stylistic features + scaler")
    num_tr = numeric_features(tr_raw)
    scaler = StandardScaler().fit(num_tr)
    Xtr = hstack(
        [Xtr_tfidf[:, selected], csr_matrix(scaler.transform(num_tr) * NUMERIC_WEIGHT)],
        format="csr",
    )
    del Xtr_tfidf

    # 4 + 5) SVM with Platt calibration from out-of-fold scores.
    # ensemble=False: the final SVM is trained on all of TRAIN, and the sigmoid
    # is fit on scores the SVM produced for essays it had not seen.
    log("Training LinearSVC + 3-fold calibration")
    folds = list(StratifiedGroupKFold(**CALIBRATION_FOLDS).split(Xtr, y_tr, g_tr))
    cal = CalibratedClassifierCV(
        LinearSVC(**SVM_PARAMS), method="sigmoid", cv=folds, ensemble=False
    )
    cal.fit(Xtr, y_tr)
    svm = cal.calibrated_classifiers_[0].estimator
    sig = cal.calibrated_classifiers_[0].calibrators[0]
    calibration = {"method": "platt", "a": float(sig.a_), "b": float(sig.b_)}
    log(f"Calibration a={sig.a_:.4f} b={sig.b_:.4f}, SVM iterations {svm.n_iter_}")

    card = {
        "version": args.version,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "numeric_keep": NUMERIC_KEEP,
        "numeric_weight": NUMERIC_WEIGHT,
        "calibration": calibration,
        "vectorizer_params": VECT_PARAMS | {"ngram_range": list(VECT_PARAMS["ngram_range"])},
        "chi2_topk": CHI2_TOPK,
        "svm_params": SVM_PARAMS,
        "split": {
            "method": "near-duplicate group",
            "file": "data/suites/split.csv",
            "sha256": manifest["files"]["split.csv"]["sha256"],
        },
        "data": {
            "file": Path(args.data).name,
            "sha256": sha256_file(args.data),
            "train_rows": len(tr_text),
            "validation_rows": len(va_text),
            "feedback_rows": n_feedback,
        },
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    bundle = ModelBundle(vectorizer, selected, scaler, svm, card)

    # 6) Evaluation on VALIDATION, through the exact serving code path
    log("Evaluating")
    Xva = bundle.featurize(va_text, va_text)
    s_new = bundle.decision(Xva)
    metrics = {
        "validation": evaluate(y_va, s_new, bundle.prob_ai(s_new), args.version),
        "validation_uncalibrated_confidence": {
            k: v
            for k, v in evaluate(y_va, s_new, 1 / (1 + np.exp(-s_new)), "sigmoid(margin)").items()
            if k in ("brier", "ece")
        },
        "shortcut_student_name": shortcut_diagnostics(bundle, va_text, y_va),
    }

    prod = None
    try:
        prod_version = read_current(MODELS_DIR, "WORKER")
        prod = ModelBundle.load(MODELS_DIR / prod_version)
        s_old = prod.decision(prod.featurize(va_text, va_text))
        metrics["production_on_validation"] = evaluate(
            y_va, s_old, prod.prob_ai(s_old), prod_version
        )
    except FileNotFoundError:
        prod_version = None

    gate = {"passed": True, "checks": {}}
    if prod is not None:
        for k, tol in GATE.items():
            new_v = metrics["validation"][k]
            old_v = metrics["production_on_validation"][k]
            ok = new_v <= old_v + tol if k in LOWER_IS_BETTER else new_v >= old_v - tol
            gate["checks"][k] = {"new": new_v, "production": old_v, "tolerance": tol, "ok": ok}
            gate["passed"] &= ok
    metrics["gate"] = gate
    card["metrics"] = metrics

    # Reference predictions: tests and the Worker export check they reproduce these.
    refs = json.loads((ROOT / "tests" / "reference_texts.json").read_text(encoding="utf-8"))
    card["reference_predictions"] = []
    for t in refs:
        label, score, p = bundle.predict(t)
        card["reference_predictions"].append({"label": label, "score": score, "prob_ai": p})

    # 7) Save
    bundle.save(out_dir)
    log(f"Saved {out_dir} in {time.time() - t0:.0f}s")
    print(json.dumps(metrics, indent=2))

    # 8) Promote
    if args.promote:
        if gate["passed"]:
            (MODELS_DIR / "WORKER").write_text(args.version + "\n", encoding="utf-8")
            log(f"Promoted {args.version} (was {prod_version})")
        else:
            log(f"NOT promoted: gate failed, production stays {prod_version}")
            sys.exit(2)


if __name__ == "__main__":
    main()
