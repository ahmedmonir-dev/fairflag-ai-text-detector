"""Score model versions on every frozen suite and write JSON and Markdown reports.

  python -m evaluation --versions v1 v2
  python -m evaluation --versions v1 v2 --update-readme
  python -m evaluation --versions v2 --scores my-transformer=scores.csv

--scores takes a model that is not a ModelBundle: a CSV with the columns `id` (from the suite
files) and `prob_ai`, one row for every text of every test suite. A model with its own rule for
saying AI adds the column `flagged` (1 = it says AI). Its "not sure" counts as not flagged.

Writes evaluation/reports/<version>.json, <version>.md and comparison.md. Nothing here may be used
to tune a model: choose settings and thresholds on in_domain_validation.jsonl or your own
validation data.
"""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from evaluation.build_suites import OLD_SPLIT
from evaluation.metrics import RESAMPLES, change, rate, separation
from evaluation.suites import DATASET, GROUPS, read_manifest, read_suite, sha256_file
from model_bundle import ModelBundle

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
README = ROOT / "README.md"
START, END = "<!-- evaluation:start -->", "<!-- evaluation:end -->"

THRESHOLD = 0.5  # the served rule: AI when P(AI) >= 0.5
SURE = 0.9
# suite file -> heading
DOMAIN_SUITES = {
    "in_domain_test.jsonl": "In-domain (essays no version was trained on)",
    "ghostbuster.jsonl": "Unseen writing (Ghostbuster)",
    "non_native.jsonl": "Non-native writers",
    "mage_ood.jsonl": "Unseen domains and GPT-4 (MAGE)",
}
# Longer names for the reports.
DISPLAY = {
    "essays": "high school and university essays",
    "news": "news articles (Reuters)",
    "stories": "short stories (WritingPrompts)",
}


def _score_chunk(version: str, texts: list[str]) -> np.ndarray:
    bundle = ModelBundle.load(MODELS_DIR / version)
    return bundle.decision(bundle.featurize(texts))


def score(version: str, texts: list[str], jobs: int) -> np.ndarray:
    parts = np.array_split(np.arange(len(texts)), max(1, min(jobs * 2, len(texts) // 200)))
    return np.concatenate(
        Parallel(jobs)(delayed(_score_chunk)(version, [texts[i] for i in p]) for p in parts)
    )


def domain_report(df: pd.DataFrame) -> dict:
    """Per domain: how human texts fare first, then each AI source against those human texts."""
    out = {}
    for domain, d in df.groupby("domain", sort=False):
        human = d[d["label"] == 0]
        entry: dict = {"human": None, "ai": {}}
        if len(human):
            g = human["group"].to_numpy()
            entry["human"] = {
                "fpr": rate(human["hit"], g),
                "wrong_and_90pct_sure": rate(human["hit"] & (human["p"] >= SURE), g),
            }
        for source, ai in d[d["label"] == 1].groupby("source", sort=False):
            result = {"tpr": rate(ai["hit"], ai["group"].to_numpy())}
            if len(human):
                both = pd.concat([human, ai])
                result |= separation(
                    both["label"].to_numpy(),
                    both["s"].to_numpy(),
                    both["p"].to_numpy(),
                    both["group"].to_numpy(),
                )
            entry["ai"][source] = result
        out[domain] = entry
    return out


def attack_report(df: pd.DataFrame) -> dict:
    """The same texts before and after each attack."""
    out = {}
    for attack, d in df.groupby("domain", sort=False):
        out[attack] = {}
        for label, name in ((0, "fpr"), (1, "tpr")):
            part = d[d["label"] == label].pivot(index="group", columns="source", values="hit")
            if part.empty:
                continue
            g = part.index.to_numpy()
            entry = {"after": rate(part["after"], g)}
            if "before" in part:
                entry["before"] = rate(part["before"], g)
                entry["change"] = change(part["before"], part["after"], g)
            out[attack][name] = entry
    return out


def old_split_report(version: str, jobs: int) -> dict:
    """The test split that gave 99.97%. Most of its essays have a near copy in training."""
    df = pd.read_csv(DATASET)
    y = df["generated"].astype(int).to_numpy()
    groups = np.load(GROUPS)
    train, test = train_test_split(np.arange(len(y)), stratify=y, **OLD_SPLIT)
    texts = df["clean_text"].astype(str).to_numpy()[test]
    p = ModelBundle.load(MODELS_DIR / version).prob_ai(score(version, list(texts), jobs))
    flagged, y, g = p >= THRESHOLD, y[test], groups[test]
    return {
        "accuracy": rate(flagged == (y == 1), g, 200),
        "fpr": rate(flagged[y == 0], g[y == 0], 200),
        "tpr": rate(flagged[y == 1], g[y == 1], 200),
        "share_with_a_near_copy_in_training": float(np.isin(g, groups[train]).mean()),
    }


def load_suites(manifest: dict) -> pd.DataFrame:
    names = [n for n in [*DOMAIN_SUITES, "attacks.jsonl"] if n in manifest["files"]]
    suites = {n: read_suite(n, manifest) for n in names}
    return pd.concat(suites, names=["suite"]).reset_index(level=0).reset_index(drop=True)


def evaluate_version(version: str, jobs: int, old_split: bool = True) -> dict:
    """Score a model in artifacts/models/."""
    manifest = read_manifest()
    df = load_suites(manifest)
    df["s"] = score(version, list(df["text"]), jobs)
    df["p"] = ModelBundle.load(MODELS_DIR / version).prob_ai(df["s"].to_numpy())
    files = sorted(f for f in (MODELS_DIR / version).iterdir() if f.is_file())
    df["hit"] = df["p"] >= THRESHOLD
    report = build_report(version, df, manifest, {"model_sha256": hashes(files)})
    if old_split:
        if sha256_file(DATASET) != manifest["dataset_sha256"]:
            raise SystemExit(f"{DATASET} is not the dataset in evaluation/manifest.json")
        report["old_row_split"] = old_split_report(version, jobs)
    return report


def evaluate_scores(name: str, path: Path) -> dict:
    """Report on probabilities computed elsewhere."""
    manifest = read_manifest()
    df = load_suites(manifest)
    scores = pd.read_csv(path, dtype={"id": str}).set_index("id")
    if scores.index.has_duplicates or set(df["id"]) - set(scores.index):
        raise SystemExit(f"{path} needs exactly one row for each of the {len(df):,} test texts.")
    df["p"] = df["id"].map(scores["prob_ai"]).astype(float)
    if not df["p"].between(0, 1).all():
        raise SystemExit(f"{path}: prob_ai must lie between 0 and 1.")
    df["s"] = df["p"]
    own_rule = "flagged" in scores
    df["hit"] = df["id"].map(scores["flagged"]) == 1 if own_rule else df["p"] >= THRESHOLD
    model = {"scores_sha256": sha256_file(path), "own_rule": own_rule}
    return build_report(name, df, manifest, model)


def hashes(files: list[Path]) -> dict[str, str]:
    return {f.name: sha256_file(f) for f in files}


def build_report(name: str, df: pd.DataFrame, manifest: dict, model: dict) -> dict:
    names = list(df["suite"].unique())
    parts = {n: df[df["suite"] == n] for n in names}
    test = parts["in_domain_test.jsonl"]
    hit = test["hit"] == (test["label"] == 1)
    return {
        "version": name,
        "threshold": THRESHOLD,
        "bootstrap_resamples": RESAMPLES,
        **model,
        "suite_sha256": {n: manifest["files"][n]["sha256"] for n in names},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "in_domain_accuracy": rate(hit, test["group"].to_numpy()),
        "suites": {n: domain_report(parts[n]) for n in names if n != "attacks.jsonl"},
        "attacks": attack_report(parts["attacks.jsonl"]),
    }


# ---------- Markdown ----------


def pct(m: dict | None, digits: int = 1) -> str:
    """12.3% (10.1 to 14.9)"""
    if m is None:
        return "n/a"
    lo, hi = (f"{100 * v:.{digits}f}" for v in m["ci95"])
    return f"{100 * m['value']:.{digits}f}% ({lo} to {hi})"


def num(m: dict | None) -> str:
    return "n/a" if m is None else f"{m['value']:.3f} ({m['ci95'][0]:.3f} to {m['ci95'][1]:.3f})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def version_markdown(r: dict) -> str:
    rule = f"the served threshold, P(AI) >= {r['threshold']}"
    if r.get("own_rule"):
        rule = 'the model\'s own cut for "AI", and "not sure" counts as not flagged'
    out = [
        f"# Evaluation of {r['version']}",
        "Generated by `python -m evaluation`. Do not edit. Brackets hold bootstrap 95% intervals, "
        "resampled by group. FPR = human texts flagged as AI. TPR = AI texts caught. Both use "
        f"{rule}.",
        f"In-domain accuracy: {pct(r['in_domain_accuracy'], 2)}",
    ]
    human, ai = [], []
    for suite, domains in r["suites"].items():
        for domain, d in domains.items():
            if d["human"]:
                h = d["human"]
                human.append(
                    [
                        DOMAIN_SUITES[suite],
                        DISPLAY.get(domain, domain),
                        str(h["fpr"]["n"]),
                        pct(h["fpr"]),
                        pct(h["wrong_and_90pct_sure"]),
                    ]
                )
            for source, a in d["ai"].items():
                ai.append(
                    [
                        DISPLAY.get(domain, domain),
                        source,
                        str(a["tpr"]["n"]),
                        pct(a["tpr"]),
                        pct(a.get("tpr_at_1pct_fpr")),
                        num(a.get("roc_auc")),
                        pct(a.get("ece")),
                    ]
                )
    out += [
        "## Human texts",
        table(["Suite", "Domain", "Texts", "FPR", "Flagged with 90%+ confidence"], human),
        "## AI texts",
        "TPR at 1% FPR reads its threshold off the same human texts, so it shows how well the "
        "scores separate the classes, not what the served model does. Calibration error gives "
        "human and AI texts equal weight.",
        table(
            [
                "Domain",
                "AI source",
                "Texts",
                "TPR",
                "TPR at 1% FPR",
                "ROC-AUC",
                "Calibration error",
            ],
            ai,
        ),
        "## Attacks",
        "The same Ghostbuster texts before and after each change.",
    ]
    rows = []
    for attack, a in r["attacks"].items():
        for kind in ("fpr", "tpr"):
            if kind in a:
                m = a[kind]
                rows.append(
                    [
                        attack,
                        "human" if kind == "fpr" else "AI",
                        str(m["after"]["n"]),
                        pct(m.get("before")),
                        pct(m["after"]),
                        pct(m.get("change")),
                    ]
                )
    out.append(
        table(["Attack", "Texts", "n", "Flagged before", "Flagged after", "Change (points)"], rows)
    )
    if "old_row_split" in r:
        o = r["old_row_split"]
        out += [
            "## The old test split, for comparison only",
            f"{100 * o['share_with_a_near_copy_in_training']:.1f}% of these essays belong to a "
            "near-duplicate group that is also in the training split, so this is not a fair test.",
            table(
                ["Accuracy", "FPR", "TPR"],
                [[pct(o["accuracy"], 3), pct(o["fpr"], 3), pct(o["tpr"], 3)]],
            ),
        ]
    return "\n\n".join(out) + "\n"


def comparison_markdown(reports: list[dict]) -> str:
    """The README's performance table: false positives by domain first."""
    first = reports[0]
    rows = []
    for suite, domains in first["suites"].items():
        for domain, d in domains.items():
            if d["human"]:
                cells = [pct(r["suites"][suite][domain]["human"]["fpr"]) for r in reports]
                rows.append(
                    [f"{DISPLAY.get(domain, domain)}, n = {d['human']['fpr']['n']:,}", *cells]
                )
    versions = [r["version"] for r in reports]
    scored = [f"{r['version']}=<file>.csv" for r in reports if "scores_sha256" in r]
    arguments = "--versions " + " ".join(r["version"] for r in reports if "model_sha256" in r)
    arguments += f" --scores {' '.join(scored)}" if scored else ""
    out = [
        "**Human texts wrongly flagged as AI (false positive rate), by domain**",
        table(["Human text", *versions], rows),
    ]
    rows = []
    for suite, domains in first["suites"].items():
        for domain, d in domains.items():
            for source in d["ai"]:
                cells = []
                for r in reports:
                    a = r["suites"][suite][domain]["ai"][source]
                    cells += [pct(a["tpr"]), pct(a.get("tpr_at_1pct_fpr"))]
                rows.append([f"{DISPLAY.get(domain, domain)}, {source}", *cells])
    header = ["AI text"]
    for v in versions:
        header += [f"{v}: caught", f"{v}: caught at 1% FPR"]
    out += [
        "**AI texts caught (true positive rate)**",
        table(header, rows),
        "**Accuracy on the training dataset's own kind of essay**",
        table(
            ["Test set", *versions],
            [
                [
                    "Essays with no near copy in training",
                    *[pct(r["in_domain_accuracy"], 2) for r in reports],
                ]
            ]
            + (
                [
                    [
                        "Old random split, near copies in training (inflated)",
                        *[pct(r["old_row_split"]["accuracy"], 2) for r in reports],
                    ]
                ]
                if all("old_row_split" in r for r in reports)
                else []
            ),
        ),
        "Brackets hold 95% intervals from a bootstrap resampled by group. Source: "
        f"`evaluation/reports/`, written by `python -m evaluation {arguments} --update-readme`.",
    ]
    return "\n\n".join(out) + "\n"


def with_table(readme: str, block: str) -> str:
    before, rest = readme.split(START, 1)
    _, after = rest.split(END, 1)
    return f"{before}{START}\n{block}{END}{after}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--versions", nargs="+", default=[], help="folders in artifacts/models/")
    ap.add_argument("--scores", nargs="+", default=[], metavar="NAME=CSV")
    ap.add_argument("--skip-old-split", action="store_true", help="skip the inflated comparison")
    ap.add_argument("--update-readme", action="store_true", help="write the table into README.md")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    if not args.versions and not args.scores:
        ap.error("give --versions, --scores or both")

    REPORTS_DIR.mkdir(exist_ok=True)
    reports = [evaluate_version(v, args.jobs, not args.skip_old_split) for v in args.versions]
    for item in args.scores:
        name, _, path = item.partition("=")
        reports.append(evaluate_scores(name, Path(path)))
    for r in reports:
        version = r["version"]
        text = json.dumps(r, indent=2) + "\n"
        (REPORTS_DIR / f"{version}.json").write_text(text, encoding="utf-8")
        (REPORTS_DIR / f"{version}.md").write_text(version_markdown(r), encoding="utf-8")
    block = comparison_markdown(reports)
    (REPORTS_DIR / "comparison.md").write_text(block, encoding="utf-8")
    print(block)
    if args.update_readme:
        README.write_text(with_table(README.read_text(encoding="utf-8"), block), encoding="utf-8")


if __name__ == "__main__":
    main()
