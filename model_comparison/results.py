"""Metrics from saved scores, the same way for every model.

Each model writes data/comparison/scores/<name>.npz (val, test, ood: higher = more
likely AI) and <name>.json (size, latency, cost). This module never sees a model,
so a transformer scored on Kaggle is measured by the same code as a local SVM.

Thresholds come from validation human and AI texts only:
  ai_cut    : highest, over domains, of the 99th percentile of human scores
  human_cut : lowest, over domains, of the 1st percentile of AI scores
Above both = "likely AI", below both = "likely human", anything else = "not sure".

    python -m model_comparison.results            # writes model_comparison/TABLE.md
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model_comparison.data import OUT, ROOT, load

SCORES = OUT / "scores"
MAX_FPR = 0.01
MAX_FNR = 0.01


def save_scores(name: str, scores: dict[str, np.ndarray], meta: dict) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    np.savez(SCORES / f"{name}.npz", **{k: np.asarray(v, dtype=float) for k, v in scores.items()})
    (SCORES / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def choose_cuts(scores: np.ndarray, y: np.ndarray, domain: np.ndarray) -> tuple[float, float]:
    """(human_cut, ai_cut) such that every domain keeps both error limits on these texts."""
    ai_cut = max(
        np.quantile(scores[(domain == d) & (y == 0)], 1 - MAX_FPR, method="higher")
        for d in np.unique(domain[y == 0])
    )
    human_cut = min(
        np.quantile(scores[(domain == d) & (y == 1)], MAX_FNR, method="lower")
        for d in np.unique(domain[y == 1])
    )
    return float(human_cut), float(ai_cut)


def decide(scores: np.ndarray, human_cut: float, ai_cut: float) -> np.ndarray:
    """1 = likely AI, 0 = likely human, -1 = not sure.

    On easy data the two cuts can cross. The scores between them then break one
    of the two limits, so they are "not sure" as well.
    """
    low, high = min(human_cut, ai_cut), max(human_cut, ai_cut)
    return np.where(scores > high, 1, np.where(scores < low, 0, -1))


def bootstrap(values: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of a mean. Every row is its own group: the split keeps one per group."""
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def score_model(name: str, frames: dict[str, pd.DataFrame]) -> dict:
    s = np.load(SCORES / f"{name}.npz")
    for k, d in frames.items():
        if len(s[k]) != len(d):
            raise ValueError(f"{name}: {k} has {len(s[k])} scores for {len(d)} texts")
    val, test, ood = frames["val"], frames["test"], frames["ood"]
    cuts = choose_cuts(s["val"], val["label"].to_numpy(), val["domain"].to_numpy())
    out = {"name": name, "cuts": cuts, "rows": []}
    out |= json.loads((SCORES / f"{name}.json").read_text(encoding="utf-8"))
    y = test["label"].to_numpy()
    out["test_auc"] = float(roc_auc_score(y, s["test"]))
    parts = [("student essays", 0, s["test"][y == 0]), ("student essays", 1, s["test"][y == 1])]
    for (domain, label), idx in ood.groupby(["domain", "label"]).indices.items():
        parts.append((domain, label, s["ood"][idx]))
    human = {d: v for d, lab, v in parts if lab == 0}
    for domain, label, v in parts:
        got = decide(v, *cuts)
        row = {
            "domain": domain,
            "label": int(label),
            "n": len(v),
            "said_ai": float((got == 1).mean()),
            "said_human": float((got == 0).mean()),
            "not_sure": float((got == -1).mean()),
            "said_ai_ci": bootstrap(got == 1),
        }
        if label == 1:
            h = human[domain.rsplit(" ", 1)[0] if domain != "student essays" else domain]
            row["auc"] = float(roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(v))], np.r_[h, v]))
            row["tpr_at_1fpr"] = float((v > np.quantile(h, 0.99)).mean())
        out["rows"].append(row)
    return out


def summarise(m: dict) -> dict:
    """One line per model. "Outside" means every domain except the student essays."""
    rows = m["rows"]
    inside = {r["label"]: r for r in rows if r["domain"] == "student essays"}
    human = [r for r in rows if r["label"] == 0 and r["domain"] != "student essays"]
    ai = [r for r in rows if r["label"] == 1 and r["domain"] != "student essays"]
    worst = max(human, key=lambda r: r["said_ai"])
    return {
        "inside_human_flagged": inside[0]["said_ai"],
        "inside_ai_caught": inside[1]["said_ai"],
        "inside_not_sure": float(np.mean([inside[0]["not_sure"], inside[1]["not_sure"]])),
        "outside_human_flagged_mean": float(np.mean([r["said_ai"] for r in human])),
        "outside_human_flagged_worst": worst["said_ai"],
        "outside_worst_domain": worst["domain"],
        "outside_ai_caught": float(np.mean([r["said_ai"] for r in ai])),
        "outside_not_sure_human": float(np.mean([r["not_sure"] for r in human])),
        "outside_not_sure_ai": float(np.mean([r["not_sure"] for r in ai])),
        "outside_auc": float(np.mean([r["auc"] for r in ai])),
        "outside_tpr_at_1fpr": float(np.mean([r["tpr_at_1fpr"] for r in ai])),
    }


def paired_auc_difference(
    a: np.ndarray, b: np.ndarray, ood: pd.DataFrame, n: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean outside AUC of a minus b, with a 95% interval from the same resampled texts."""
    rng = np.random.default_rng(seed)
    idx = ood.groupby(["domain", "label"]).indices
    pairs = [(idx[(d.rsplit(" ", 1)[0], 0)], v) for (d, lab), v in idx.items() if lab == 1]

    def diff(resample: bool) -> float:
        out = []
        for h, k in pairs:
            if resample:
                h, k = rng.choice(h, len(h)), rng.choice(k, len(k))
            y = np.r_[np.zeros(len(h)), np.ones(len(k))]
            both = np.r_[h, k]
            out.append(roc_auc_score(y, a[both]) - roc_auc_score(y, b[both]))
        return float(np.mean(out))

    draws = [diff(True) for _ in range(n)]
    return diff(False), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def percent(x: float) -> str:
    return f"{100 * x:.1f}%"


def domain_table(res: list[dict]) -> str:
    names = [m["name"] for m in res]
    lines = ["| Domain | Truth | n | " + " | ".join(names) + " |", "|---" * (3 + len(names)) + "|"]
    for i, r in enumerate(res[0]["rows"]):
        cells = []
        for m in res:
            q = m["rows"][i]
            c = " / ".join(percent(q[k]) for k in ("said_ai", "said_human", "not_sure"))
            cells.append(c + (f" (AUC {q['auc']:.3f})" if "auc" in q else ""))
        truth = "AI" if r["label"] else "human"
        lines.append(f"| {r['domain']} | {truth} | {r['n']} | " + " | ".join(cells) + " |")
    return "Each cell: said AI / said human / not sure\n\n" + "\n".join(lines)


def summary_table(res: list[dict]) -> str:
    keys = list(res[0]["summary"])
    lines = ["| Model | " + " | ".join(keys) + " | size MB | p50 / p95 ms |"]
    lines.append("|---" * (3 + len(keys)) + "|")
    for m in res:
        cells = [
            v if isinstance(v, str) else (f"{v:.3f}" if "auc" in k else percent(v))
            for k, v in m["summary"].items()
        ]
        speed = f"{m['latency_ms_p50']} / {m['latency_ms_p95']}"
        lines.append(f"| {m['name']} | " + " | ".join(cells) + f" | {m['size_mb']} | {speed} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="svm_recipe")
    args = ap.parse_args()
    frames = {k: load(k) for k in ("val", "test", "ood")}
    res = [score_model(p.stem, frames) for p in sorted(SCORES.glob("*.npz"))]
    base = np.load(SCORES / f"{args.baseline}.npz")["ood"]
    versus = [f"Mean outside AUC against {args.baseline}, paired bootstrap 95% interval:", ""]
    for m in res:
        m["summary"] = summarise(m)
        if m["name"] == args.baseline:
            continue
        own = np.load(SCORES / f"{m['name']}.npz")["ood"]
        m["auc_vs_baseline"] = paired_auc_difference(own, base, frames["ood"])
        d, lo, hi = m["auc_vs_baseline"]
        versus.append(f"- {m['name']}: {d:+.3f} ({lo:+.3f} to {hi:+.3f})")
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    text = "\n\n".join([summary_table(res), "\n".join(versus), domain_table(res)]) + "\n"
    (ROOT / "model_comparison" / "TABLE.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
