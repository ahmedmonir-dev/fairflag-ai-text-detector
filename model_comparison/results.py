"""Metrics from saved scores, the same way for every model.

Each model writes data/comparison/v4/scores/<name>.npz (val and test: higher = more
likely AI) and <name>.json (size, speed). This module never sees a model, so a
transformer scored on Kaggle is measured by the same code as a local SVM.

Both cuts come from the validation split only:
  ai_cut    : highest, over domains, of the 99th percentile of human scores,
              so at most 1% of human texts are flagged in the worst domain
  human_cut : lowest, over domains, of the 5th percentile of AI scores
Above both = "likely AI", below both = "likely human", anything else = "not sure".

    python -m model_comparison.results            # writes model_comparison/TABLE-v4.md
"""

import argparse
import json

import numpy as np
import pandas as pd

from evaluation.metrics import _interval, _rank_metrics, _ranks, bootstrap_weights, rate
from model_comparison.data import OUT, ROOT, VERSION, load

SCORES = OUT / "scores"
MAX_FPR = 0.01  # human texts flagged as AI, worst validation domain
MAX_FNR = 0.05  # AI texts called human, worst validation domain. A cheaper error.
IN_DOMAIN = "in_domain_test.jsonl"
ATTACKS = "attacks.jsonl"


def save_scores(name: str, scores: dict[str, np.ndarray], meta: dict) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    np.savez(SCORES / f"{name}.npz", **{k: np.asarray(v, dtype=float) for k, v in scores.items()})
    (SCORES / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def choose_cuts(
    scores: np.ndarray,
    y: np.ndarray,
    domain: np.ndarray,
    max_fpr: float = MAX_FPR,
    max_fnr: float = MAX_FNR,
) -> tuple[float, float]:
    """(human_cut, ai_cut) such that every domain keeps both error limits on these texts."""
    ai_cut = max(
        np.quantile(scores[(domain == d) & (y == 0)], 1 - max_fpr, method="higher")
        for d in np.unique(domain[y == 0])
    )
    human_cut = min(
        np.quantile(scores[(domain == d) & (y == 1)], max_fnr, method="lower")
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


def pairs(test: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray, np.ndarray]]:
    """(suite, domain, AI source, human rows, AI rows) for every domain that has both."""
    out = []
    for (suite, domain), d in test[test["suite"] != ATTACKS].groupby(["suite", "domain"]):
        human = d.index[d["label"] == 0].to_numpy()
        for source, ai in d[d["label"] == 1].groupby("source"):
            if len(human):
                out.append((suite, domain, source, human, ai.index.to_numpy()))
    return out


def outside_auc(s: np.ndarray, test: pd.DataFrame, w: np.ndarray) -> float:
    """Mean AUC over the unseen domains and AI sources, each counted once."""
    out = []
    for suite, _, _, h, a in pairs(test):
        if suite == IN_DOMAIN:
            continue
        both = np.r_[h, a]
        y = np.r_[np.zeros(len(h)), np.ones(len(a))]
        out.append(_rank_metrics(y, _ranks(s[both]), w[both])[0])
    return float(np.nanmean(out))


def auc_difference(a: np.ndarray, b: np.ndarray, test: pd.DataFrame, resamples: int = 300) -> dict:
    """Outside AUC of a minus b on the same texts, with a paired, grouped interval."""
    key = (test["suite"] + ":" + test["group"].astype(str)).to_numpy()
    draws = [
        outside_auc(a, test, w) - outside_auc(b, test, w) for w in bootstrap_weights(key, resamples)
    ]
    one = np.ones(len(test))
    return {
        "value": outside_auc(a, test, one) - outside_auc(b, test, one),
        "ci95": _interval(draws),
    }


def score_model(name: str, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    s = np.load(SCORES / f"{name}.npz")
    for k, d in (("val", val), ("test", test)):
        if len(s[k]) != len(d):
            raise ValueError(f"{name}: {k} has {len(s[k])} scores for {len(d)} texts")
    cuts = choose_cuts(s["val"], val["label"].to_numpy(), val["domain"].to_numpy())
    out = {"name": name, "cuts": cuts}
    out |= json.loads((SCORES / f"{name}.json").read_text(encoding="utf-8"))
    out["validation"] = validation_summary(s["val"], val, cuts)
    got = decide(s["test"], *cuts)
    out["rows"] = answers(got, test)
    auc = {
        (suite, domain, source): _rank_metrics(
            np.r_[np.zeros(len(h)), np.ones(len(a))],
            _ranks(s["test"][np.r_[h, a]]),
            np.ones(len(h) + len(a)),
        )
        for suite, domain, source, h, a in pairs(test)
    }
    for r in out["rows"]:
        k = (r["suite"], r["domain"], r["source"])
        if r["label"] == 1 and k in auc:
            r["auc"], r["tpr_at_1pct_fpr"] = auc[k]
    out["summary"] = summarise(out["rows"])
    if "test_raw" in s:
        out["outside_auc_on_original_text"] = outside_auc(s["test_raw"], test, np.ones(len(test)))
    return out


def answers(got: np.ndarray, d: pd.DataFrame) -> list[dict]:
    """How often each answer is given, per suite, domain, truth and source."""
    rows = []
    d = d.reset_index(drop=True)
    for (suite, domain, label, source), idx in d.groupby(
        ["suite", "domain", "label", "source"], sort=False
    ).indices.items():
        g = got[idx]
        rows.append(
            {
                "suite": suite,
                "domain": domain,
                "label": int(label),
                "source": source,
                "n": len(idx),
                "said_ai": rate(g == 1, d["group"].to_numpy()[idx], 300),
                "said_human": float((g == 0).mean()),
                "not_sure": float((g == -1).mean()),
            }
        )
    return rows


def validation_summary(s: np.ndarray, val: pd.DataFrame, cuts: tuple[float, float]) -> dict:
    """What a model may be chosen on. Every domain counts once."""
    got, aucs, caught, unsure = decide(s, *cuts), [], [], {0: [], 1: []}
    for idx in val.groupby("domain").indices.values():
        y = val["label"].to_numpy()[idx]
        aucs.append(_rank_metrics(y, _ranks(s[idx]), np.ones(len(idx)))[0])
        caught.append((got[idx][y == 1] == 1).mean())
        for label in (0, 1):
            unsure[label].append((got[idx][y == label] == -1).mean())
    return {
        "auc": float(np.mean(aucs)),
        "worst_domain_auc": float(np.min(aucs)),
        "ai_caught": float(np.mean(caught)),
        "not_sure_human": float(np.mean(unsure[0])),
        "not_sure_ai": float(np.mean(unsure[1])),
    }


def generator_table(res: list[dict], val: pd.DataFrame) -> str:
    """Validation AI texts called "likely AI", for each AI model that wrote them."""
    ai = np.flatnonzero(val["label"] == 1)
    rows = []
    for generator, idx in val.iloc[ai].groupby("generator").indices.items():
        cells = []
        for m in res:
            s = np.load(SCORES / f"{m['name']}.npz")["val"][ai[idx]]
            cells.append(percent(float((decide(s, *m["cuts"]) == 1).mean())))
        rows.append([generator, str(len(idx)), *cells])
    return markdown_table(["Written by", "n", *[m["name"] for m in res]], rows)


def summarise(rows: list[dict]) -> dict:
    """One line per model. "Outside" = every test domain except the in-domain essays."""
    rows = [r for r in rows if r["suite"] != ATTACKS]
    inside = {r["label"]: r for r in rows if r["suite"] == IN_DOMAIN}
    human = [r for r in rows if r["label"] == 0 and r["suite"] != IN_DOMAIN]
    ai = [r for r in rows if r["label"] == 1 and r["suite"] != IN_DOMAIN]
    worst = max(human, key=lambda r: r["said_ai"]["value"])
    non_native = [r for r in human if r["suite"] == "non_native.jsonl"]

    def mean(part: list[dict], key: str) -> float:
        return float(np.mean([r[key]["value"] if key == "said_ai" else r[key] for r in part]))

    return {
        "outside_human_flagged": mean(human, "said_ai"),
        "worst_domain_flagged": worst["said_ai"]["value"],
        "worst_domain": worst["domain"],
        "non_native_flagged": mean(non_native, "said_ai"),
        "outside_ai_caught": mean(ai, "said_ai"),
        "outside_ai_called_human": mean(ai, "said_human"),
        "outside_not_sure_human": mean(human, "not_sure"),
        "outside_not_sure_ai": mean(ai, "not_sure"),
        "outside_auc": mean([r for r in ai if "auc" in r], "auc"),
        "inside_human_flagged": inside[0]["said_ai"]["value"],
        "inside_ai_caught": inside[1]["said_ai"]["value"],
        "inside_not_sure": float(np.mean([inside[0]["not_sure"], inside[1]["not_sure"]])),
    }


def percent(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def domain_table(res: list[dict]) -> str:
    rows = []
    for i, r in enumerate(res[0]["rows"]):
        cells = []
        for m in res:
            q = m["rows"][i]
            c = f"{percent(q['said_ai']['value'])} / {percent(q['said_human'])}"
            cells.append(c + (f" (AUC {q['auc']:.3f})" if "auc" in q else ""))
        truth = (
            f"AI, {r['source']}"
            if r["label"]
            else f"human{', ' + r['source'] if r['suite'] == ATTACKS else ''}"
        )
        rows.append([r["domain"], truth, str(r["n"]), *cells])
    return markdown_table(["Domain", "Truth", "n", *[m["name"] for m in res]], rows)


def serving_cost(m: dict) -> str:
    """Dollars per 1,000 texts on Cloud Run, from the measured time.

    Prices from cloud.google.com/run/pricing (us-central1, request-based), read on
    22 Dec 2026: $0.000024 per vCPU-second, $0.0000025 per GiB-second, $0.40 per million
    requests. Assumes the 4 cores of the timing machine and 2 GiB, one request at a time.
    Leaves out the free tier and cold starts.
    """
    seconds = m["latency_ms_p50"] / 1000
    each = seconds * (4 * 0.000024 + 2 * 0.0000025) + 0.40 / 1e6
    return f"${1000 * each:.4f}"


def summary_table(res: list[dict], part: str) -> str:
    rows = [["Texts used for training", *[f"{m['train_rows'] or 'none'}" for m in res]]]
    for k in res[0][part]:
        values = [m[part][k] for m in res]
        rows.append(
            [
                k.replace("_", " "),
                *[
                    v if isinstance(v, str) else (f"{v:.3f}" if k.endswith("auc") else percent(v))
                    for v in values
                ],
            ]
        )
    rows.append(["size, MB", *[str(m["size_mb"]) for m in res]])
    if all("latency_ms_p50" in m for m in res):
        rows.append(
            ["p50 / p95 ms", *[f"{m['latency_ms_p50']} / {m['latency_ms_p95']}" for m in res]]
        )
        rows.append(["Cloud Run cost per 1,000 texts", *[serving_cost(m) for m in res]])
    return markdown_table(["", *[m["name"] for m in res]], rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", default="linear_wc")
    args = ap.parse_args()
    val, test = load("val"), load("test")
    res = [score_model(p.stem, val, test) for p in sorted(SCORES.glob("*.npz"))]
    by_name = {m["name"]: m for m in res}
    for m in res:  # a combined model runs its parts one after the other
        if "combines" in m:
            for k in ("latency_ms_p50", "latency_ms_p95"):
                m[k] = round(sum(by_name[part][k] for part in m["combines"]), 1)
    base = np.load(SCORES / f"{args.baseline}.npz")["test"]
    versus = []
    for m in res:
        if m["name"] != args.baseline:
            d = auc_difference(np.load(SCORES / f"{m['name']}.npz")["test"], base, test)
            m["auc_vs_baseline"] = d
            lo, hi = d["ci95"]
            versus.append(f"- {m['name']}: {d['value']:+.3f} ({lo:+.3f} to {hi:+.3f})")
        if "outside_auc_on_original_text" in m:
            raw = m["outside_auc_on_original_text"]
            versus.append(f"- {m['name']} on original, not lowercased text: AUC {raw:.3f}")
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    text = "\n\n".join(
        [
            "Generated by `python -m model_comparison.results`. Do not edit.",
            "Averages count each domain (and AI source) once. Attacks are left out of them.",
            "Validation. Models are chosen on this table:",
            summary_table(res, "validation"),
            "Validation AI texts called AI, by the model that wrote them:",
            generator_table(res, val),
            "Frozen test sets. They confirm the choice, they do not make it:",
            summary_table(res, "summary"),
            f"Mean outside AUC minus {args.baseline}, paired grouped bootstrap, 95% interval:",
            "\n".join(versus),
            'Per domain: said "likely AI" / said "likely human". The rest is "not sure".',
            domain_table(res),
        ]
    )
    (ROOT / "model_comparison" / f"TABLE-{VERSION}.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
