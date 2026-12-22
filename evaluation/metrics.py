"""Metrics with bootstrap 95% intervals, resampled by group.

Texts that belong together (copies of one essay, texts written from one prompt, articles by one
journalist) are drawn together. Treating them as independent would make the intervals too narrow.
"""

from collections.abc import Iterator

import numpy as np
from scipy.stats import beta

RESAMPLES = 1000
SEED = 20261222


def _weighted_rate(hit: np.ndarray, w: np.ndarray) -> float:
    total = w.sum()
    return float((hit * w).sum() / total) if total else float("nan")


def auc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """ROC-AUC: chance that a random AI text scores above a random human text. Ties count half."""
    return _rank_metrics(y, _ranks(s), w)[0]


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, w: np.ndarray, max_fpr: float = 0.01) -> float:
    """Share of AI texts caught at the loosest threshold that flags at most 1% of human texts.

    The threshold is read off the test texts, so this describes how well the scores separate the
    two classes. It is never a threshold to serve.
    """
    return _rank_metrics(y, _ranks(s), w, max_fpr)[1]


def _ranks(s: np.ndarray) -> np.ndarray:
    return np.unique(s, return_inverse=True)[1]


def _rank_metrics(
    y: np.ndarray, ranks: np.ndarray, w: np.ndarray, max_fpr: float = 0.01
) -> tuple[float, float]:
    k = ranks.max() + 1
    pos = np.bincount(ranks, w * (y == 1), k)
    neg = np.bincount(ranks, w * (y == 0), k)
    p, n = pos.sum(), neg.sum()
    if not p or not n:
        return float("nan"), float("nan")
    area = (pos * (np.cumsum(neg) - neg / 2)).sum() / (p * n)
    flagged_human = np.cumsum(neg[::-1]) / n
    allowed = flagged_human <= max_fpr + 1e-12
    return float(area), float(pos[::-1][allowed].sum() / p)


def ece(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None, bins: int = 10) -> float:
    """Expected calibration error, with human and AI texts given equal total weight.

    Equal weight keeps the number comparable between suites that hold different shares of AI text.
    """
    w = np.ones(len(y)) if w is None else w.astype(float)
    for c in (0, 1):
        total = w[y == c].sum()
        if not total:
            return float("nan")
        w = np.where(y == c, w / (2 * total), w)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    gap = np.bincount(b, w * y, bins) - np.bincount(b, w * p, bins)
    return float(np.abs(gap).sum())


def bootstrap_weights(
    groups: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED
) -> Iterator[np.ndarray]:
    """Yield one weight per text for each resample: how often its group was drawn."""
    _, code = np.unique(groups, return_inverse=True)
    k = code.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        yield np.bincount(rng.integers(0, k, k), minlength=k)[code]


def _interval(values: list[float]) -> list[float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def rate(hit: np.ndarray, groups: np.ndarray, resamples: int = RESAMPLES) -> dict:
    """A share with its interval, e.g. human texts flagged as AI."""
    hit = np.asarray(hit, dtype=float)
    value = float(hit.mean())
    n_groups = len(np.unique(groups))
    if value in (0.0, 1.0):
        # Every resample gives the same number, so the bootstrap would claim no uncertainty.
        # Use the exact binomial interval, counting groups instead of texts.
        ci = (
            [0.0, float(beta.ppf(0.975, 1, n_groups))]
            if value == 0.0
            else [float(beta.ppf(0.025, n_groups, 1)), 1.0]
        )
    else:
        ci = _interval([_weighted_rate(hit, w) for w in bootstrap_weights(groups, resamples)])
    return {"value": value, "ci95": ci, "n": len(hit), "groups": n_groups}


def change(before: np.ndarray, after: np.ndarray, groups: np.ndarray) -> dict:
    """Difference between two rates on the same texts (paired), with its interval."""
    d = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    ci = _interval([_weighted_rate(d, w) for w in bootstrap_weights(groups)])
    return {"value": float(d.mean()), "ci95": ci}


def separation(
    y: np.ndarray, s: np.ndarray, p: np.ndarray, groups: np.ndarray, resamples: int = RESAMPLES
) -> dict:
    """ROC-AUC, TPR at 1% FPR and calibration error for human and AI texts together."""
    r = _ranks(s)

    def all_three(w: np.ndarray) -> tuple[float, float, float]:
        return *_rank_metrics(y, r, w), ece(y, p, w)

    point = all_three(np.ones(len(y)))
    boot = [all_three(w) for w in bootstrap_weights(groups, resamples)]
    names = ("roc_auc", "tpr_at_1pct_fpr", "ece")
    return {
        name: {"value": point[i], "ci95": _interval([row[i] for row in boot])}
        for i, name in enumerate(names)
    }
