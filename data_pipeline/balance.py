"""Make the label independent of domain and length."""

import hashlib

import numpy as np
import pandas as pd

LENGTH_EDGES = [0, 100, 150, 200, 250, 300, 350, 400, 500, 600, 800, 10**9]
MAX_PER_LABEL = 15_000  # per domain, so student essays don't drown the other kinds of writing


def stable_rank(key: str, seed: int = 0) -> int:
    """A pseudo-random number that depends only on the key, not on row order or library version."""
    return int.from_bytes(hashlib.blake2b(f"{seed}|{key}".encode(), digest_size=8).digest(), "big")


def length_bin(n_words: pd.Series) -> pd.Series:
    return pd.Series(
        np.digitize(n_words, LENGTH_EDGES[1:-1]), index=n_words.index, name="length_bin"
    )


def _pick(cell: pd.DataFrame, k: int) -> pd.Index:
    """k rows: protected sources first, then round-robin over source and generator."""
    order = cell.sort_values("rank")
    turn = order.groupby(["protected", "source", "generator"]).cumcount()
    turn = turn.where(~order["protected"], -1)
    return order.assign(turn=turn).sort_values(["turn", "rank"]).index[:k]


def balance(df: pd.DataFrame, max_per_label: int = MAX_PER_LABEL) -> pd.DataFrame:
    """Equal numbers of human and AI texts in every (domain, length bin) cell.

    Needs columns domain, label, source, generator, protected, n_words and rank.
    """
    df = df.assign(length_bin=length_bin(df["n_words"]))
    chosen = []
    for _, dom in df.groupby("domain", sort=True):
        counts = dom.groupby(["length_bin", "label"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=[0, 1], fill_value=0)
        quota = counts.min(axis=1)
        if quota.sum() > max_per_label:
            quota = (quota * (max_per_label / quota.sum())).astype(int)
        for (b, _), cell in dom.groupby(["length_bin", "label"], sort=True):
            chosen.append(_pick(cell, int(quota[b])))
    index = chosen[0].append(chosen[1:]) if chosen else df.index[:0]
    return df.loc[index]
