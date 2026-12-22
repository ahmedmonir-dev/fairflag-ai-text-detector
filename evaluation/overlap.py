"""Two checks for copied text, run on top of the groups from near_duplicates.py.

max_overlap: what share of a text's 8-word sequences appears in one other text? Exact, up to hash
collisions, while the MinHash groups are approximate.

has_altered_copy: how similar are the correctly spelled, less common words of two texts? The
dataset holds copies with letters changed inside many words ("aaae senaaor" for "state senator").
They share almost no word sequence with the original, so both the groups and max_overlap miss
them. On the 2,217 human candidates, pairs at 0.5 or higher were nearly all altered copies, pairs
from 0.4 to 0.5 were a mix, and pairs below 0.4 were other essays on the same topic.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import blake2b
from multiprocessing import get_context

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import TfidfVectorizer

WORDS = 8
# Word similarity from which two texts count as copies. The lower value guards the test essays
# against the training data: losing a few good essays there is better than keeping a copy.
SAME_WORDS = 0.5
MAYBE_SAME_WORDS = 0.4
_POWERS = np.array([pow(1099511628211, k, 2**64) for k in range(WORDS)], dtype=np.uint64)


@lru_cache(maxsize=2_000_000)
def _word_hash(word: str) -> int:
    return int.from_bytes(blake2b(word.encode(), digest_size=8).digest(), "little")


def shingles(cleaned_text: str) -> np.ndarray:
    """Sorted unique hashes of every 8-word sequence (one hash for a shorter text)."""
    words = np.array([_word_hash(w) for w in cleaned_text.split()], dtype=np.uint64)
    if len(words) < WORDS:
        words = np.concatenate([words, np.zeros(WORDS - len(words), dtype=np.uint64)])
    m = len(words) - WORDS + 1
    h = np.zeros(m, dtype=np.uint64)
    for k in range(WORDS):
        h += words[k : k + m] * _POWERS[k]
    return np.unique(h)


class _Index:
    """Sorted (sequence hash, text number) pairs for the texts being checked."""

    def __init__(self, texts: list[str]):
        parts = [shingles(t) for t in texts]
        self.sizes = np.array([len(p) for p in parts])
        hashes = np.concatenate(parts)
        docs = np.repeat(np.arange(len(parts)), self.sizes)
        order = np.argsort(hashes, kind="stable")
        self.hashes, self.docs = hashes[order], docs[order]

    def shared(self, text: str) -> np.ndarray:
        """Number of sequences each indexed text shares with `text`."""
        q = shingles(text)
        lo = np.searchsorted(self.hashes, q, "left")
        hi = np.searchsorted(self.hashes, q, "right")
        hit = np.flatnonzero(hi > lo)
        if not len(hit):
            return np.empty(0, dtype=np.int64)
        docs = np.concatenate([self.docs[lo[i] : hi[i]] for i in hit])
        return np.bincount(docs)


_index: _Index | None = None
_others: list[str] = []


def _scan(bounds: tuple[int, int]) -> np.ndarray:
    assert _index is not None
    best = np.zeros(len(_index.sizes), dtype=np.int64)
    for text in _others[bounds[0] : bounds[1]]:
        counts = _index.shared(text)
        np.maximum(best[: len(counts)], counts, out=best[: len(counts)])
    return best


def max_overlap(texts: list[str], others: list[str], workers: int = 1) -> np.ndarray:
    """For each text, the largest share of its 8-word sequences found in one single other text.

    Both lists must already be cleaned with preprocess_utils.clean_text.
    """
    global _index, _others
    if not texts or not others:
        return np.zeros(len(texts))
    _index, _others = _Index(texts), others
    edges = np.linspace(0, len(others), max(1, workers) * 8 + 1).astype(int)
    chunks = list(zip(edges[:-1], edges[1:]))
    if workers > 1:
        # fork: the workers read the index and the texts without copying them
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
            results = list(pool.map(_scan, chunks))
    else:
        results = [_scan(c) for c in chunks]
    return np.max(results, axis=0) / _index.sizes


def fit_words(texts: list[str], sample: int = 60_000) -> TfidfVectorizer:
    """Vocabulary of words found in at least 20 and at most 5% of a sample of the texts.

    Misspelled words are too rare to enter it, and very common words say nothing about a copy.
    """
    pick = np.random.default_rng(0).choice(len(texts), min(sample, len(texts)), replace=False)
    words = TfidfVectorizer(
        lowercase=False,
        min_df=20 if len(texts) > 1000 else 1,
        max_df=0.05 if len(texts) > 1000 else 1.0,
        binary=True,
        token_pattern=r"\b[a-z]{3,}\b",
        dtype=np.float32,
    )
    return words.fit([texts[i] for i in pick])


def _vectors(words: TfidfVectorizer, texts: list[str], jobs: int) -> csr_matrix:
    parts = np.array_split(np.arange(len(texts)), jobs)
    out = Parallel(jobs)(
        delayed(words.transform)([texts[i] for i in part]) for part in parts if len(part)
    )
    return vstack(out, format="csr")


def word_similarity(
    words: TfidfVectorizer,
    texts: list[str],
    others: list[str],
    jobs: int = 1,
    at_least: float = SAME_WORDS,
) -> csr_matrix:
    """Cosine similarity of every text (row) with every other text (column), if high enough."""
    a, b = _vectors(words, texts, jobs), _vectors(words, others, jobs).T.tocsr()

    def block(i: int) -> csr_matrix:
        s = (a[i : i + 100] @ b).tocsr()
        s.data[s.data < at_least] = 0
        s.eliminate_zeros()
        return s

    return vstack(Parallel(jobs)(delayed(block)(i) for i in range(0, len(texts), 100)), "csr")


def has_altered_copy(
    words: TfidfVectorizer, texts: list[str], others: list[str], jobs: int = 1
) -> np.ndarray:
    """True for each text that has an altered copy among the others."""
    return np.diff(word_similarity(words, texts, others, jobs, MAYBE_SAME_WORDS).indptr) > 0
