"""Near-duplicate detection on word sequences.

Two texts are near-duplicates when they share a large part of their 3-word sequences, measured
against the shorter text. Unlike the union-find in research/near_duplicates.py, a text is compared
only with the texts already kept. A chain of loosely related essays therefore can't merge into one
huge group, and no two kept texts are near-duplicates of each other (up to sampling error).
"""

import re
import zlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize as l2_normalize

SAME_TEXT = 0.30  # copies sit above about 0.3 and different essays on one prompt mostly below 0.2
TEST_OVERLAP = 0.20  # stricter: when in doubt, a text that resembles a test text is dropped
SAMPLE = 4  # inside the dataset, compare 1 in 4 sequences to save memory
SAME_WORDS = 0.65  # copies score above about 0.7 and different essays on one prompt below 0.6
MAX_TEXTS = 300  # sequences found in more texts than this are prompt wording or quoted sources

_PRIME = np.uint64(1099511628211)
_MIX = np.uint64(0x9E3779B97F4A7C15)
_WORD = re.compile(r"\w+")


def shingles(text: str, n: int, sample: int = 1) -> np.ndarray:
    """Sorted unique 64-bit hashes of the text's n-word sequences, stable across runs."""
    words = _WORD.findall(text)
    if len(words) < n:
        return np.empty(0, np.uint64)
    ids = np.fromiter((zlib.crc32(w.encode()) for w in words), np.uint64, len(words))
    h = np.zeros(len(ids) - n + 1, np.uint64)
    for k in range(n):
        h = h * _PRIME + ids[k : k + len(h)] + np.uint64(1)
    h ^= h >> np.uint64(29)
    h *= _MIX
    h ^= h >> np.uint64(32)
    h = np.unique(h)
    return h[h % np.uint64(sample) == 0] if sample > 1 else h


def _shingle_chunk(args: tuple[list[str], int, int]) -> tuple[np.ndarray, np.ndarray]:
    texts, n, sample = args
    rows = [shingles(t, n, sample) for t in texts]
    return np.array([len(r) for r in rows]), np.concatenate(rows) if rows else np.empty(0, "u8")


def shingle_all(
    texts: Sequence[str], n: int, sample: int = 1, workers: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """(row start offsets, hashes) for all texts, computed in parallel."""
    step = 4000
    jobs = [(list(texts[i : i + step]), n, sample) for i in range(0, len(texts), step)]
    if len(jobs) <= 1 or workers == 1:
        parts = [_shingle_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_shingle_chunk, jobs))
    if not parts:
        return np.zeros(1, np.int64), np.empty(0, np.uint64)
    lengths = np.concatenate([p[0] for p in parts])
    return np.r_[0, np.cumsum(lengths)], np.concatenate([p[1] for p in parts])


def _matrix(offsets: np.ndarray, columns: np.ndarray, n_columns: int) -> csr_matrix:
    data = np.ones(len(columns), np.int32)
    return csr_matrix((data, columns, offsets), shape=(len(offsets) - 1, n_columns))


def assign_groups(texts: Sequence[str], workers: int = 4, block: int = 4000) -> np.ndarray:
    """For each text, the index of the kept text it duplicates (its own index if it is kept).

    Texts are visited in order, so put the ones you prefer to keep first.
    """
    n = len(texts)
    offsets, hashes = shingle_all(texts, 3, SAMPLE, workers)
    _, columns, counts = np.unique(hashes, return_inverse=True, return_counts=True)
    sizes = np.diff(offsets)
    row_of = np.repeat(np.arange(n), sizes)
    # Drop sequences that link nothing (seen once) or too much (prompt wording, quoted sources).
    common = (counts > MAX_TEXTS)[columns]
    useful = ((counts > 1) & (counts <= MAX_TEXTS))[columns]
    size = sizes - np.bincount(row_of[common], minlength=n)
    kept_offsets = np.r_[0, np.cumsum(np.bincount(row_of[useful], minlength=n))]
    x = _matrix(kept_offsets, columns[useful], len(counts))
    x_t = x.T.tocsr()

    def similar_pairs(start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hits = (x[start : start + block] @ x_t).tocoo()
        row = start + hits.row
        ratio = hits.data / _smaller(size[row], size[hits.col])
        pairs = (hits.col < row) & (ratio >= SAME_TEXT)
        return row[pairs], hits.col[pairs], ratio[pairs]

    # scipy releases the interpreter lock while multiplying, so threads are enough here.
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(similar_pairs, range(0, n, block)))
    row, col, ratio = (np.concatenate([p[k] for p in parts]) for k in range(3))
    order = np.lexsort((col, -ratio, row))  # per text, the most similar earlier text first

    parent = np.arange(n)
    # Exact copies first: cheap, and works for texts too short to compare by sequences.
    first: dict[str, int] = {}
    for i, t in enumerate(texts):
        parent[i] = first.setdefault(t, i)
    exact = parent != np.arange(n)
    is_kept = ~exact
    # Pairs come sorted by text, so every earlier text is settled when its turn comes.
    for r, c in zip(row[order].tolist(), col[order].tolist()):
        if is_kept[r] and is_kept[c]:
            is_kept[r] = False
            parent[r] = c
    # An exact copy points at its first occurrence, which may itself be a near-copy.
    return parent[parent]


def _smaller(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # The floor stops very short sets from matching on a handful of shared sequences.
    return np.maximum(np.minimum(a, b), 10)


def max_overlap(
    texts: Sequence[str], reference: Sequence[str], n: int, workers: int = 4, block: int = 1000
) -> np.ndarray:
    """For each text, its highest overlap with any single reference text, on all n-word sequences.

    Overlap = shared sequences / sequences in the shorter of the two. Everyday phrases, found in
    more than MAX_TEXTS reference texts, don't count as shared.
    """
    ref_offsets, ref_hashes = shingle_all(reference, n, 1, workers)
    vocabulary, counts = np.unique(ref_hashes, return_counts=True)
    vocabulary = vocabulary[counts <= MAX_TEXTS]
    if not len(vocabulary) or not len(texts):
        return np.zeros(len(texts))
    counted = np.isin(ref_hashes, vocabulary)
    ref_row = np.repeat(np.arange(len(reference)), np.diff(ref_offsets))[counted]
    ref_hashes = ref_hashes[counted]
    ref_size = np.bincount(ref_row, minlength=len(reference))
    ref_offsets = np.r_[0, np.cumsum(ref_size)]
    ref_t = _matrix(ref_offsets, np.searchsorted(vocabulary, ref_hashes), len(vocabulary)).T.tocsr()
    offsets, hashes = shingle_all(texts, n, 1, workers)

    def best(start: int) -> np.ndarray:
        stop = min(len(texts), start + block)
        h = hashes[offsets[start] : offsets[stop]]
        sizes = np.diff(offsets[start : stop + 1])
        position = np.minimum(np.searchsorted(vocabulary, h), len(vocabulary) - 1)
        found = vocabulary[position] == h
        rows = np.repeat(np.arange(stop - start), sizes)[found]
        row_offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=stop - start))]
        hits = (_matrix(row_offsets, position[found], len(vocabulary)) @ ref_t).tocoo()
        out = np.zeros(stop - start)
        ratio = hits.data / _smaller(sizes[hits.row], ref_size[hits.col])
        np.maximum.at(out, hits.row, ratio)
        return out

    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(best, range(0, len(texts), block))))


def max_word_similarity(
    texts: Sequence[str],
    reference: Sequence[str],
    vocabulary: set[str],
    workers: int = 4,
    block: int = 250,
) -> np.ndarray:
    """For each text, its highest cosine similarity with any reference text, on the set of
    correctly spelled words in each.

    Many essays in the original dataset are copies with letters swapped inside words ("ahe
    presidena of ahe uniaed saaaes"). They share few word sequences with their clean twin, but
    the words left unaltered still give them away.
    """
    if not len(texts) or not len(reference):
        return np.zeros(len(texts))
    vectorizer = CountVectorizer(
        vocabulary=sorted(vocabulary), binary=True, token_pattern=r"[^\W\d_]+(?:'[a-z]+)?",
        lowercase=False, dtype=np.float32,
    )  # fmt: skip
    x = l2_normalize(vectorizer.transform(texts))
    ref_t = l2_normalize(vectorizer.transform(reference)).T.tocsr()

    def best(start: int) -> np.ndarray:
        return (x[start : start + block] @ ref_t).max(axis=1).toarray().ravel()

    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(best, range(0, len(texts), block))))
