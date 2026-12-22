"""Text normalisation, passage splitting and the spelling check used to rank copies."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

from preprocess_utils import clean_text

MIN_CHARS = 250  # the API accepts nothing shorter
MIN_WORDS = 50
CUT_WORDS = (120, 400)  # range of target lengths in cut_at_sentence
PASSAGE_WORDS = 350  # long documents are cut into passages of about this size

# Typographic characters depend on the source's editor, not on who wrote the text. Left alone,
# "has a curly quote" would mean "is a journal article", so every source gets the plain forms.
_PLAIN = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201b": "'", "\u2032": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
        "\u2026": "...", "\u00ad": "", "\u200b": "", "\ufeff": "", "\ufffd": "",
        "\u2044": "/",
    }
)  # fmt: skip
_ALPHA = re.compile(r"[^\W\d_]+(?:'[a-z]+)?")


# Tags that essay corpora put in place of names, such as "generic_name". Few AI essays have them.
_NAME_TAG = re.compile(r"\b[a-z]+_(?:name|school|city|state|place)\b", re.IGNORECASE)


def normalise(text: str) -> str:
    """clean_text (lowercase, no HTML or links, single spaces), plain quotes and dashes, no
    accents and no name tags."""
    t = unicodedata.normalize("NFKC", str(text)).translate(_PLAIN)
    if not t.isascii():
        t = "".join(c for c in unicodedata.normalize("NFD", t) if not unicodedata.combining(c))
    return clean_text(_NAME_TAG.sub(" ", t))


# RAID's human texts were stored as plain prose, while its generators wrote markdown, section
# labels and chat openings. Those are traces of the collection, so they are removed.
_MARKUP = [
    (re.compile(r"\\n"), "\n"),
    (
        re.compile(
            r"^\s*(?:sure|certainly|of course|here(?:'s| is| are))\b[^\n]{0,200}:[ \t]*\n", re.I
        ),
        "",
    ),
    (re.compile(r"\[(?:edit|\d+|citation needed|note \d+)\]", re.I), ""),
    (re.compile(r"\^\{[^}]*\}|\{\{[^}]*\}\}"), ""),
    (re.compile(r"^[ \t]*(?:[>#*\-=\u2022|]+[ \t]*)+", re.M), ""),
    (re.compile(r"^[ \t]*\d+[.)][ \t]+", re.M), ""),
    (re.compile(r"\*{1,3}|={2,}|_{2,}|`+"), ""),
    (
        re.compile(
            r"^[ \t]*(?:abstract|ingredients|instructions|directions|method|preparation|title)"
            r"\b[ \t]*(?::|\.|$)",
            re.I | re.M,
        ),
        "",
    ),
]


def strip_markup(text: str) -> str:
    text = str(text).translate(_PLAIN)
    for pattern, replacement in _MARKUP:
        text = pattern.sub(replacement, text)
    return text.strip()


_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?=\s+[\"'(\[]?[A-Z0-9])")
_LOOSE_PUNCTUATION = [
    (re.compile(r"\s+([,.;:!?%)\]])"), r"\1"),
    (re.compile(r"([(\[])\s+"), r"\1"),
    (re.compile(r"\s*(?:-{2,}|\u2014)\s*"), " - "),  # one way to write a dash
]


def join_punctuation(text: str) -> str:
    """Undo a corpus's typing habits: spaces before commas and full stops, "--" for a dash."""
    for pattern, replacement in _LOOSE_PUNCTUATION:
        text = pattern.sub(replacement, text)
    return text


def cut_at_sentence(text: str, target_words: int) -> str | None:
    """The whole sentences in the first target_words words.

    None if the text is shorter than that or they fill under 60% of it. Models asked for exactly
    500 words are recognisable by their length and their last sentence. Cutting a human text and
    its AI versions to the same target removes both clues.
    """
    words = list(re.finditer(r"\S+", text))
    if len(words) <= target_words:
        return None
    limit = words[target_words - 1].end()
    ends = [m.end() for m in _SENTENCE_END.finditer(text) if m.end() <= limit]
    if not ends or len(text[: ends[-1]].split()) < 0.6 * target_words:
        return None
    return text[: ends[-1]].strip()


_BOLD_LINE = re.compile(r"^\s*(?:#+\s.*|\*\*[^*]+\*\*)\s*$")
_NOTE = re.compile(r"^\W*note:", re.IGNORECASE)


def essay_body(text: str) -> str:
    """The essay without titles, letterheads, signatures and notes to the person who asked."""
    lines = [line for line in str(text).splitlines() if line.strip()]
    return "\n".join(
        line
        for line in lines
        if not _BOLD_LINE.match(line)
        and not _NOTE.match(line)
        and (len(line.split()) >= 16 or re.search(r"[.!?,:][\"')*]*\s*$", line))
    )


def long_enough(text: str) -> bool:
    return len(text) >= MIN_CHARS and text.count(" ") + 1 >= MIN_WORDS


def passages(paragraphs: Sequence[str], target_words: int = PASSAGE_WORDS) -> list[str]:
    """Join whole paragraphs into passages of at least target_words; the tail joins the last one."""
    out: list[list[str]] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        current.append(paragraph)
        size += len(paragraph.split())
        if size >= target_words:
            out.append(current)
            current, size = [], 0
    if current:
        if out and size < target_words // 2:
            out[-1] += current
        else:
            out.append(current)
    return ["\n".join(p) for p in out]


def build_vocabulary(texts: Iterable[str], min_texts: int = 5) -> set[str]:
    """Words used in at least min_texts of the (human, unaltered) texts."""
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(set(_ALPHA.findall(t)))
    return {w for w, c in counts.items() if c >= min_texts}


def unknown_word_share(text: str, vocabulary: set[str]) -> float:
    words = _ALPHA.findall(text)
    return sum(w not in vocabulary for w in words) / len(words) if words else 1.0
