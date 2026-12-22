"""The dataset builder: label mapping, near-duplicates, test-text removal, balance, hash."""

import random

import numpy as np
import pandas as pd
import pytest

from data_pipeline import labels, sources
from data_pipeline.balance import balance
from data_pipeline.build import build, content_hash
from data_pipeline.neardup import assign_groups, max_overlap, max_word_similarity
from data_pipeline.sources import hape2_text
from data_pipeline.text import (
    CUT_WORDS,
    cut_at_sentence,
    essay_body,
    join_punctuation,
    normalise,
    passages,
    strip_markup,
    unknown_word_share,
)

WORDS = [a + b + c for a in "bdfgklmnprst" for b in "aeiou" for c in ("n", "rt", "sk", "ll", "m")]


def essay(seed: int, n: int = 120) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n))


def edit(text: str, every: int) -> str:
    return " ".join("zzz" if i % every == 0 else w for i, w in enumerate(text.split()))


# ---------- Labels ----------
def test_mage_labels_are_flipped():
    # MAGE: 0 = machine, 1 = human. Here: 0 = human, 1 = AI.
    assert labels.from_mage(pd.Series([0, 1, "0", "1"])).tolist() == [1, 0, 1, 0]


def test_mage_loader_agrees_with_the_source_column(monkeypatch, tmp_path):
    # `src` names the writer, so it checks the numeric label independently.
    path = tmp_path / "m.csv"
    path.write_text("text,label,src\na,1,cnn_human\nb,0,cnn_gpt4\n")
    monkeypatch.setattr(sources, "fetch_url", lambda *a: path)
    df = sources.load_mage_ood(tmp_path)
    assert (df["label"] == labels.HUMAN).tolist() == df["src"].str.endswith("_human").tolist()


@pytest.mark.parametrize("bad", [2, None, "human"])
def test_unknown_labels_are_refused(bad):
    with pytest.raises(ValueError):
        labels.from_mage(pd.Series([0, 1, bad]))


def test_repo_and_raid_labels():
    assert labels.from_repo(pd.Series([0, 1])).tolist() == [0, 1]
    assert labels.from_raid(pd.Series(["human", "gpt4", "mpt-chat"])).tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        labels.from_raid(pd.Series(["human", None]))


# ---------- Text ----------
def test_typography_does_not_reveal_the_source():
    assert (
        normalise("\u201cIt\u2019s\u201d \u2014 <b>so</b>\u2026\n\nyes") == '"it\'s" - so ... yes'
    )


def test_name_tags_and_accents_are_removed():
    assert normalise("Dear generic_name, the caf\u00e9 at Generic_School") == "dear , the cafe at"


def test_markup_from_the_generators_is_removed():
    text = (
        "Sure! Here's a recipe:\n## Soup\n\n**Ingredients:**\n* 2 cups water\n- 1/2 onion\n\n"
        "Instructions:\n1. Boil it.[2]\n2. Method acting is fine."
    )
    assert strip_markup(text).split() == (
        "Soup 2 cups water 1/2 onion Boil it. Method acting is fine.".split()
    )
    plain = "Here is a plain paragraph. It has 3 parts - all of them (yes) stay.\nSure they do."
    assert strip_markup(plain) == plain


def test_passages_keep_every_paragraph_and_have_no_short_tail():
    paragraphs = [essay(i, 100) for i in range(9)]
    out = passages(paragraphs, 350)
    assert "\n".join(out).split("\n") == paragraphs
    assert min(len(p.split()) for p in out) >= 175


def test_unknown_word_share():
    assert unknown_word_share("the cat saw ahe cat", {"the", "cat", "saw"}) == pytest.approx(0.2)


# ---------- Near-duplicates ----------
def test_groups_find_edited_copies_and_keep_the_first():
    texts = [essay(1), essay(2), edit(essay(1), 12), essay(3), essay(2)]
    assert assign_groups(texts, workers=1).tolist() == [0, 1, 0, 3, 1]


def test_groups_do_not_depend_on_block_size():
    texts = [edit(essay(i % 40), 9 + i // 40) for i in range(160)]
    whole = assign_groups(texts, workers=1)
    assert whole.tolist() == assign_groups(texts, workers=1, block=7).tolist()
    assert len(set(whole)) == 40


def test_overlap_measures_the_shorter_text():
    long = essay(1, 300)
    quote = " ".join(long.split()[100:160])
    overlap = max_overlap([quote, essay(2)], [long, essay(3)], 3, workers=1)
    assert overlap[0] == pytest.approx(1.0)
    assert overlap[1] < 0.05


def test_word_similarity_sees_through_swapped_letters():
    text = " ".join(w for w in essay(1, 200).split())
    altered = text.replace("t", "a")
    vocabulary = set(WORDS)
    same, other = max_word_similarity([text, essay(2, 200)], [altered], vocabulary)
    assert same > 0.65 > other


# ---------- Balance and the whole build ----------
def candidates() -> pd.DataFrame:
    rows = []
    for i in range(240):
        label = int(i % 3 == 0)
        n = 60 + 5 * (i % 60)
        source = "elife" if i % 12 == 1 else "base"
        rows.append((essay(i, n), label, "essay" if i % 2 else "news", source, f"p{i // 2}"))
    df = pd.DataFrame(rows, columns=["text", "label", "domain", "source", "parent"])
    df["generator"] = np.where(df["label"] == 1, "bot", "human")
    df["protected"] = df["source"] == "elife"
    df["n_words"] = df["text"].str.split().str.len()
    return df


def test_balance_is_exact_in_every_cell():
    out = balance(candidates().assign(rank=range(240)))
    cells = out.groupby(["domain", "length_bin", "label"]).size().unstack()
    assert len(out) > 50
    assert (cells[0] == cells[1]).all()


def test_balance_caps_each_domain():
    out = balance(candidates().assign(rank=range(240)), max_per_label=10)
    assert out.groupby(["domain", "label"]).size().max() <= 10


@pytest.fixture(autouse=True)
def small_vocabulary(monkeypatch):
    monkeypatch.setattr("data_pipeline.build.build_vocabulary", lambda texts: set(WORDS) | {"zzz"})


def test_build_removes_copies_of_test_texts_and_repeats_its_hash():
    df = candidates()
    test_texts = pd.DataFrame(
        {"text": [edit(df["text"][i], 10) for i in (5, 6, 7)], "suite": "ghostbuster/essay"}
    )
    first, report = build(df, test_texts, workers=1)
    assert report["near-copy of a test text"] == {"base": 3}
    assert not set(df["text"][[5, 6, 7]]) & set(first["text"])
    assert report["check"]["near-copies of test texts"] == 0

    shuffled = df.sample(frac=1, random_state=3).reset_index(drop=True)
    second, _ = build(shuffled, test_texts, workers=1)
    assert content_hash(first) == content_hash(second)


def test_build_never_splits_a_group():
    out, _ = build(candidates(), pd.DataFrame({"text": [essay(9999)], "suite": "x"}), workers=1)
    assert out.groupby("group")["split"].nunique().max() == 1
    assert set(out["split"]) == {"train", "validation"}


def test_build_drops_texts_with_both_labels():
    df = candidates()
    twin = df.iloc[[1]].assign(label=1, parent="other", source="base")
    out, report = build(
        pd.concat([df, twin], ignore_index=True),
        pd.DataFrame({"text": [essay(9999)], "suite": "x"}),
        workers=1,
    )
    assert sum(report["same text labelled both human and AI"].values()) == 2
    assert df["text"][1] not in set(out["text"])


# ---------- Source parsers ----------
def test_raid_rows_survive_quotes_line_breaks_and_chunk_edges():
    ids = [f"{i:08x}-0000-4000-8000-000000000000" for i in range(4)]

    def row(i, model, attack, domain, text):
        return f'{ids[i]},{ids[i]},{ids[i]},{model},,,{attack},{domain},"T, x",,"{text}"\n'

    data = (
        "header\n"
        + row(0, "human", "none", "news", 'He said ""no"",\nthen left.')
        + row(1, "gpt4", "synonym", "news", "attacked")
        + row(2, "gpt4", "none", "code", "print()")
        + row(3, "gpt4", "none", "books", "Fine.")
    ).encode()
    rows = sources.raid_rows(data, len(data))
    assert [r[1:] for r in rows] == [
        ["human", "news", 'He said "no",\nthen left.'],
        ["gpt4", "books", "Fine."],
    ]
    # Any cut point: each row is read by exactly one of two neighbouring chunks.
    for cut in range(1, len(data) - 1):
        left = sources.raid_rows(data, cut)
        right = sources.raid_rows(data[cut:], len(data))
        assert left + right == rows


ELIFE = """<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
<article-id pub-id-type="publisher-id">1</article-id>
<article-categories><subj-group subj-group-type="display-channel"><subject>{kind}</subject>
</subj-group></article-categories><pub-date><year>{year}</year></pub-date>
<permissions><license xlink:href="{licence}"/></permissions></article-meta></front>
<body><p>One two three four five six seven eight nine ten eleven twelve thirteen fourteen
fifteen (<xref ref-type="bibr">Smith, 2010</xref>; <xref ref-type="bibr">Jones, 2011</xref>).</p>
</body></article>"""
BY = "http://creativecommons.org/licenses/by/4.0/"


def test_elife_keeps_old_openly_licensed_essays_without_citations():
    doc_id, paragraphs = sources.parse_elife(
        ELIFE.format(kind="Insight", year=2015, licence=BY).encode()
    )
    assert doc_id == "1"
    assert paragraphs[0].endswith("fourteen fifteen.")
    for kind, year, licence in [
        ("Research Article", 2015, BY),
        ("Insight", 2023, BY),
        ("Insight", 2015, "http://example.com/all-rights-reserved"),
    ]:
        assert (
            sources.parse_elife(ELIFE.format(kind=kind, year=year, licence=licence).encode())
            is None
        )


# ---------- v4 sources ----------
def test_human_and_ai_versions_are_cut_to_the_same_target():
    sentences = " ".join(f"Sentence number {i} has exactly seven words." for i in range(100))
    human, ai = hape2_text(sentences, "acad_0001"), hape2_text(sentences + " Extra.", "acad_0001")
    assert human == ai
    assert human.endswith("words.")
    assert CUT_WORDS[0] * 0.6 <= len(human.split()) <= CUT_WORDS[1]
    lengths = {len(hape2_text(sentences, f"acad_{i}").split()) for i in range(30)}
    assert len(lengths) > 10


def test_cut_needs_enough_text_and_a_sentence_end():
    assert cut_at_sentence("Too short. Really.", 50) is None
    assert cut_at_sentence("word " * 200, 50) is None


def test_loose_punctuation_is_joined():
    assert join_punctuation("Well , yes ( I think ) .") == "Well, yes (I think)."
    assert join_punctuation("wait--what") == join_punctuation("wait\u2014what") == "wait - what"


def test_essay_body_drops_titles_signatures_and_notes():
    body = "This is the first real paragraph of the essay, and it ends with a full stop."
    note = "*Note: I didn't have the article.*"
    text = f"**A Title?**\n\n{note}\n\nDear Principal,\n\n{body}\n\nA Grade 8 Student"
    assert essay_body(text) == f"Dear Principal,\n{body}"
