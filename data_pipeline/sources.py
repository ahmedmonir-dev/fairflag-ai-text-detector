"""Where every text comes from, pinned to a commit or a SHA-256, with its licence.

Training sources return a frame with: text, label, domain, source, generator, parent, protected.
`parent` ties together texts that must stay in one split, such as passages of one article or a
human text and the AI texts written from the same prompt.
"""

import csv
import hashlib
import io
import re
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_pipeline import labels
from data_pipeline.balance import stable_rank
from data_pipeline.text import (
    CUT_WORDS,
    cut_at_sentence,
    essay_body,
    join_punctuation,
    passages,
    strip_markup,
)

COLUMNS = ["text", "label", "domain", "source", "generator", "parent", "protected"]
CC_BY = "CC BY 4.0"


@dataclass(frozen=True)
class GitSource:
    url: str
    commit: str
    paths: tuple[str, ...]
    licence: str
    blob_limit: str = ""  # don't download files above this size
    checkout: bool = True  # False: read straight from the git objects


OPENSTAX = {
    "us-history": "caa0380c52894308ca89cd5ed9f8e13d1cf74292",
    "introduction-philosophy": "a49276a0db9fa4fc7cd4e5b91eaf45e47a6d4b22",
    "introduction-sociology": "8d773a22804d7b3ece8f5dda6a0b0fadd6635924",
    "american-government": "41c2d56b891d07c684b3a67270f6ef30903d0d1a",
    "introduction-political-science": "83e0892e86b9deba3a80db60ea0f93ac03deb843",
    "introduction-anthropology": "190164e6820d6bce79ecb28ca077bbff3f2d2fb7",
    "psychology": "bdfd9abe16fe3242e9afdf3963fb77916ac2f5ec",
    "business-ethics": "3e087838fb889a5ac6e083ebe3db42d6f8eee553",
    "entrepreneurship": "02df717f2868f21069a8d33b396e4c52c19e93ee",
    "introduction-intellectual-property": "1d41ef4df27586c8658628767089cd089784834b",
}

GIT_SOURCES = {
    "asap2": GitSource(
        "https://github.com/scrosseye/ASAP_2.0.git",
        "060ab225ca0984c0bf43ff222bf6bb2bc6195b6f",
        ("*.zip",),
        CC_BY,
    ),
    "elife": GitSource(
        "https://github.com/elifesciences/elife-article-xml.git",
        "0a1ed118901574fb4457fa1dcdf7b7a685940672",
        ("articles/",),
        "CC BY 3.0 / CC BY 4.0 / CC0, stated in each article",
        "60k",  # essays are short; research papers are not and stay behind
        checkout=False,
    ),
    **{
        f"openstax-{book}": GitSource(
            f"https://github.com/openstax/osbooks-{book}.git",
            commit,
            ("modules/", "collections/"),
            CC_BY,
            "300k",  # leaves the images behind
        )
        for book, commit in OPENSTAX.items()
    },
    "ghostbuster": GitSource(  # TEST ONLY
        "https://github.com/vivek3141/ghostbuster-data.git",
        "86ebd72590556a81622986fab736ab9227a948af",
        ("*.txt",),
        "CC BY 3.0 per the repository's LICENSE",
    ),
}

BASE_SHA256 = "9c524745e4ed92b54f7cdf92014a07e60d520627143d4f43735bbabcb863d968"
HF = "https://huggingface.co/datasets"
# The file holds 11 attacked copies of every text. Only the plain rows are kept on disk, and
# RAID_SHA256 is the hash of those rows.
RAID_URL = f"{HF}/liamdugan/raid/resolve/865cac74188466cb0c3b7574a10204007b57a459/train.csv"
RAID_BYTES = 11_779_491_051
RAID_SHA256 = "df4a357c9e9ea8eea1e14748e181c9dfe95ea8608b31bfc66fbc4c498ceddc66"
MAGE_URL = f"{HF}/yaful/MAGE/resolve/342663f0a2b775455c023f5d36a1341ff0ec5402"
MAGE_OOD = {  # TEST ONLY
    "test_ood_set_gpt": "b9fe1faaa45fbbad446f527da12d42e3e9e3bbd207f7ea054e81ec8e922016d2",
    "test_ood_set_gpt_para": "a587909d155447ea2768cbd8f695a7febb65cdd7414da5c3b5ff6d6397463725",
}
# v4 only. HAP-E-2 (MIT): what a human wrote next, and what each model wrote next, after the same
# 500 words. Its Claude Haiku 4.5 file is left out: the texts don't belong to the documents they are
# filed under (0 of 500 matched their own opening; 79% to 89% did for the models used here).
HAPE2_URL = (
    f"{HF}/browndw/human-ai-parallel-corpus-2/resolve/6de69a994aeb9aab6249ff4a7f800ea8c929079c"
)
HAPE2 = {
    "chunk_2": "63ee79c8c1934989465b92fde78aae834ee08a2558677e339774d189efe05c82",
    "gpt-5-mini-2025-08-07": "b30b5d85dc6eab685be7ff239316d7736b26b920ea8e3eec25433bf3be976765",
    "gpt-4o-2024-08-06": "f88b28462a5464093f772210d2b6a317e71358da0bba82c4f8cb8e5e05d4f89a",
    "gpt-4o-mini-2024-07-18": "db3e1f98367a4c271b0406a1cba46be92548dcde0bb6582844e4a2e78d743b55",
    "gemma-2-27b-it": "bb7d696d96fb869becc4cc4709ac70159ce47ecf56bee69be3376898416293b4",
    "Meta-Llama-3-70B-Instruct": "e201986ed440ba62486b63e3a4946f7b2424baee9c9cff6c95b4d0b6b7e7b5db",
}
# Podcast transcripts and film scripts are left out: they are not prose.
HAPE2_DOMAINS = {"acad": "academic", "blog": "blogs", "fic": "fiction", "news": "news articles"}
# v4 only. Essays by four models current in December 2026, on the prompts of US school essays.
DROPSLOP_URL = (
    f"{HF}/dropslop/ai-tells-student-essays/resolve/4b6a3e7f233324678a579bbb8444feb5007bd4ee"
)
DROPSLOP_SHA256 = "3ec22721d6b28ceba69efbee6ff6f2be56f7d09cbf42ac5c6ab5540893605c9b"
RAID_AI_PER_PROMPT = 6
RAID_DOMAINS = ("abstracts", "books", "news", "poetry", "recipes", "reddit", "reviews", "wiki")

ELIFE_TYPES = {"insight", "feature article", "editorial"}
LAST_HUMAN_YEAR = 2021  # ChatGPT came out in November 2022


# ---------- Fetching ----------
def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(folder), *args], check=True, capture_output=True, text=True
    ).stdout


def fetch_git(name: str, raw_dir: Path) -> Path:
    """Check out the pinned commit into raw_dir/name, unless it is already there."""
    spec, folder = GIT_SOURCES[name], raw_dir / name
    marker = folder / ".complete"
    if marker.exists() and marker.read_text() == spec.commit:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    _git(folder, "init", "-q")
    _git(folder, "config", "remote.origin.url", spec.url)
    fetch = ["fetch", "-q", "--depth", "1"]
    if spec.blob_limit:
        _git(folder, "config", "remote.origin.promisor", "true")
        fetch.append(f"--filter=blob:limit={spec.blob_limit}")
    _git(folder, *fetch, "origin", spec.commit)
    if spec.checkout:
        _git(folder, "sparse-checkout", "set", "--no-cone", *spec.paths)
        _git(folder, "checkout", "-q", "--force", spec.commit)
    marker.write_text(spec.commit)
    return folder


def fetch_url(url: str, path: Path, expected: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=120) as r, open(partial, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        partial.rename(path)
    check_sha(path, expected)
    return path


def check_sha(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path} changed: SHA-256 is {actual}, expected {expected}")


RAID_COLUMNS = ["source_id", "model", "domain", "generation"]
_RAID_ROW = re.compile(rb"(?<=\n)(?=(?:[0-9a-f]{8}-[0-9a-f-]{27},){3}[\w-]+,)")
_RAID_CHUNK = 64 << 20
_RAID_LONGEST_ROW = 1 << 20


def raid_rows(data: bytes, limit: int) -> list[list[str]]:
    """Plain rows in the wanted domains that start in data[1 : limit + 1].

    A row starts after a line break with three ids and a model name, which text never does.
    """
    starts = [m.start() for m in _RAID_ROW.finditer(data)]
    rows = []
    for start, stop in zip(starts, [*starts[1:], len(data)]):
        if start > limit:
            break
        head = data[start : start + 300].split(b",", 8)
        if head[6] == b"none" and head[7].decode() in RAID_DOMAINS:
            record = next(csv.reader(io.StringIO(data[start:stop].decode("utf-8"), newline="")))
            if len(record) != 11:
                raise ValueError(f"RAID: row with {len(record)} fields")
            rows.append([record[2], record[3], record[7], record[10]])
    return rows


def _raid_chunk(start: int) -> list[list[str]]:
    # One byte early, so a row that starts exactly at `start` still has its line break.
    stop = min(start + _RAID_CHUNK + _RAID_LONGEST_ROW, RAID_BYTES) - 1
    request = urllib.request.Request(RAID_URL, headers={"Range": f"bytes={start}-{stop}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"expected a partial response, got {r.status}")
                data = r.read()
            if len(data) != stop - start + 1:
                raise OSError("download cut short")
            return raid_rows(data, _RAID_CHUNK)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_raid(path: Path, workers: int = 8) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with ProcessPoolExecutor(workers) as pool, open(partial, "w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(RAID_COLUMNS)
            for rows in pool.map(_raid_chunk, range(0, RAID_BYTES, _RAID_CHUNK)):
                out.writerows(rows)
        partial.rename(path)
    check_sha(path, RAID_SHA256)
    return path


def _frame(rows: list[dict], source: str, domain: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["source"], df["domain"], df["generator"] = source, domain, "human"
    df["label"], df["protected"] = labels.HUMAN, True
    return df[COLUMNS]


# ---------- Training sources ----------
def load_base(path: Path) -> pd.DataFrame:
    """The course project's essays. Rows carry altered copies; the build keeps one of each."""
    check_sha(path, BASE_SHA256)
    df = pd.read_csv(path, encoding="utf-8").rename(columns={"clean_text": "text"})
    df["label"] = labels.from_repo(df["generated"])
    df["source"], df["domain"], df["protected"] = "base", "essay", False
    df["generator"] = df["label"].map({labels.HUMAN: "human", labels.AI: "unknown"})
    df["parent"] = [f"base-{i}" for i in range(len(df))]
    return df[COLUMNS]


def load_asap(raw_dir: Path) -> pd.DataFrame:
    """ASAP 2.0: US school essays from state tests. The password is in its README."""
    folder = fetch_git("asap2", raw_dir)
    frames = []
    for part in ("train", "test"):
        with zipfile.ZipFile(folder / f"ASAP_2_Final_github_{part}.zip") as z:
            z.setpassword(b"asap2_test")
            with z.open(f"ASAP_2_Final_github_{part}.csv") as f:
                frames.append(pd.read_csv(f, usecols=["essay_id", "full_text"], encoding="utf-8"))
    df = pd.concat(frames).dropna()
    rows = [{"text": t, "parent": f"asap2-{i}"} for i, t in zip(df["essay_id"], df["full_text"])]
    return _frame(rows, "asap2", "essay").assign(protected=False)


def _local(tag: object) -> str:
    return str(tag).rsplit("}", 1)[-1]


# Brackets left holding nothing but the words around a removed citation or figure link.
_EMPTY_BRACKETS = re.compile(
    r"\s*[(\[](?:[\s;,.&]|\b(?:see|e\.g|i\.e|also|and|reviewed|shown|as|in|or|for|review)\b)*[)\]]"
)


def _plain_text(node: ET.Element, skip: set[str]) -> str:
    """The element's text without citations, footnotes and similar inserts."""
    parts: list[str] = []

    def walk(e: ET.Element) -> None:
        if _local(e.tag) not in skip and e.get("ref-type") != "bibr":
            parts.append(e.text or "")
            for child in e:
                walk(child)
        parts.append(e.tail or "")

    parts.append(node.text or "")
    for child in node:
        walk(child)
    joined = re.sub(r"\s+", " ", "".join(parts))
    return re.sub(r"\s+([.,;:])", r"\1", _EMPTY_BRACKETS.sub("", joined)).strip()


def _paragraphs(root: ET.Element, tag: str, skip: set[str]) -> Iterator[str]:
    for child in root:
        name = _local(child.tag)
        if name == tag:
            text = _plain_text(child, skip)
            if len(text.split()) >= 15:
                yield text
        elif name not in skip:
            yield from _paragraphs(child, tag, skip)


ELIFE_SKIP = {"fig", "table-wrap", "disp-formula", "inline-formula", "boxed-text", "list", "fn",
              "media", "supplementary-material", "disp-quote", "sub-article"}  # fmt: skip


def parse_elife(xml: bytes) -> tuple[str, list[str]] | None:
    """(article id, paragraphs) for an essay-type article up to LAST_HUMAN_YEAR, else None."""
    root = ET.fromstring(xml)
    meta, body = root.find(".//article-meta"), root.find("body")
    if meta is None or body is None:
        return None
    kind = meta.findtext(".//subj-group[@subj-group-type='display-channel']/subject") or ""
    years = [int(y) for d in meta.findall("pub-date") if (y := d.findtext("year"))]
    link = meta.find(".//license")
    licence = "" if link is None else link.get("{http://www.w3.org/1999/xlink}href") or ""
    open_licence = re.search(r"creativecommons\.org/(licenses/by/|publicdomain/zero/)", licence)
    if kind.strip().lower() not in ELIFE_TYPES or not years or max(years) > LAST_HUMAN_YEAR:
        return None
    if not open_licence:
        return None
    doc_id = meta.findtext("article-id[@pub-id-type='publisher-id']") or ""
    return doc_id, list(_paragraphs(body, "p", ELIFE_SKIP))


def load_elife(raw_dir: Path) -> pd.DataFrame:
    """eLife Insights, features and editorials: signed essays about science and academic life."""
    folder = fetch_git("elife", raw_dir)
    commit = GIT_SOURCES["elife"].commit
    local = _git(
        folder, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype) %(objectname)"
    )
    present = {line.split()[1] for line in local.splitlines() if line.startswith("blob")}
    latest: dict[str, str] = {}  # article -> blob of its newest version
    for line in _git(folder, "ls-tree", "-r", commit, "articles").splitlines():
        info, path = line.split("\t")
        m = re.search(r"elife-(\w+)-v(\d+)\.xml$", path)
        if m and info.split()[2] in present:
            latest[m[1]] = max(latest.get(m[1], ""), f"{int(m[2]):03d} {info.split()[2]}")
    blobs = [latest[k].split()[1] for k in sorted(latest)]
    raw = subprocess.run(
        ["git", "-C", str(folder), "cat-file", "--batch"],
        input="\n".join(blobs).encode(), check=True, capture_output=True,
    ).stdout  # fmt: skip
    rows, at = [], 0
    for _ in blobs:
        end = raw.index(b"\n", at)
        size = int(raw[at:end].split()[2])
        parsed = parse_elife(raw[end + 1 : end + 1 + size])
        at = end + 1 + size + 1
        if parsed:
            rows += [{"text": p, "parent": f"elife-{parsed[0]}"} for p in passages(parsed[1])]
    return _frame(rows, "elife", "essay")


CNX_SKIP = {"figure", "table", "exercise", "note", "equation", "footnote", "media", "list",
            "metadata", "glossary", "math"}  # fmt: skip


def load_openstax(raw_dir: Path) -> pd.DataFrame:
    """Chapters of ten humanities and social science textbooks, as they stood in June 2022."""
    rows = []
    for book in OPENSTAX:
        folder = fetch_git(f"openstax-{book}", raw_dir)
        for path in sorted(folder.glob("modules/*/index.cnxml")):
            content = ET.parse(path).getroot().find("{http://cnx.rice.edu/cnxml}content")
            if content is not None:
                parent = f"openstax-{book}-{path.parent.name}"
                paragraphs = list(_paragraphs(content, "para", CNX_SKIP))
                rows += [{"text": p, "parent": parent} for p in passages(paragraphs)]
    return _frame(rows, "openstax", "essay")


def load_raid(raw_dir: Path) -> pd.DataFrame:
    """RAID's labelled train split without attacks: English prose and verse, no code."""
    path = fetch_raid(raw_dir / "raid" / "train_plain.csv")
    df = pd.read_csv(path, keep_default_na=False)
    # RAID's human Reddit posts lost these characters before release. An AI text that has one
    # would be recognised by it, so only AI texts without them are used.
    lost = df["generation"].str.contains(r"[!()\[\]>]", regex=True)
    df = df[~((df["domain"] == "reddit") & (df["model"] != "human") & lost)]
    # RAID has about 34 AI texts per human one. A few of each are plenty after balancing.
    df["turn"] = [stable_rank(f"{s}|{t}") for s, t in zip(df["source_id"], df["generation"])]
    df["turn"] = df.groupby(["source_id", df["model"] == "human"])["turn"].rank(method="first")
    df = df[df["turn"] <= RAID_AI_PER_PROMPT]
    df["generation"] = df["generation"].map(strip_markup)
    return pd.DataFrame(
        {
            "text": df["generation"],
            "label": labels.from_raid(df["model"]),
            "domain": df["domain"],
            "source": "raid",
            "generator": df["model"],
            "parent": "raid-" + df["source_id"].astype(str),
            "protected": False,
        }
    ).reset_index(drop=True)[COLUMNS]


def hape2_text(text: str, doc_id: str) -> str | None:
    """One text, cut to a length that depends only on the document it continues."""
    low, high = CUT_WORDS
    target = low + stable_rank(doc_id, seed=2) % (high - low + 1)
    return cut_at_sentence(strip_markup(join_punctuation(text)), target)


def load_hape2(raw_dir: Path) -> pd.DataFrame:
    """Human and AI continuations of the same documents."""
    frames = []
    for name, expected in HAPE2.items():
        file = f"hape2-text_{name}.parquet"
        path = fetch_url(f"{HAPE2_URL}/text_data/{file}", raw_dir / "hape2" / file, expected)
        df = pd.read_parquet(path, columns=["doc_id", "text"]).dropna()
        df["doc"] = df["doc_id"].str.split("@").str[0]
        df["domain"] = df["doc"].str.split("_").str[0].map(HAPE2_DOMAINS)
        human = name == "chunk_2"
        df["label"] = labels.HUMAN if human else labels.AI
        df["generator"] = "human" if human else name
        frames.append(df.dropna(subset=["domain"]))
    df = pd.concat(frames, ignore_index=True)
    df["text"] = [hape2_text(t, d) for t, d in zip(df["text"], df["doc"])]
    df["source"], df["parent"], df["protected"] = "hape2", "hape2-" + df["doc"], False
    return df.dropna(subset=["text"]).reset_index(drop=True)[COLUMNS]


def load_dropslop(raw_dir: Path) -> pd.DataFrame:
    """600 AI essays on school prompts. All are kept, being the only ones by current models."""
    path = raw_dir / "dropslop" / "ai_essays.csv"
    df = pd.read_csv(fetch_url(f"{DROPSLOP_URL}/ai_essays.csv", path, DROPSLOP_SHA256))
    df["text"] = [strip_markup(essay_body(t)) for t in df["text"]]
    df["label"], df["generator"], df["domain"] = labels.AI, df["model"], "essay"
    df["source"], df["parent"] = "dropslop", "dropslop-" + df["id"].astype(str)
    return df.assign(protected=True)[COLUMNS]


# ---------- Test texts, loaded only to keep them out ----------
def load_ghostbuster(raw_dir: Path) -> pd.DataFrame:
    """Every text in the corpus, human and AI, including its smaller test sets."""
    folder = fetch_git("ghostbuster", raw_dir)
    rows = []
    for f in sorted(folder.rglob("*.txt")):
        name = f.relative_to(folder).as_posix()
        # The -ada/-davinci files hold token probabilities, not text.
        if "logprobs" in name or re.search(r"-(ada|babbage|curie|davinci)\.txt$", name):
            continue
        if "prompts" in name or "headlines" in name or f.name == "labels.txt":
            continue
        rows.append({"text": f.read_text(encoding="utf-8", errors="replace"), "suite": name})
    return pd.DataFrame(rows).assign(
        suite=lambda d: "ghostbuster/" + d["suite"].str.split("/").str[0]
    )


def load_mage_ood(raw_dir: Path) -> pd.DataFrame:
    """MAGE's sets of unseen domains and an unseen generator, with this repo's labels."""
    frames = []
    for name, expected in MAGE_OOD.items():
        path = fetch_url(f"{MAGE_URL}/{name}.csv", raw_dir / "mage" / f"{name}.csv", expected)
        df = pd.read_csv(path).dropna(subset=["text"])
        frames.append(df.assign(label=labels.from_mage(df["label"]), suite=f"mage/{name}"))
    return pd.concat(frames, ignore_index=True)[["text", "label", "src", "suite"]]
