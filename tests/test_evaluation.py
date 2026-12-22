"""The evaluation code itself: metrics, copy check, frozen suites, README table."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from evaluation.build_suites import from_mage_label, in_domain_pool
from evaluation.metrics import auc, bootstrap_weights, ece, rate, tpr_at_fpr
from evaluation.overlap import fit_words, has_altered_copy, max_overlap
from evaluation.run import END, README, REPORTS_DIR, START, comparison_markdown, with_table
from evaluation.suites import MANIFEST, read_manifest, sha256_file, verified_path

rng = np.random.default_rng(0)


def test_auc_matches_sklearn_with_ties_and_weights():
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)
    w = rng.integers(0, 4, 500)
    assert auc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w))


def test_tpr_at_one_percent_fpr():
    human = np.arange(100.0)  # one of 100 may be flagged: any threshold above 98
    ai = np.array([97.5, 98.0, 98.5, 200.0])
    y = np.r_[np.zeros(100), np.ones(4)]
    assert tpr_at_fpr(y, np.r_[human, ai], np.ones(104)) == 0.5


def test_ece_is_zero_when_calibrated_and_large_when_not():
    y = np.array([0, 0, 1, 1])
    assert ece(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0
    assert ece(y, np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.5)


def test_bootstrap_draws_whole_groups():
    groups = np.array(["a", "a", "b", "b", "b", "c"])
    for w in bootstrap_weights(groups, 20):
        assert w[0] == w[1] and w[2] == w[3] == w[4]
        assert w[0] + w[2] + w[5] == 3


def test_copies_widen_the_interval_instead_of_narrowing_it():
    hit = np.repeat(rng.integers(0, 2, 40), 25)
    width = {}
    for name, g in (("group", np.repeat(np.arange(40), 25)), ("row", np.arange(1000))):
        lo, hi = rate(hit, g)["ci95"]
        width[name] = hi - lo
    assert width["group"] > 3 * width["row"]


def test_zero_errors_still_have_an_upper_bound():
    lo, hi = rate(np.zeros(100), np.arange(100))["ci95"]
    assert lo == 0 and 0.03 < hi < 0.04


def test_overlap_finds_a_copy_inside_a_longer_text():
    words = [f"w{i}" for i in range(200)]
    copy = " ".join(words[50:150])
    other = " ".join(f"x{i}" for i in range(100))
    share = max_overlap([copy, other], ["unrelated text", " ".join(words)])
    assert share.tolist() == [1.0, 0.0]


def test_altered_letters_do_not_hide_a_copy():
    vocab = ["".join(rng.choice(list("abcdefghij"), 7)) for _ in range(300)]
    essays = [" ".join(rng.choice(vocab, 80)) for _ in range(20)]
    # change a letter in every third word of the first essay
    altered = " ".join(
        w[:3] + "z" + w[4:] if i % 3 == 0 else w for i, w in enumerate(essays[0].split())
    )
    new = " ".join(rng.choice(vocab, 80))
    assert max_overlap([altered], essays)[0] == 0
    assert has_altered_copy(fit_words(essays), [altered, new], essays).tolist() == [True, False]


def test_in_domain_pool_has_no_group_in_the_old_training_split():
    from sklearn.model_selection import train_test_split

    y = rng.integers(0, 2, 2000)
    groups = rng.integers(0, 900, 2000)
    pool = in_domain_pool(y, groups)
    train, _ = train_test_split(np.arange(2000), stratify=y, test_size=0.2, random_state=42)
    assert len(pool) and not np.isin(groups[pool], groups[train]).any()


def test_mage_labels_are_flipped():
    assert from_mage_label(0) == 1  # MAGE 0 = machine, here 1 = AI
    assert from_mage_label(1) == 0


def test_a_changed_suite_file_is_refused(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text("a\n")
    manifest = {"files": {"s.jsonl": {"sha256": sha256_file(path)}}}
    assert verified_path("s.jsonl", manifest, tmp_path) == path
    path.write_text("b\n")
    with pytest.raises(SystemExit):
        verified_path("s.jsonl", manifest, tmp_path)


def test_reports_match_the_manifest_and_the_readme():
    """The README table must be exactly what the committed reports say."""
    manifest = read_manifest()
    reports = [
        json.loads((REPORTS_DIR / f"{v}.json").read_text("utf-8")) for v in ("v1", "v2", "v3")
    ]
    for r in reports:
        for name, sha in r["suite_sha256"].items():
            assert manifest["files"][name]["sha256"] == sha
        for name, sha in r.get("model_sha256", {}).items():
            assert (
                sha256_file(MANIFEST.parents[1] / "artifacts/models" / r["version"] / name) == sha
            )
    readme = README.read_text("utf-8")
    assert START in readme and END in readme
    assert with_table(readme, comparison_markdown(reports)) == readme
