import json
from pathlib import Path

import pytest

import inference_svm
from conftest import AI_TEXT, HUMAN_TEXT
from model_bundle import ModelBundle, read_current

MODELS = Path(inference_svm.MODELS_DIR)
REFERENCE_TEXTS = json.loads((Path(__file__).parent / "reference_texts.json").read_text("utf-8"))
VERSIONS = sorted(p.name for p in MODELS.iterdir() if (p / "model_card.json").exists())


@pytest.mark.parametrize("version", VERSIONS)
def test_every_saved_version_loads(version):
    b = ModelBundle.load(MODELS / version)  # also checks feature counts agree
    assert b.version == version


def test_current_points_at_a_saved_version():
    assert read_current(MODELS) in VERSIONS


def test_v1_repackaged_without_changes():
    """Golden outputs recorded from the original code before any change."""
    b = ModelBundle.load(MODELS / "v1")
    expected = [(1, 7.349261), (0, -1.766975), (0, -0.218648), (1, 6.317045)]
    for text, (label, score) in zip(REFERENCE_TEXTS, expected):
        got_label, got_score, _ = b.predict(text)
        assert got_label == label
        assert got_score == pytest.approx(score, abs=1e-5)


@pytest.mark.parametrize("version", [v for v in VERSIONS if v != "v1"])
def test_trained_versions_reproduce_their_reference_predictions(version):
    """train.py stores predictions for the reference texts in the model card."""
    b = ModelBundle.load(MODELS / version)
    for text, ref in zip(REFERENCE_TEXTS, b.card["reference_predictions"]):
        label, score, p = b.predict(text)
        assert label == ref["label"]
        assert score == pytest.approx(ref["score"], abs=1e-9)
        assert p == pytest.approx(ref["prob_ai"], abs=1e-9)


def test_served_model_labels_clear_examples():
    pred, name, score, conf = inference_svm.predict_text(AI_TEXT)
    assert (pred, name) == (1, "AI-generated") and 0.5 <= conf <= 1
    pred, name, score, conf = inference_svm.predict_text(HUMAN_TEXT)
    assert (pred, name) == (0, "Human-written") and 0.5 <= conf <= 1


def test_prediction_is_deterministic():
    assert inference_svm.predict_text(AI_TEXT) == inference_svm.predict_text(AI_TEXT)
