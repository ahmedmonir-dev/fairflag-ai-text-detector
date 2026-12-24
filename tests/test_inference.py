import json
from pathlib import Path

import pytest
from conftest import AI_TEXT, HUMAN_TEXT

import inference_svm
from combined_bundle import CombinedBundle, weights_name
from model_bundle import ModelBundle, read_current

MODELS = Path(inference_svm.MODELS_DIR)
REFERENCE_TEXTS = json.loads((Path(__file__).parent / "reference_texts.json").read_text("utf-8"))
CARDS = {p.parent.name: json.loads(p.read_text("utf-8")) for p in MODELS.glob("*/model_card.json")}
VERSIONS = sorted(CARDS)
LINEAR = [v for v in VERSIONS if CARDS[v].get("type") != "combined"]
COMBINED = [v for v in VERSIONS if v not in LINEAR]


def load_or_skip(version):
    if version in COMBINED:
        if not (MODELS / version / weights_name(CARDS[version])).exists():
            pytest.skip(f"the weights of {version} are not in Git")
        if weights_name(CARDS[version]).endswith(".onnx"):
            pytest.importorskip("onnxruntime")
    return inference_svm.load_version(version)


@pytest.mark.parametrize("version", VERSIONS)
def test_every_saved_version_loads(version):
    b = load_or_skip(version)  # also checks feature counts, or the hash of the weights
    assert b.version == version


def test_current_points_at_a_saved_version():
    assert read_current(MODELS) in VERSIONS
    assert read_current(MODELS, "WORKER") in LINEAR  # the Worker cannot run a transformer


def test_v1_repackaged_without_changes():
    """Golden outputs recorded from the original code before any change."""
    b = ModelBundle.load(MODELS / "v1")
    expected = [(1, 7.349261), (0, -1.766975), (0, -0.218648), (1, 6.317045)]
    for text, (label, score) in zip(REFERENCE_TEXTS, expected):
        got_label, got_score, _ = b.predict(text)
        assert got_label == label
        assert got_score == pytest.approx(score, abs=1e-5)


@pytest.mark.parametrize("version", [v for v in LINEAR if v != "v1"])
def test_trained_versions_reproduce_their_reference_predictions(version):
    """train.py stores predictions for the reference texts in the model card."""
    b = ModelBundle.load(MODELS / version)
    for text, ref in zip(REFERENCE_TEXTS, b.card["reference_predictions"]):
        label, score, p = b.predict(text)
        assert label == ref["label"]
        assert score == pytest.approx(ref["score"], abs=1e-9)
        assert p == pytest.approx(ref["prob_ai"], abs=1e-9)


@pytest.mark.parametrize("version", COMBINED)
def test_combined_versions_reproduce_their_reference_predictions(version):
    b = load_or_skip(version)
    for text, ref in zip(REFERENCE_TEXTS, b.card["reference_predictions"]):
        label, score, p = b.predict(text)
        assert label == ref["label"]
        # CPUs with and without bfloat16 differ a little.
        assert score == pytest.approx(ref["score"], abs=0.05)


def fake_combined():
    b = CombinedBundle.__new__(CombinedBundle)
    b.human_cut, b.ai_cut, b.cal_a, b.cal_b = -1.0, 2.0, -1.0, 0.0
    return b


def test_a_combined_model_gives_three_answers(monkeypatch):
    b = fake_combined()
    monkeypatch.setattr(inference_svm, "load_bundle", lambda: b)
    got = {}
    for score in (3.0, 0.5, -3.0):
        monkeypatch.setattr(b, "decision", lambda texts, s=score: [s], raising=False)
        got[score] = inference_svm.predict_text("text")
    assert got[3.0][:2] == (1, "AI-generated") and got[3.0][3] > 0.5
    assert got[0.5][:2] == (None, "Not sure") and got[0.5][3] is None
    assert 0.5 < got[0.5][4] < got[3.0][4]  # "not sure" still says which way it leans
    assert got[-3.0][:2] == (0, "Human-written") and got[-3.0][3] > 0.5


def test_missing_weights_say_how_to_go_back(tmp_path):
    (tmp_path / "model_card.json").write_text('{"version": "v9"}')
    with pytest.raises(RuntimeError, match="MODEL_VERSION=v2"):
        CombinedBundle.load(tmp_path)


def test_served_model_never_reverses_clear_examples():
    pred, name, score, conf, prob_ai = inference_svm.predict_text(AI_TEXT)
    assert pred in (1, None) and name == inference_svm.LABELS[pred]
    pred, name, score, conf, prob_ai = inference_svm.predict_text(HUMAN_TEXT)
    assert pred in (0, None) and name == inference_svm.LABELS[pred]


def test_prediction_is_deterministic():
    assert inference_svm.predict_text(AI_TEXT) == inference_svm.predict_text(AI_TEXT)


def test_the_azure_zip_and_the_dockerfile_serve_the_same_version():
    from hosting.package_azure import VERSION

    assert f"ARG MODEL_VERSION={VERSION}\n" in (MODELS.parents[1] / "Dockerfile").read_text("utf-8")
