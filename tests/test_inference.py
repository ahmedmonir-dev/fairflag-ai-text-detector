import pytest

import inference_svm
from conftest import AI_TEXT, HUMAN_TEXT


def test_artifacts_match_each_other():
    a = inference_svm.load_artifacts()
    expected = len(a["tfidf_selected_indices"]) + len(a["selected_numeric_indices"])
    assert expected == 20_007
    assert a["clf"].n_features_in_ == expected


def test_model_version_is_stable():
    v1 = inference_svm.model_info()["model_version"]
    v2 = inference_svm.model_info()["model_version"]
    assert v1 == v2 and len(v1) == 12


@pytest.mark.parametrize(
    "text, label, score",
    [
        # Golden outputs recorded from the original code before the refactor.
        (AI_TEXT, 1, 7.349261),
        (HUMAN_TEXT, 0, -1.766975),
    ],
)
def test_predictions_match_recorded_outputs(text, label, score):
    pred, name, s, conf = inference_svm.predict_text(text)
    assert pred == label
    assert name == ("AI-generated" if label == 1 else "Human-written")
    assert s == pytest.approx(score, abs=1e-5)
    assert 0.5 <= conf <= 1.0


def test_prediction_is_deterministic():
    assert inference_svm.predict_text(AI_TEXT) == inference_svm.predict_text(AI_TEXT)
