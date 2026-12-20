import numpy as np

from preprocess_utils import NUMERIC_COLS, clean_text, compute_numeric_features
from inference_svm import NUMERIC_KEEP


def test_clean_text_normalises():
    raw = "Hello <b>World</b>!\nVisit https://x.com or mail a@b.com\t now"
    assert clean_text(raw) == "hello world ! visit or mail now"


def test_numeric_features_shape_and_order():
    feats = compute_numeric_features("One two three. Four five!")
    assert feats.shape == (len(NUMERIC_COLS),)
    f = dict(zip(NUMERIC_COLS, feats))
    assert f["word_count"] == 5
    assert f["sentence_count"] == 2
    assert f["punct_count"] == 2


def test_upper_count_uses_raw_text():
    f = dict(zip(NUMERIC_COLS, compute_numeric_features("ABC def. More Text here.")))
    assert f["upper_count"] == 5


def test_model_features_same_from_raw_or_cleaned_text():
    """
    The serving fix passes raw text (so uppercase features work). The 7 features
    the model uses must not change because of it.
    """
    raw = "Some TEXT with <i>HTML</i>, a URL http://a.b and CAPITALS. Second sentence!"
    a = dict(zip(NUMERIC_COLS, compute_numeric_features(raw)))
    b = dict(zip(NUMERIC_COLS, compute_numeric_features(clean_text(raw))))
    for name in NUMERIC_KEEP:
        assert np.isclose(a[name], b[name]), name


def test_empty_text_does_not_divide_by_zero():
    assert np.all(np.isfinite(compute_numeric_features("")))
