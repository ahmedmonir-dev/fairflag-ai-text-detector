from pathlib import Path

import pytest
from conftest import AI_TEXT

import inference_svm

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def submit(monkeypatch):
    """Submits a text on the page, with a fixed answer from the model."""

    def run(text, answer=None):
        monkeypatch.setattr(inference_svm, "model_info", lambda: {"model_version": "test"})
        monkeypatch.setattr(inference_svm, "predict_text", lambda _: answer)
        page = AppTest.from_file(str(ROOT / "streamlit_app" / "streamlit_app.py")).run()
        page.text_area[0].set_value(text)
        page.button[0].click().run()
        assert not page.exception
        return page

    return run


def test_ai_and_human_answers(submit):
    page = submit(AI_TEXT, (1, "AI-generated", 2.0, 0.98, 0.98))
    assert "AI-generated" in page.error[0].value
    page = submit(AI_TEXT, (0, "Human-written", -2.0, 0.96, 0.04))
    assert "Human-written" in page.success[0].value


@pytest.mark.parametrize("prob_ai, lean", [(0.7, "leans AI (70%)"), (0.2, "leans human (80%)")])
def test_not_sure_shows_the_lean_and_says_it_is_no_verdict(submit, prob_ai, lean):
    page = submit(AI_TEXT, (None, "Not sure", 0.0, None, prob_ai))
    assert lean in page.warning[0].value
    assert any("not a verdict" in c.value for c in page.caption)


def test_short_text_is_refused(submit):
    assert "at least 250" in submit("too short").error[0].value


def test_page_installs_the_same_versions_as_the_server():
    def pins(path):
        lines = (ROOT / path).read_text("utf-8").splitlines()
        return {x for x in lines if x and not x.startswith("#")}

    page = pins("streamlit_app/requirements.txt")
    assert {p for p in page if not p.startswith("streamlit==")} <= pins("requirements-serve.txt")
