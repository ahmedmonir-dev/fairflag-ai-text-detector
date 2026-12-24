"""The public page on Streamlit Community Cloud. Same model code as the Flask API.

    streamlit run streamlit_app/streamlit_app.py

Submitted text is not stored or logged. Steps to put it online: docs/streamlit.md.
"""

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# CURRENT names v3, whose weights are not in Git. This is v3 with compressed weights.
os.environ.setdefault("MODEL_VERSION", "v3-int8")

from inference_svm import MAX_TEXT_CHARS, MIN_TEXT_CHARS, model_info, predict_text  # noqa: E402


@st.cache_resource(show_spinner="Loading the model...")
def load_model() -> dict:
    """Once per server, not once per visitor."""
    return model_info()


def show_answer(text: str) -> None:
    label, name, score, confidence, prob_ai = predict_text(text)
    if label is None:
        lean = round(max(prob_ai, 1 - prob_ai) * 100)
        side = "AI" if prob_ai > 0.5 else "human"
        st.warning(f"### {name}, leans {side} ({lean}%)" if lean > 50 else f"### {name}")
        st.caption(
            "This is not a verdict. The model says AI or human only when it passes a strict "
            "limit, and this text did not. Do not treat the lean as evidence of AI use."
        )
        return
    (st.error if label == 1 else st.success)(f"### {name}")
    st.caption(f"Confidence: {confidence:.1%} · Score: {score:.2f}")


def main() -> None:
    st.set_page_config(page_title="AI vs Human Text Detector", page_icon="🔎")
    st.title("AI vs Human Text Detector")
    st.write(
        "Paste an English text. The model says whether it looks **AI-generated** or "
        "**human-written**, or that it is **not sure**."
    )
    st.info("It can be wrong, so never use it as proof that someone used AI.")
    model = load_model()

    with st.form("detect"):
        text = st.text_area(
            "Your text",
            height=240,
            max_chars=MAX_TEXT_CHARS,
            help=f"At least {MIN_TEXT_CHARS} characters.",
        ).strip()
        submitted = st.form_submit_button("Detect origin", type="primary")
    if submitted:
        if len(text) < MIN_TEXT_CHARS:
            st.error(f"Please paste at least {MIN_TEXT_CHARS} characters. This has {len(text)}.")
        else:
            show_answer(text)
    st.caption(f"Model {model['model_version']}. This page does not store your text.")


main()
