import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Texts of at least 250 characters with clear expected labels.
AI_TEXT = (
    "Additionally, it is essential to consider the significant potential benefits of "
    "renewable energy. Firstly, solar and wind power reduce greenhouse gas emissions. "
    "Furthermore, these technologies create jobs and promote economic growth. In "
    "conclusion, investing in renewable energy is a crucial step toward a sustainable "
    "future for all communities."
)
HUMAN_TEXT = (
    "i honestly think phones in school are fine. like my friend Sam always uses hers to "
    "look stuff up in class and the teacher doesnt even care. sometimes its annoying when "
    "people play games but most of the time we just text our parents or check the bus. "
    "banning them would be dumb and nobody would follow it anyway lol."
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    import api_server

    monkeypatch.setattr(api_server, "FEEDBACK_PATH", tmp_path / "feedback.csv")
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    api_server.app.config["TESTING"] = True
    with api_server.app.test_client() as c:
        yield c
