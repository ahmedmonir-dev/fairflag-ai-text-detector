import csv
import threading

from conftest import AI_TEXT, HUMAN_TEXT

import api_server

# ---------- health and errors ----------


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok"
    assert body["model"] in ("linear_svm_combo", "linear_plus_transformer")
    assert body["model_version"] == api_server.MODEL["model_version"]


def test_request_id_is_returned_and_reused(client):
    assert client.get("/health").headers["X-Request-ID"]
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_unknown_route_and_wrong_method_return_json(client):
    assert client.get("/nope").status_code == 404
    assert "error" in client.get("/nope").get_json()
    r = client.get("/predict")
    assert r.status_code == 405 and "error" in r.get_json()


def test_internal_errors_do_not_leak_details(client, monkeypatch):
    def boom(_):
        raise RuntimeError("secret path /etc/app/model.pkl")

    monkeypatch.setattr(api_server, "predict_text", boom)
    r = client.post("/predict", json={"text": AI_TEXT})
    assert r.status_code == 500
    body = r.get_json()
    assert body["error"] == "Internal server error."
    assert "request_id" in body
    assert "secret" not in r.get_data(as_text=True)


# ---------- /predict ----------


def test_predict_not_sure_is_null_in_json(client, monkeypatch):
    monkeypatch.setattr(api_server, "predict_text", lambda _: (None, "Not sure", 0.5, None, 0.7))
    body = client.post("/predict", json={"text": AI_TEXT}).get_json()
    assert body["prediction"] == "Not sure"
    assert body["label_raw"] is None and body["confidence"] is None
    assert body["prob_ai"] == 0.7  # the lean


def test_predict_ok(client, monkeypatch):
    monkeypatch.setattr(api_server, "predict_text", lambda _: (1, "AI-generated", 2.0, 0.9, 0.9))
    r = client.post("/predict", json={"text": AI_TEXT})
    assert r.status_code == 200
    body = r.get_json()
    assert body["prediction"] == "AI-generated"
    assert body["label_raw"] == 1
    assert 0.5 <= body["confidence"] <= 1
    assert body["model_version"] == api_server.MODEL["model_version"]


def test_predict_human(client):
    assert client.post("/predict", json={"text": HUMAN_TEXT}).get_json()["label_raw"] in (0, None)


def test_predict_validation(client):
    cases = [
        (dict(data="not json", content_type="text/plain"), 400),
        (dict(json=["a", "list"]), 400),
        (dict(json={}), 400),
        (dict(json={"text": 123}), 400),
        (dict(json={"text": "   "}), 400),
        (dict(json={"text": "too short"}), 400),
        (dict(json={"text": "a " * 15_000}), 400),  # over MAX_TEXT_CHARS
    ]
    for kwargs, status in cases:
        assert client.post("/predict", **kwargs).status_code == status, kwargs


def test_oversized_body_is_rejected(client):
    r = client.post("/predict", json={"text": "a" * 300_000})
    assert r.status_code == 413


# ---------- /feedback ----------


def test_feedback_is_stored(client):
    r = client.post("/feedback", json={"text": HUMAN_TEXT, "true_label": "Human"})
    assert r.status_code == 200
    rows = list(csv.reader(api_server.FEEDBACK_PATH.open(encoding="utf-8")))
    assert rows[0] == ["timestamp", "true_label", "model_version", "text"]
    assert rows[1][1] == "0" and rows[1][3] == HUMAN_TEXT


def test_feedback_validation(client):
    assert client.post("/feedback", json={"text": AI_TEXT}).status_code == 400
    assert (
        client.post("/feedback", json={"text": AI_TEXT, "true_label": "maybe"}).status_code == 400
    )
    assert client.post("/feedback", json={"text": AI_TEXT, "true_label": True}).status_code == 400
    assert client.post("/feedback", json={"true_label": 1}).status_code == 400


def test_feedback_can_be_switched_off(client, monkeypatch):
    assert client.get("/health").get_json()["feedback_enabled"] is True
    monkeypatch.setattr(api_server, "FEEDBACK_ENABLED", False)
    assert client.get("/health").get_json()["feedback_enabled"] is False
    r = client.post("/feedback", json={"text": HUMAN_TEXT, "true_label": "Human"})
    assert r.status_code == 503
    assert not api_server.FEEDBACK_PATH.exists()


def test_concurrent_feedback_writes_do_not_corrupt_the_file(client):
    def send(i):
        api_server._append_feedback(f"text number {i}, with a comma", i % 2)

    threads = [threading.Thread(target=send, args=(i,)) for i in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = list(csv.reader(api_server.FEEDBACK_PATH.open(encoding="utf-8")))
    assert len(rows) == 51
    assert all(len(r) == 4 for r in rows)


# ---------- /download-feedback ----------


def test_download_disabled_without_admin_key(client):
    assert client.get("/download-feedback").status_code == 503


def test_download_rejects_wrong_key(client, monkeypatch):
    monkeypatch.setenv("ADMIN_KEY", "correct-horse")
    assert client.get("/download-feedback", headers={"X-Admin-Key": "1234"}).status_code == 403
    # The old way (key in the URL) no longer works.
    assert client.get("/download-feedback?key=correct-horse").status_code == 403


def test_download_with_right_key(client, monkeypatch):
    monkeypatch.setenv("ADMIN_KEY", "correct-horse")
    headers = {"X-Admin-Key": "correct-horse"}
    assert client.get("/download-feedback", headers=headers).status_code == 404  # nothing yet
    client.post("/feedback", json={"text": AI_TEXT, "true_label": 1})
    r = client.get("/download-feedback", headers=headers)
    assert r.status_code == 200
    assert r.mimetype == "text/csv"
    assert "true_label" in r.get_data(as_text=True)


def test_page_has_no_hardcoded_password(client):
    page = client.get("/").get_data(as_text=True)
    assert "1234" not in page
