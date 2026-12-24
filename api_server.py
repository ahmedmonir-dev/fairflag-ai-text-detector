# api_server.py
"""
Flask backend API for the AI vs Human text detector.

Endpoints
---------
GET  /health
    -> status, model name, model version and whether it is calibrated.

GET  /
    -> serves the HTML client (static/index.html).

POST /predict
    JSON: { "text": "<string>" }
    -> { "prediction": "AI-generated"|"Human-written"|"Not sure",
         "label_raw": 0|1|null,          (null = not sure)
         "score": float,
         "confidence": float|null,       (null = not sure)
         "prob_ai": float,               (probability of AI, also when not sure)
         "calibrated": bool,
         "model_version": str }

POST /feedback
    JSON: { "text": "<string>", "true_label": 0|1|"AI"|"Human"|"AI-generated"|"Human-written" }
    -> stores the correction in the feedback CSV for later retraining.

GET /download-feedback
    Header: X-Admin-Key: <value of the ADMIN_KEY environment variable>
    -> downloads the feedback CSV. Disabled (503) when ADMIN_KEY is not set.

Configuration (environment variables)
-------------------------------------
ADMIN_KEY       secret for /download-feedback. Never hardcode it.
FEEDBACK_PATH   where feedback is stored (default: ./feedback_store.csv).
                On Render/Railway the default location is wiped on every
                redeploy, so point it at a persistent disk.
FEEDBACK_ENABLED  set to "false" to switch /feedback off and hide its form, for a host
                without a persistent disk (default: true).
MODEL_VERSION   serve this version instead of artifacts/models/CURRENT (rollback).
LOG_LEVEL       INFO by default.
PORT            port for `python api_server.py` (default 8000).
"""

import csv
import hmac
import json
import logging
import os
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from flask import Flask, Response, g, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from inference_svm import model_info, predict_text

try:  # file locking across gunicorn worker processes (Linux/macOS)
    import fcntl
except ImportError:  # Windows: fall back to the in-process lock only
    fcntl = None


# ---------- Logging ----------


class JsonFormatter(logging.Formatter):
    """One JSON object per line, so a log platform can search and filter."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in (
            "request_id",
            "path",
            "method",
            "status",
            "duration_ms",
            "prediction",
            "model_version",
        ):
            if hasattr(record, key):
                entry[key] = getattr(record, key)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def _configure_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())


_configure_logging()
logger = logging.getLogger("api")


# ---------- App, paths, limits ----------

app = Flask(__name__, static_folder="static")

PROJECT_ROOT = Path(__file__).resolve().parent
FEEDBACK_PATH = Path(os.environ.get("FEEDBACK_PATH", PROJECT_ROOT / "feedback_store.csv"))

FEEDBACK_ENABLED = os.environ.get("FEEDBACK_ENABLED", "true").lower() != "false"

MIN_TEXT_CHARS = 250
MAX_TEXT_CHARS = 20_000  # about 3,000 words
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # reject bodies over 256 KB

_feedback_lock = threading.Lock()

# Load the model at startup (not on the first user request), so a broken
# artifact fails the deploy instead of the first user.
MODEL = model_info()


def _admin_key():
    """Read at request time so the key can be rotated without a code change."""
    return os.environ.get("ADMIN_KEY", "")


# ---------- Request IDs and access logs ----------


@app.before_request
def _start_request():
    # Reuse the caller's ID if it sent one, so one request can be traced
    # across services; otherwise make a new one.
    g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    g.start = time.perf_counter()


@app.after_request
def _finish_request(response: Response) -> Response:
    response.headers["X-Request-ID"] = g.get("request_id", "")
    duration_ms = round((time.perf_counter() - g.get("start", time.perf_counter())) * 1000, 1)
    # Never log the submitted text: it can contain personal data.
    logger.info(
        "request",
        extra={
            "request_id": g.get("request_id"),
            "method": request.method,
            "path": request.path,
            "status": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response


def _error(message: str | None, status: int) -> tuple[Response, int]:
    return jsonify({"error": message, "request_id": g.get("request_id")}), status


@app.errorhandler(HTTPException)
def _http_error(e: HTTPException) -> tuple[Response, int]:
    # JSON for 404, 405, 413 ... instead of Flask's HTML pages.
    return _error(e.description, e.code)


@app.errorhandler(Exception)
def _unexpected_error(e: Exception) -> tuple[Response, int]:
    # Full details go to the log; the client only gets the request ID.
    logger.exception("unhandled error", extra={"request_id": g.get("request_id")})
    return _error("Internal server error.", 500)


# ---------- Helpers ----------


def _normalize_true_label(raw: object) -> int:
    """
    Convert various user labels into 0/1 (1 = AI).

    Accepts 0, 1, "0", "1", "ai", "AI-generated", "human", "Human-written"
    (any case). Raises ValueError otherwise.
    """
    if isinstance(raw, bool):
        raise ValueError(f"Invalid true_label: {raw!r}")
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return int(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in {"0", "human", "human-written"}:
            return 0
        if s in {"1", "ai", "ai-generated"}:
            return 1
    raise ValueError(f"Invalid true_label: {raw!r}")


def _read_text_field(data: dict, max_chars: int = MAX_TEXT_CHARS) -> tuple:
    """Validate the 'text' field. Returns (text, None) or (None, error response)."""
    text = data.get("text")
    if text is None:
        return None, _error("Invalid input: 'text' field is required.", 400)
    if not isinstance(text, str):
        return None, _error("Invalid input: 'text' must be a string.", 400)
    text = text.strip()
    if not text:
        return None, _error("Invalid input: 'text' cannot be empty.", 400)
    if len(text) > max_chars:
        return None, _error(f"Input too long: please provide at most {max_chars} characters.", 400)
    return text, None


def _json_body():
    if not request.is_json:
        return None, _error("Invalid request: expected JSON body.", 400)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, _error("Invalid JSON: expected an object.", 400)
    return data, None


def _append_feedback(text: str, true_label: int):
    """
    Append one row (timestamp, true_label, model_version, text) to the CSV.

    The thread lock covers threads in one worker; fcntl.flock covers several
    gunicorn worker processes writing to the same file.
    """
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock, FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["timestamp", "true_label", "model_version", "text"])
            writer.writerow(
                [
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    true_label,
                    MODEL["model_version"],
                    text,
                ]
            )
            f.flush()
        finally:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_UN)


# ---------- Routes ----------


@app.route("/", methods=["GET"])
def index() -> Response:
    """Serve the main HTML client."""
    return app.send_static_file("index.html")


@app.route("/health", methods=["GET"])
def health() -> Response:
    """Lightweight health check endpoint."""
    return jsonify(
        {
            "status": "ok",
            **MODEL,
            "feedback_enabled": FEEDBACK_ENABLED,
            "message": "Backend is running.",
        }
    )


@app.route("/predict", methods=["POST"])
def predict() -> tuple[Response, int]:
    data, err = _json_body()
    if err:
        return err
    text, err = _read_text_field(data)
    if err:
        return err
    if len(text) < MIN_TEXT_CHARS:
        return _error(f"Input too short: please provide at least {MIN_TEXT_CHARS} characters.", 400)

    pred_raw, label_human, score, confidence, prob_ai = predict_text(text)
    logger.info(
        "prediction",
        extra={
            "request_id": g.request_id,
            "prediction": pred_raw,
            "model_version": MODEL["model_version"],
        },
    )
    return jsonify(
        {
            "prediction": label_human,  # "AI-generated", "Human-written" or "Not sure"
            "label_raw": pred_raw,  # 1 = AI, 0 = human, None = not sure
            "score": float(score),  # raw model score
            "confidence": confidence,  # probability of the predicted class, None = not sure
            "prob_ai": prob_ai,  # which way a "not sure" leans. Not a verdict.
            "calibrated": MODEL["calibrated"],
            "model_version": MODEL["model_version"],
        }
    ), 200


@app.route("/feedback", methods=["POST"])
def feedback() -> tuple[Response, int]:
    """Store a user's correction for future retraining."""
    if not FEEDBACK_ENABLED:
        return _error("Feedback is switched off on this server.", 503)
    data, err = _json_body()
    if err:
        return err
    text, err = _read_text_field(data)
    if err:
        return err
    if data.get("true_label") is None:
        return _error("Field 'true_label' is required.", 400)
    try:
        true_label = _normalize_true_label(data["true_label"])
    except ValueError as e:
        return _error(str(e), 400)

    _append_feedback(text, true_label)
    return jsonify({"status": "ok", "message": "Feedback stored."}), 200


@app.route("/download-feedback", methods=["GET"])
def download_feedback() -> Response | tuple[Response, int]:
    """
    Admin download of the feedback CSV.
    The key is sent in the X-Admin-Key header (not the URL, where it would end
    up in browser history and server logs) and compared in constant time.
    """
    expected = _admin_key()
    if not expected:
        return _error("Admin download is disabled: ADMIN_KEY is not configured.", 503)

    given = request.headers.get("X-Admin-Key", "")
    if not hmac.compare_digest(given.encode(), expected.encode()):
        logger.warning("rejected admin key", extra={"request_id": g.request_id})
        return _error("Unauthorized: invalid admin key.", 403)

    if not FEEDBACK_PATH.exists():
        return _error("No feedback file found.", 404)

    return send_file(
        FEEDBACK_PATH,
        mimetype="text/csv",
        as_attachment=True,
        download_name="feedback_store.csv",
    )


# ---------- Main (local development only; production uses gunicorn) ----------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
