# AI vs Human Text Detector

Real-time text origin classifier: Linear SVM on TF-IDF and stylistic features, served by a Flask API.

[![CI](https://github.com/3-bhd/AI-vs-Human-Text-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/3-bhd/AI-vs-Human-Text-Detector/actions/workflows/ci.yml)

---

## Overview

A deployed AI vs Human text classification system built around a lightweight Flask backend,
a hybrid TF-IDF and stylistic feature representation, and a Linear SVM classifier.

Two clients, a command-line tool and a browser-based GUI, talk to the backend through REST
endpoints for prediction, feedback submission and feedback download. User corrections are
stored with the model version that produced the prediction, so they can be used to retrain
the model offline.

Live demo: https://ai-vs-human-text-detector-jnyw.onrender.com (free tier, the first request
after a quiet period can take up to a minute while the server wakes up).

---

## Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 99.96% |
| Macro-Precision | 99.96% |
| Macro-Recall | 99.96% |
| Macro-F1 | 99.96% |
| ROC-AUC | 0.9999 |
| PR-AUC | 0.9999 |

Evaluated on a held-out 20% split (92,846 essays) not used during training or feature selection.

**Limits of these numbers.** The test split comes from the same dataset as the training data,
so it measures in-distribution performance. Some of the strongest learned features are dataset
artifacts (for example `student_name`, an anonymisation placeholder that only appears in the
human essays), so accuracy on essays from other sources or newer AI models will be lower.
The `confidence` value is a sigmoid of the SVM margin, not a calibrated probability.

---

## Features

- Real-time text classification via a Flask REST API
- Browser-based GUI (HTML/JS) for predictions, confidence scores and feedback
- Command-line client for local or remote testing and feedback submission
- Feedback collection for offline retraining, tagged with the model version
- One preprocessing module shared by training and serving, with tests that check they agree
- Automated tests and a GitHub Actions CI pipeline on every push and pull request
- Structured JSON logs with a request ID on every request

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.13, Flask, gunicorn |
| ML Model | Linear SVM (scikit-learn 1.7.2) |
| Features | TF-IDF (20k chi-squared selected terms) + 7 stylistic numeric features |
| Frontend | HTML, CSS, JavaScript |
| Testing and CI | pytest, GitHub Actions |
| Hosting | Render (auto-deploy from GitHub) |

---

## Repository Structure
```
├── api_server.py              # Flask backend (prediction, feedback, admin download)
├── inference_svm.py           # Feature pipeline and SVM inference
├── preprocess_utils.py        # Text cleaning + numeric stylistic features
├── train_linear_svm.py        # Final model training script
├── cli_client.py              # Command-line client
├── artifacts/                 # Saved vectorizer, scaler, selected terms, model
├── static/index.html          # Browser-based GUI
├── tests/                     # pytest suite (preprocessing, inference, API)
├── .github/workflows/ci.yml   # CI: tests + server start check
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # + pytest and requests
├── .python-version            # 3.13
└── Procfile                   # Production start command
```

---

## Installation
```bash
pip install -r requirements-dev.txt
```

Dependencies are pinned. The saved artifacts were pickled with scikit-learn 1.7.2, so upgrade
scikit-learn only together with retraining and re-saving the artifacts.

---

## Configuration

| Variable | Purpose | Default |
|----------|---------|---------|
| `ADMIN_KEY` | Secret for `/download-feedback`. If unset, the download is disabled. | unset |
| `FEEDBACK_PATH` | Where feedback is stored. Point it at persistent storage in production, because the container disk is wiped on every redeploy. | `./feedback_store.csv` |
| `ARTIFACTS_DIR` | Folder with the model artifacts | `./artifacts` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `PORT` | Port for local runs | `8000` |

Generate a key with `python -c "import secrets; print(secrets.token_urlsafe(32))"` and set it
in the hosting dashboard. Never commit it.

---

## Running Locally

### Start the backend
```bash
python api_server.py                 # development server
gunicorn api_server:app --workers 2 --threads 2 --timeout 60 --preload   # production
```

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/predict` | POST | `{"text": ...}`, 250 to 20,000 characters |
| `/feedback` | POST | `{"text": ..., "true_label": "AI" or "Human"}` |
| `/download-feedback` | GET | Feedback CSV; needs header `X-Admin-Key` |
| `/health` | GET | Status, model name and model version |

Every response carries an `X-Request-ID` header. Errors return JSON with the request ID and
no internal details; the details go to the server log under the same ID.

### Command-line client
```bash
python cli_client.py
API_BASE=https://ai-vs-human-text-detector-jnyw.onrender.com python cli_client.py
```

### Tests
```bash
python -m pytest -q
```

The suite checks that the saved artifacts load and match each other, that predictions match
recorded outputs, that training and serving features agree, and the API's validation,
error handling and admin authentication.

---

## How It Works

1. User submits text via GUI or CLI
2. Backend applies preprocessing: lowercasing, URL/HTML/email removal, whitespace normalization
3. Hybrid feature vector is built: TF-IDF (20k chi-squared selected terms) + 7 stylistic features
4. Linear SVM produces the prediction, decision margin and confidence score
5. User can submit a corrected label, stored with the model version for offline retraining

---

## Authors

- **Omar Abdelhady** ([@3-bhd](https://github.com/3-bhd))
- **Ahmed Monir** ([@MonirCSauc](https://github.com/MonirCSauc))

The American University in Cairo
