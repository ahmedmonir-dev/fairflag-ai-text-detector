# AI vs Human Text Detector

Real-time text origin classifier: Linear SVM on TF-IDF and stylistic features, served from a
Cloudflare Worker, with a Flask API for local use.

[![CI](https://github.com/3-bhd/AI-vs-Human-Text-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/3-bhd/AI-vs-Human-Text-Detector/actions/workflows/ci.yml)

---

## Overview

A deployed AI vs Human text classification system: a hybrid TF-IDF and stylistic feature
representation, a Linear SVM with calibrated confidence, and a versioned training pipeline.

- **Training (Python, scikit-learn):** one script trains, calibrates, evaluates and saves a new
  model version, and only promotes it if it is not worse than the model in production.
- **Serving (Cloudflare Workers, JavaScript):** the trained weights are exported to JSON and the
  Worker computes the same features and scores. Tests check that the JavaScript scores equal
  the Python scores to within 1e-9 (in practice about 1e-15).
- **Feedback:** user corrections go to a Cloudflare D1 database, tagged with the model version,
  and can be added to the next training run.
- **Flask API:** the same endpoints in Python, for local development.

---

## Model Performance (v2, production)

Held-out 20% split: 92,846 essays, never used for training, feature selection, scaling or
calibration. v1 is the original model, evaluated on the same essays.

| Metric | v1 | v2 |
|--------|----|----|
| Accuracy | 99.963% | 99.966% |
| Macro-F1 | 99.961% | 99.964% |
| ROC-AUC | 0.99999 | 0.99999 |
| False positive rate (human flagged as AI) | 0.019% | 0.019% |
| False negative rate | 0.064% | 0.058% |
| Expected calibration error | 7.8% | 0.02% |
| Brier score | 0.0109 | 0.0003 |

What changed in v2:
- The stylistic-feature scaler is fit on the training split only (v1 fit it on every row,
  including the test split).
- Confidence is calibrated with Platt scaling, fitted on out-of-fold scores from the training
  split. v1 reported a sigmoid of the SVM margin, which was off by about 8 points on average. This holds only for text
  like the training data; on outside text v2 is more confident in its mistakes than v1.
- Everything is versioned in `artifacts/models/<version>/` with a model card.

**These numbers are too optimistic.** The dataset contains typo-altered copies of the same essays, and
most test essays have a near copy in the training split. With near-duplicate groups kept on one side
of the split, the same recipe scores 99.59%. On writing from outside the dataset the model performs
badly: v2 flags 82.7% of human essays in the Ghostbuster corpus as AI. Do not use it to judge real
people's writing. See `research/RESULTS.md`; fixing this is the current work.

---

## Repository Structure
```
├── worker/                      # Cloudflare Worker (production)
│   ├── src/index.js             #   routes, validation, D1 feedback, admin download
│   ├── src/model.js             #   features + SVM + calibration in JavaScript
│   ├── model/model.json         #   exported weights (generated, do not edit)
│   ├── migrations/              #   D1 schema
│   ├── test/                    #   parity tests against Python
│   └── wrangler.toml
├── data_pipeline/               # builds the v3 training dataset, see DATA_CARD.md
├── training/
│   ├── train.py                 # train, calibrate, evaluate, version, promote
│   ├── export_for_worker.py     # model bundle -> worker/model/model.json
│   └── package_v1.py            # one-off: original model -> bundle format
├── artifacts/models/
│   ├── CURRENT                  # name of the production version
│   ├── v1/                      # original model
│   └── v2/                      # current model + model_card.json (metrics, data hash)
├── Cleaning.py                  # data cleaning + EDA -> data/AI_Human_Cleaned.csv
├── model_bundle.py              # versioned model format, shared feature code
├── preprocess_utils.py          # text cleaning + stylistic features
├── inference_svm.py             # Python inference
├── api_server.py                # Flask API (local development)
├── cli_client.py                # command-line client
├── static/index.html            # web page (served by both the Worker and Flask)
├── tests/                       # pytest suite
└── .github/workflows/ci.yml     # lint and tests; manual deploy to Cloudflare
```

---

## Endpoints

Same on the Worker and on Flask.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/predict` | POST | `{"text": ...}`, 250 to 20,000 characters |
| `/feedback` | POST | `{"text": ..., "true_label": "AI" or "Human"}` |
| `/download-feedback` | GET | Feedback CSV; needs header `X-Admin-Key` |
| `/health` | GET | Status and model version |

Every response carries an `X-Request-ID` header. Errors return JSON with the request ID and no
internal details; details go to the logs (one JSON line per request) under the same ID. The
submitted text is never logged.

---

## Deploying to Cloudflare (free plan)

One-time setup, from the `worker/` folder:

```bash
npm install
npx wrangler login                                   # opens the browser
npx wrangler d1 create detector-feedback             # copy the database_id into wrangler.toml
npx wrangler d1 migrations apply detector-feedback --remote
npx wrangler secret put ADMIN_KEY                    # paste a long random key
npx wrangler deploy
```

Generate a key with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

**Deploying from GitHub:** add two repository secrets on GitHub, `CLOUDFLARE_API_TOKEN` (a token
made from the "Edit Cloudflare Workers" template, plus D1 edit permission) and
`CLOUDFLARE_ACCOUNT_ID`. Then open Actions > CI > Run workflow on `main`: it runs the Python and
Worker tests and, only if both pass, applies database migrations and deploys. Pushes to `main` run
the tests but do not deploy. That is paused until the false flags on human writing are fixed.

**Rollback:** redeploy an earlier commit, or point `artifacts/models/CURRENT` at the previous
version, run `python training/export_for_worker.py`, push, and run the workflow again.

---

## Training a new version

```bash
pip install -r requirements-dev.txt
python Cleaning.py                                   # data/AI_Human.csv -> data/AI_Human_Cleaned.csv
python training/train.py --version v3                # train, calibrate, evaluate, save
python training/train.py --version v3 --feedback feedback_store.csv --promote
python training/export_for_worker.py                 # refresh the Worker's model.json
```

`train.py` uses the same split as every earlier version (80/20, stratified, `random_state=42`),
so versions are compared on the same test essays. Feedback rows only ever go into the training
split: rows that match a test essay are dropped, and rows that match a training essay replace its
label. With `--promote`, `CURRENT` is updated only if the new model's accuracy and ROC-AUC are
not worse than production beyond a small tolerance. A run takes about 7 minutes and 5 GB of RAM.

Dependencies are pinned. The saved models were pickled with scikit-learn 1.7.2, so upgrade
scikit-learn only together with retraining.

---

## Running locally

```bash
pip install -r requirements-dev.txt
python -m pytest -q                                  # Python tests
pre-commit install                                   # lint and format on every commit
cd worker && npm install && npm test                 # JavaScript parity tests
npx wrangler dev                                     # Worker on http://localhost:8787 (local D1)
python api_server.py                                 # or the Flask API on http://localhost:8000
```

For `wrangler dev`, put `ADMIN_KEY="something"` in `worker/.dev.vars` and run
`npx wrangler d1 migrations apply detector-feedback --local` once.

Flask configuration: `ADMIN_KEY`, `FEEDBACK_PATH` (default `./feedback_store.csv`),
`MODEL_VERSION` (serve a version other than `CURRENT`), `LOG_LEVEL`, `PORT`.

Command-line client: `python cli_client.py`, or
`API_BASE=https://<your-worker>.workers.dev python cli_client.py`.

---

## How It Works

1. Text is cleaned: lowercasing, HTML/URL/email removal, whitespace normalization
2. TF-IDF over unigrams and bigrams (30k vocabulary, 20k kept by chi-squared selection)
3. 7 stylistic features (stopword ratio, sentence count, punctuation ratio, ...) standardized
   and weighted 0.3
4. Linear SVM margin, then Platt calibration to a probability
5. Users can submit a corrected label, stored with the model version for the next training run

---

## Authors

- **Omar Abdelhady** ([@3-bhd](https://github.com/3-bhd))
- **Ahmed Monir** ([@MonirCSauc](https://github.com/MonirCSauc))

The American University in Cairo
