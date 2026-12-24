# AI vs Human Text Detector

Tells AI-written from human-written English text, and says "not sure" when the signs are mixed.
A linear model and a small fine-tuned transformer vote together behind a Flask API. An older,
linear-only version runs on a Cloudflare Worker.

[![CI](https://github.com/MonirCSauc/fairflag-ai-text-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/MonirCSauc/fairflag-ai-text-detector/actions/workflows/ci.yml)

---

## Overview

- **Current model, v3:** TF-IDF on words and characters with a linear SVM, plus a fine-tuned
  DistilRoBERTa. It was chosen from eleven options on the same texts (`model_comparison/RESULTS.md`).
- **Three answers:** AI-generated, human-written or not sure. The cuts allow at most 1% false flags
  in the worst kind of writing in the validation data.
- **Older linear versions, v1 and v2:** one script trains, calibrates, evaluates and saves them.
- **Cloudflare Worker (JavaScript):** serves v2 only, because it cannot run a transformer. The weights are exported to JSON and the
  Worker computes the same features and scores. Tests check that the JavaScript scores equal
  the Python scores to within 1e-9 (in practice about 1e-15).
- **Feedback:** user corrections go to a Cloudflare D1 database, tagged with the model version,
  and can be added to the next training run.
- **Flask API:** the same endpoints in Python. This is what serves v3.

---

## Model Performance

**No version is proof that someone used AI.** v3 rarely flags human writing: at most 2.5% in any test
set below, against up to 99% for v2. The price is that it often says "not sure", on about half of the
unseen texts, and it misses most text by Claude and most paraphrased AI text. In the table, "not sure"
counts as not flagged for v3.

**Do not use v1 or v2 to judge real people's writing.** Both flag a large share of it as AI.

<!-- evaluation:start -->
**Human texts wrongly flagged as AI (false positive rate), by domain**

| Human text | v1 | v2 | v3 |
|---|---|---|---|
| student essays (training dataset), n = 105 | 1.0% (0.0 to 2.9) | 1.0% (0.0 to 2.9) | 0.0% (0.0 to 3.5) |
| high school and university essays, n = 984 | 82.8% (80.4 to 85.1) | 83.3% (81.0 to 85.6) | 0.6% (0.2 to 1.1) |
| news articles (Reuters), n = 1,000 | 47.6% (42.8 to 52.7) | 50.5% (45.9 to 55.6) | 0.0% (0.0 to 7.1) |
| short stories (WritingPrompts), n = 1,000 | 41.1% (38.1 to 44.2) | 42.4% (39.4 to 45.5) | 1.3% (0.7 to 2.0) |
| university assignments (BAWE), n = 1,326 | 22.7% (20.5 to 25.0) | 23.3% (21.0 to 25.5) | 0.0% (0.0 to 0.3) |
| TOEFL essays (TOEFL-91), n = 91 | 85.7% (78.0 to 92.3) | 86.8% (79.1 to 93.4) | 2.2% (0.0 to 5.5) |
| TOEFL essays (ETS), n = 996 | 70.6% (67.6 to 73.2) | 72.0% (69.1 to 74.6) | 0.0% (0.0 to 0.4) |
| learner posts (Lang-8), n = 768 | 81.2% (78.4 to 84.1) | 82.3% (79.6 to 84.9) | 0.3% (0.0 to 0.7) |
| learner classwork (PELIC), n = 485 | 69.1% (65.4 to 73.2) | 70.1% (66.2 to 74.2) | 0.0% (0.0 to 0.8) |
| news (CNN, MAGE), n = 200 | 33.5% (27.0 to 40.0) | 35.5% (28.5 to 42.0) | 0.0% (0.0 to 1.8) |
| dialogue (DialogSum, MAGE), n = 162 | 88.9% (84.0 to 93.2) | 90.7% (86.4 to 95.1) | 2.5% (0.6 to 5.0) |
| film reviews (IMDb, MAGE), n = 197 | 57.9% (51.3 to 65.0) | 58.9% (51.8 to 66.0) | 1.0% (0.0 to 2.5) |
| medical answers (PubMedQA, MAGE), n = 200 | 98.0% (95.5 to 99.5) | 99.0% (97.5 to 100.0) | 1.0% (0.0 to 2.5) |

**AI texts caught (true positive rate)**

| AI text | v1: caught | v1: caught at 1% FPR | v2: caught | v2: caught at 1% FPR | v3: caught | v3: caught at 1% FPR |
|---|---|---|---|---|---|---|
| student essays (training dataset), AI | 99.9% (99.8 to 100.0) | 99.9% (99.7 to 100.0) | 99.9% (99.8 to 100.0) | 99.9% (99.7 to 100.0) | 96.7% (95.7 to 97.6) | 99.8% (99.5 to 100.0) |
| high school and university essays, GPT-3.5 | 100.0% (99.6 to 100.0) | 56.0% (52.4 to 63.7) | 100.0% (99.6 to 100.0) | 55.9% (52.2 to 63.7) | 96.8% (95.8 to 97.8) | 98.7% (95.2 to 99.5) |
| high school and university essays, Claude | 98.0% (97.1 to 98.8) | 6.5% (5.0 to 9.1) | 98.3% (97.4 to 99.1) | 6.5% (5.0 to 9.1) | 22.0% (19.5 to 24.7) | 29.8% (18.4 to 38.7) |
| news articles (Reuters), GPT-3.5 | 98.4% (97.4 to 99.3) | 61.2% (49.3 to 70.0) | 98.4% (97.4 to 99.3) | 61.3% (48.9 to 69.6) | 90.8% (88.3 to 92.9) | 99.5% (98.7 to 100.0) |
| news articles (Reuters), Claude | 94.7% (92.9 to 96.2) | 22.2% (13.7 to 32.7) | 95.4% (93.6 to 96.9) | 21.9% (13.4 to 32.4) | 21.0% (18.0 to 24.2) | 83.1% (75.4 to 89.8) |
| short stories (WritingPrompts), GPT-3.5 | 92.9% (91.3 to 94.3) | 3.0% (1.3 to 13.3) | 93.4% (91.8 to 94.8) | 3.0% (1.3 to 13.4) | 99.0% (98.4 to 99.5) | 98.5% (97.7 to 99.5) |
| short stories (WritingPrompts), Claude | 66.7% (63.8 to 69.4) | 0.1% (0.0 to 0.7) | 69.1% (66.4 to 71.9) | 0.1% (0.0 to 0.7) | 36.4% (33.4 to 39.3) | 32.5% (25.2 to 41.0) |
| news (CNN, MAGE), GPT-4 | 90.5% (86.5 to 94.5) | 27.0% (4.4 to 53.2) | 90.5% (86.5 to 94.5) | 26.0% (4.4 to 51.6) | 54.0% (47.0 to 61.0) | 70.0% (61.3 to 77.7) |
| news (CNN, MAGE), human text paraphrased by GPT-3.5 | 57.5% (50.5 to 63.5) | 3.5% (0.0 to 17.2) | 60.5% (53.5 to 66.5) | 3.5% (0.0 to 17.0) | 0.5% (0.0 to 1.5) | 3.5% (1.1 to 7.0) |
| news (CNN, MAGE), GPT-4, then paraphrased | 93.5% (90.0 to 96.5) | 19.5% (1.5 to 46.9) | 94.5% (91.5 to 97.5) | 19.0% (1.5 to 46.0) | 15.5% (10.5 to 21.0) | 30.0% (18.7 to 40.5) |
| dialogue (DialogSum, MAGE), GPT-4 | 95.8% (92.1 to 98.8) | 3.0% (0.6 to 11.8) | 97.0% (93.9 to 99.4) | 2.4% (0.6 to 11.8) | 73.3% (66.7 to 80.6) | 58.2% (50.9 to 81.4) |
| dialogue (DialogSum, MAGE), human text paraphrased by GPT-3.5 | 91.5% (87.5 to 95.0) | 1.5% (0.0 to 9.5) | 92.5% (88.5 to 96.0) | 1.5% (0.0 to 9.7) | 5.0% (2.0 to 8.0) | 2.0% (0.5 to 9.2) |
| dialogue (DialogSum, MAGE), GPT-4, then paraphrased | 95.8% (92.7 to 98.4) | 2.1% (0.0 to 9.0) | 97.4% (94.8 to 99.5) | 2.1% (0.0 to 8.8) | 20.4% (15.2 to 26.2) | 14.1% (9.9 to 27.6) |
| film reviews (IMDb, MAGE), GPT-4 | 98.0% (96.0 to 99.5) | 5.5% (1.9 to 36.7) | 99.0% (97.5 to 100.0) | 5.0% (1.9 to 36.4) | 90.0% (85.5 to 94.0) | 87.5% (82.4 to 100.0) |
| film reviews (IMDb, MAGE), human text paraphrased by GPT-3.5 | 91.0% (86.4 to 95.0) | 2.0% (0.5 to 11.7) | 91.5% (87.4 to 95.5) | 2.0% (0.5 to 11.7) | 1.5% (0.0 to 3.5) | 1.0% (0.0 to 21.0) |
| film reviews (IMDb, MAGE), GPT-4, then paraphrased | 99.5% (98.5 to 100.0) | 8.5% (4.4 to 34.4) | 100.0% (98.2 to 100.0) | 8.0% (4.9 to 34.8) | 52.5% (45.5 to 59.0) | 47.5% (40.4 to 89.3) |
| medical answers (PubMedQA, MAGE), GPT-4 | 99.0% (97.5 to 100.0) | 7.0% (3.4 to 11.1) | 99.0% (97.5 to 100.0) | 7.0% (3.4 to 11.3) | 51.0% (44.0 to 58.0) | 55.5% (24.6 to 67.8) |
| medical answers (PubMedQA, MAGE), human text paraphrased by GPT-3.5 | 98.5% (96.5 to 100.0) | 2.0% (0.5 to 5.1) | 98.5% (96.5 to 100.0) | 2.0% (0.5 to 5.0) | 3.0% (1.0 to 5.5) | 3.5% (0.0 to 7.2) |
| medical answers (PubMedQA, MAGE), GPT-4, then paraphrased | 97.0% (94.5 to 99.0) | 1.5% (0.0 to 3.5) | 97.0% (94.5 to 99.0) | 1.5% (0.0 to 3.5) | 14.0% (9.5 to 19.5) | 15.0% (1.0 to 22.3) |

**Accuracy on the training dataset's own kind of essay**

| Test set | v1 | v2 | v3 |
|---|---|---|---|
| Essays with no near copy in training | 99.86% (99.64 to 100.00) | 99.86% (99.64 to 100.00) | 96.94% (96.07 to 97.79) |

Brackets hold 95% intervals from a bootstrap resampled by group. Source: `evaluation/reports/`, written by `python -m evaluation --versions v1 v2 --scores v3=<file>.csv --update-readme`.
<!-- evaluation:end -->

How to read it:
- "Caught" uses the served threshold. It means little next to the false positive rates above, because
  the models call most formal writing AI.
- "Caught at 1% FPR" asks how many AI texts a stricter threshold would catch if it wrongly flagged at
  most 1% of the human texts in the same row's domain. It measures the scores, not the served model.
- The in-domain test essays have no copy in training, not even one with altered letters. Few human
  essays pass that test (105), because most human essays in the dataset have copies. In-domain
  accuracy therefore rests mostly on AI essays, and the in-domain false positive rate is imprecise.
- `evaluation/reports/v1.md` and `v2.md` also cover attacks, calibration and confident mistakes.

What changed in v2:
- The stylistic-feature scaler is fit on the training split only (v1 fit it on every row,
  including the test split).
- Confidence is calibrated with Platt scaling, fitted on out-of-fold scores from the training
  split. v1 reported a sigmoid of the SVM margin, which was off by about 8 points on average. This holds only for text
  like the training data; on outside text v2 is more confident in its mistakes than v1.
- Everything is versioned in `artifacts/models/<version>/` with a model card.

Earlier versions of this page reported 99.97% accuracy. That test split held near copies of training
essays. See `research/RESULTS.md` for how this was found.

---

## Repository Structure
```
├── worker/                      # Cloudflare Worker (runs v2)
│   ├── src/index.js             #   routes, validation, D1 feedback, admin download
│   ├── src/model.js             #   features + SVM + calibration in JavaScript
│   ├── model/model.json         #   exported weights (generated, do not edit)
│   ├── migrations/              #   D1 schema
│   ├── test/                    #   parity tests against Python
│   └── wrangler.toml
├── data_pipeline/               # builds the training datasets, see DATA_CARD.md
├── training/
│   ├── train.py                 # train, calibrate, evaluate, version, promote
│   ├── export_for_worker.py     # model bundle -> worker/model/model.json
│   └── package_v1.py            # one-off: original model -> bundle format
├── artifacts/models/
│   ├── CURRENT                  # version served by the Flask API (v3)
│   ├── WORKER                   # version exported to the Worker (v2)
│   ├── v1/                      # original model
│   ├── v2/                      # linear model + model_card.json (metrics, data hash)
│   ├── v3/                      # linear model + transformer (weights not in Git, see below)
│   └── v3-int8/                 # v3 with compressed weights, for the public server
├── model_comparison/            # candidates, scores, cuts, RESULTS.md, packaging of v3
├── evaluation/                  # frozen test suites, metrics, reports (python -m evaluation)
├── Cleaning.py                  # data cleaning + EDA -> data/AI_Human_Cleaned.csv
├── model_bundle.py              # format of v1 and v2, shared feature code
├── combined_bundle.py           # format of v3
├── preprocess_utils.py          # text cleaning + stylistic features
├── inference_svm.py             # Python inference
├── api_server.py                # Flask API
├── Dockerfile, render.yaml      # public server, see docs/hosting.md
├── hosting/load_test.py         # times a running server
├── streamlit_app/               # the page for Streamlit Community Cloud, see docs/streamlit.md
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

**Rollback of the Worker:** redeploy an earlier commit, or point `artifacts/models/WORKER` at the
previous version, run `python training/export_for_worker.py`, push, and run the workflow again.

**Rollback of the Flask API:** start it with `MODEL_VERSION=v2`, or write `v2` into
`artifacts/models/CURRENT`.

---

## Hosting the public demo (free plan)

The `Dockerfile` serves `v3-int8`: v3 with its transformer compressed from 328 MB to 91 MB, on ONNX
Runtime instead of PyTorch. It fits in 512 MB of memory. `render.yaml` describes the server for Render's
free plan. It is not online yet. Steps, limits, measurements and rollback: `docs/hosting.md`.

```bash
docker build -t detector .
docker run --rm -p 8000:8000 --memory 512m detector      # http://localhost:8000
```

There is also a Streamlit page with the same model, for Streamlit Community Cloud: `docs/streamlit.md`.

---

## Training a new linear version

```bash
pip install -r requirements-dev.txt
python Cleaning.py                                   # data/AI_Human.csv -> data/AI_Human_Cleaned.csv
python research/near_duplicates.py                   # data/groups.npy
python -m evaluation.build_suites                    # held-out rows (see below)
python training/train.py --version v4                # train, calibrate, evaluate, save
python training/train.py --version v4 --feedback feedback_store.csv --promote
python training/export_for_worker.py                 # refresh the Worker's model.json
```

`train.py` splits by near-duplicate group and uses the same held-out rows for every version
(`data/suites/split.csv`), so no copy of a validation or test essay is in training. Feedback that
copies a held-out text is dropped, and feedback that matches a training essay replaces its label.
With `--promote`, `WORKER` is updated only if the new model's false positive rate, accuracy and
ROC-AUC on the **validation** essays are not worse than production beyond a small tolerance. The gate
covers only essays like the training data, so run the evaluation below before you trust a version.

---

## Evaluating a version

```bash
python research/near_duplicates.py                   # data/groups.npy
git clone https://github.com/vivek3141/ghostbuster-data.git data/ghostbuster
# and two MAGE files in data/mage/: see the top of evaluation/build_suites.py
python -m evaluation.build_suites                    # writes data/suites/, checks it against the manifest
python -m evaluation --versions v1 v2 --scores v3=data/comparison/v4/v3-scores.csv --update-readme
```

`python -m model_comparison.package combined --version v3` writes v3 and its scores file. The last
command scores each version on every test suite and writes JSON and Markdown reports to
`evaluation/reports/`. `evaluation/manifest.json` holds the SHA-256 of each test file, and the command
stops if a file has changed. Never tune a model or choose a threshold on these test files.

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

**v3 needs two more things:** `pip install -r requirements-transformer.txt`, and its weights
(`model.safetensors`, 328 MB) in `artifacts/models/v3/`. They are over GitHub's 100 MB file limit, so
they are not in this repository. The API checks their SHA-256 against the model card. Without them,
set `MODEL_VERSION=v2`; the tests of v3 are then skipped.

Flask configuration: `ADMIN_KEY`, `FEEDBACK_PATH` (default `./feedback_store.csv`),
`FEEDBACK_ENABLED` (`false` stores nothing), `MODEL_VERSION` (serve a version other than `CURRENT`), `LOG_LEVEL`, `PORT`.

Command-line client: `python cli_client.py`, or
`API_BASE=https://<your-worker>.workers.dev python cli_client.py`.

---

## How It Works

**v3**

1. Text is lowercased, links, HTML, accents and curly quotes are removed
2. A linear SVM scores word pairs, punctuation and character sequences
3. DistilRoBERTa scores the first 256 tokens (about 200 words)
4. Each score is divided by its spread on validation texts, and the two are added
5. Two cuts turn the sum into AI-generated, human-written or not sure

**v1 and v2**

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
