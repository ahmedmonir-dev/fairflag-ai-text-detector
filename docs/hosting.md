# Hosting the public demo on Render

An always-on alternative, paid from a student credit: `docs/azure.md`.

Decision, 24 December 2026: a Docker container on **Render's free plan**, serving `v3-int8`, the
compressed copy of v3. Limits below were read on each host's own pages on that date. Check them again
before relying on them.

## Why Render

The rule is to pay for nothing and to give no payment card.

| Host | Free offer | Card | Verdict |
|---|---|---|---|
| [Render](https://render.com/docs/free) | 512 MB, 0.1 CPU, 750 hours a month | [no](https://render.com/articles/platforms-with-a-real-free-tier-for-developers-in-2026) | **chosen** |
| [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview) | Docker needs PRO, $9 a month. Free accounts older than 30 days get 2 [ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu) Spaces, Gradio only | not needed for ZeroGPU | second choice, if the model outgrows Render |
| [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) | up to 2.7 GB, sleeps after 12 hours | not checked | needs a new page in Streamlit, and has no API |
| [Koyeb](https://www.koyeb.com/docs/faqs/pricing) | 512 MB, 0.1 CPU | yes | out |
| [Google Cloud Run](https://docs.cloud.google.com/free) | 180,000 vCPU-seconds a month | yes | out |
| [Modal](https://modal.com/docs/guide/billing) | $30 of credit a month | yes | out |

## What the free plan means

- After 15 minutes without a visitor the server stops. The next visitor waits about a minute.
- One server awake all month uses at most 744 of the 750 hours. A second free service in the same
  workspace would share them.
- The disk is wiped at each restart, so `FEEDBACK_ENABLED=false`: nothing a visitor types is stored.
- Without a payment method, Render suspends the service at a limit instead of charging. Do not add one.

## Measured

`docker run --memory 512m --memory-swap 512m --cpus 0.1`, on an Intel Xeon at 2.3 GHz, with
`hosting/load_test.py`. This imitates the plan. Render's own machines may be faster or slower.

| | |
|---|---|
| Start to first healthy answer | 22 s |
| Memory after start / after the load tests | 307 to 342 MB / 373 to 394 MB of 512 MB |
| One visitor at a time | p50 2.2 s, p95 2.3 s |
| Two at a time | p50 4.5 s, p95 5.5 s, 0.44 answers a second |
| Four at a time, texts of 20,000 characters | slowest answer 17 s, no crash |

`v3-int8` gives the same answer as v3 on 99.2% of 6,278 validation texts and 99.3% of 20,829 test texts.
The rest move to or from "not sure"; none goes from AI to human or back. The highest false flag rate in
any test set is 2.2% (v3: 2.5%). `model_comparison/compress.py` checks this before it saves the model.

## Test it on your own computer

With Python, no Docker or PyTorch needed:

```bash
python -m venv .venv-serve
.venv-serve\Scripts\activate                   # Windows. On Linux or macOS: source .venv-serve/bin/activate
pip install -r requirements-serve.txt
set MODEL_VERSION=v3-int8                      # Command Prompt. PowerShell: $env:MODEL_VERSION="v3-int8"
python api_server.py                           # http://localhost:8000
```

With Docker, exactly what the host runs: `docker build -t detector .`, then
`docker run --rm -p 8000:8000 --memory 512m detector`.

## Go live

1. Push the branch to GitHub. The model file is 91 MB, under GitHub's 100 MB limit. GitHub warns above
   50 MB; that is expected.
2. On [dashboard.render.com](https://dashboard.render.com), sign up with GitHub. Give no card.
3. **New > Blueprint**, pick the repository and the branch. Render reads `render.yaml`. Check that it says
   **Free**, then apply. If it asks for a card, stop: something is set to a paid plan. **New > Web Service**
   with Docker and the Free plan gives the same server.
4. Test it: `python hosting/load_test.py https://<name>.onrender.com --requests 5 --users 2`

Pushes do not change the live demo (`autoDeployTrigger: off`). To update it, press **Manual Deploy**.

## Swap the model

1. Save the new version in `artifacts/models/<version>/`, the same way as v3.
2. Compress it: `python -m model_comparison.compress <version> --scores <score file>`.
3. Change `MODEL_VERSION` in the `Dockerfile`, and commit the new folder. Nothing else changes.

The build loads the model once, so a missing or damaged file fails the build and the old demo stays up.
The model has to fit: under 100 MB for GitHub and under 512 MB of memory while running. CI tests both.

## Roll back

In Render, open the service, then **Deploys**, and press **Rollback** next to an earlier one
([docs](https://render.com/docs/rollbacks)). The free plan keeps old builds for 7 days. To go back by code, set `MODEL_VERSION` to the earlier version and deploy. Do not put v1 or v2 online: they flag most
human essays as AI.
