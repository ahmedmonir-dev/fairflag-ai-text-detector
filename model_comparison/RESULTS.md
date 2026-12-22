# Which model should replace v2?

Measured 22 Dec 2026. Every number comes from `TABLE.md` (written by `python -m model_comparison.results`)
or `data/comparison/leave_out_linear_wc.json`. All models saw the same validation texts and the same
frozen test sets. `CURRENT` has not changed.

## Choice

**Use the linear model and the small transformer together ("combined").** The choice was made on the
validation split, where it has the best AUC and catches the most AI text under the same limits. If only
one small model can be served, use `linear_wc`.

| | v2 | v2 recipe, new data | Linear, words + characters | DistilRoBERTa | **Combined** | Public detector |
|---|---|---|---|---|---|---|
| **Validation:** AUC, mean of nine kinds of writing | 0.690 | 0.851 | 0.941 | 0.963 | **0.970** | 0.969 |
| **Validation:** AI caught | 0.4% | 18.7% | 49.5% | 66.8% | **73.4%** | 65.5% |
| **Unseen writing:** humans flagged, average | 0.0% | 0.4% | 0.7% | 1.5% | **1.1%** | 0.7% |
| Humans flagged, worst test set | 0.0% | 1.6% | 2.2% | 8.0% | **6.6%** | 2.9% |
| Humans flagged, non-native writers | 0.0% | 0.8% | 1.3% | 1.6% | **1.9%** | 0.3% |
| AI caught | 0.7% | 8.7% | 20.7% | 33.3% | **39.2%** | 53.5% |
| "Not sure" on human text | 91.2% | 86.9% | 63.3% | 57.5% | **51.8%** | 74.7% |
| "Not sure" on AI text | 98.9% | 88.8% | 74.6% | 59.6% | **54.9%** | 45.9% |
| AUC | 0.751 | 0.756 | 0.837 | 0.829 | **0.868** | 0.910 |
| Time per text on 4 CPU cores, median / p95, ms | 2.1 / 4.7 | 4.6 / 7.9 | 4.6 / 10.6 | 55 / 104 | **60 / 115** | 101 / 156 |
| Size, MB | 1.6 | 1.0 | 3.7 | 329 | **332** | 499 |
| Cloud Run cost per 1,000 texts | $0.0006 | $0.0009 | $0.0009 | $0.0060 | **$0.0064** | $0.0106 |

v2 looks harmless here only because it uses the new, strict cuts. As served today (AI at 50% or more) it
flags 83.3% of the unseen essays (`evaluation/reports/v2.md`).

## The three answers

Two cuts, both set on validation only. Above the upper one, at most 1% of human texts were flagged in the
worst of the nine kinds of writing. Below the lower one, at most 5% of AI texts were missed in the worst
one. Everything between is "not sure".

On unseen writing the combined model says "not sure" for about half the texts: 52% of human ones, 55% of
AI ones. On student essays like the training data it does so for 5%.

## Against the targets in CLAUDE.md

| Target | Combined | Met? |
|---|---|---|
| At most 5% of unseen human essays flagged | 1.1% (0.5 to 1.8) | yes |
| At most 5% of non-native essays flagged | 0.0%, 0.2%, 0.9% on three sets; 6.6% on TOEFL-91 (6 of 91 texts, 2.2 to 12.1) | not on TOEFL-91 |
| 80% of GPT essays caught at 1% false flags | 87.0% | yes |
| 50% of Claude essays caught at 1% false flags | 12.1% | **no** |

## What else the runs show

- **Text features matter as much as the data.** On the same new data, keeping stop words and punctuation
  and adding character n-grams raised AUC on unseen writing by 0.081 (0.070 to 0.092) over the v2 recipe.
- **Adding the transformer helps.** Combined beats the linear model by 0.031 AUC (0.021 to 0.040) on
  unseen writing. The transformer alone does not (-0.009, -0.024 to +0.005).
- **The public detector is better on unseen writing**, by 0.073 AUC over the linear model, and reaches
  0.941 on ordinary, not lowercased text. It is
  [fakespot-ai/roberta-base-ai-text-detection-v1](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1)
  (Apache 2.0). We could not check whether its training data overlaps our test sets.
- **Unfamiliar human writing stays safe.** With one kind of writing left out of the linear model's
  training, it flagged 0% to 3.4% of the human texts of that kind. It caught only 5% to 74% of the AI
  texts, so it mostly becomes unsure instead of wrong.
- **Typos and synonyms hide AI text.** With 100 character typos the combined model's catch rate falls from
  89.5% to 7.4%. False flags on human text do not rise.

## Limits

- DistilRoBERTa was trained on a CPU: 11,845 of the 47,924 training texts, one epoch, seed 42, and only
  the first 256 tokens of each text. `transformer_gpu.ipynb` trains it and ModernBERT on everything with
  512 tokens. That notebook has not been run on a GPU yet.
- The public detector was also given 256 tokens.
- Validation holds 74 to 168 human texts for each kind of writing except essays (1,504), so a 1% cut rests
  on one or two texts. Test results, not validation, show the real false flag rate.
- The leave-one-out runs cover the linear model only.
- Costs assume 4 vCPUs, 2 GiB and one request at a time, without the free tier or cold starts
  ([prices](https://cloud.google.com/run/pricing)). The linear model could stay on Cloudflare's free plan,
  which allows [10 ms of CPU per request](https://developers.cloudflare.com/workers/platform/limits/). Its
  slowest 5% of texts took longer than that in Python, and the JavaScript version is not written.

## Run it again

```bash
pip install -r model_comparison/requirements.txt
python -m model_comparison.data                       # needs data/v3 and data/suites
python -m model_comparison.linear served_v2           # then svm_recipe, linear_wc
python -m model_comparison.transformer train distilbert/distilroberta-base \
    --name distilroberta_12k --max-len 256 --train-rows 12000 --dropout 0
python -m model_comparison.transformer reference fakespot-ai/roberta-base-ai-text-detection-v1 \
    --name fakespot_public --max-len 256              # about 50 minutes on 4 cores
python -m model_comparison.combine linear_wc distilroberta_12k
python -m model_comparison.leave_out linear_wc
python -m model_comparison.latency                    # with nothing else running
python -m model_comparison.results && python -m model_comparison.track
```
