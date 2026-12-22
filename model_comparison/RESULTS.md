# Which model should replace v2?

Measured 22 Dec 2026. Numbers come from `TABLE-v4.md` (written by `python -m model_comparison.results`)
unless the text says otherwise. All models saw the same validation texts and the same frozen test sets.
`TABLE-v3.md` keeps the first comparison, on the older v3 dataset. The choice is saved as model **v3** and
`CURRENT` points to it.

## Choice

**Use the linear model and the small transformer together ("combined"), trained on v4.** It is the best
model in validation that also passes the safety check: at most 5% of human texts flagged in every frozen
test set. If only one small model can be served, use `linear_wc`.

### Why not the fully trained transformers?

They were trained on a free Colab GPU with all 57,578 texts and 512 tokens. They win in validation and then
flag too many people in the frozen test sets:

| | Validation AUC | Validation: AI caught | Humans flagged, average | Worst test set | AI caught, unseen | Under 5% everywhere? |
|---|---|---|---|---|---|---|
| ModernBERT | 0.989 | 83.1% | 2.7% | 14.2%, dialogue | 52.8% | no |
| DistilRoBERTa + ModernBERT | 0.989 | 86.4% | 3.9% | 20.9%, TOEFL-91 | 62.2% | no |
| Linear + ModernBERT | 0.984 | 86.3% | 2.5% | 12.1%, TOEFL-91 | 57.6% | no |
| DistilRoBERTa, full training | 0.982 | 63.9% | 1.4% | 9.9%, TOEFL-91 | 55.7% | no |
| Linear + DistilRoBERTa, full training | 0.982 | 73.2% | 1.4% | 5.5%, TOEFL-91 | 48.2% | no |
| **Combined (linear + DistilRoBERTa on 17,173 texts)** | 0.977 | 74.5% | 0.7% | 2.5%, dialogue | 41.5% | **yes** |

ModernBERT was the pick on validation alone, before its test scores existed. It failed the check, so the
choice went down the validation ranking to the first model that passes. That model was already the written
choice before the GPU runs. This use of the test sets as a pass or fail check means they are no longer
fully untouched: a new, unused test set is needed before claiming more than these numbers.

The likely reason is that validation holds the same kinds of writing as training, so it cannot show how a
model treats new ones. More kinds of human writing in validation, above all by non-native writers, would let
the cuts protect them. That is the best next step, and could make a fully trained transformer usable.

| | v2 | Linear, v4 | DistilRoBERTa, v4 | **Combined, v4** | Combined, v3 | Public detector |
|---|---|---|---|---|---|---|
| **Validation:** AUC, mean of 13 kinds of writing | 0.716 | 0.950 | 0.975 | **0.977** | 0.945 | 0.961 |
| **Validation:** AI caught | 0.5% | 51.4% | 67.4% | **74.5%** | 66.3% | 66.3% |
| **Unseen writing:** humans flagged, average | 0.0% | 0.4% | 0.5% | **0.7%** | 1.2% | 0.6% |
| Humans flagged, worst test set | 0.0% | 1.5% | 1.9% | **2.5%** | 7.7% | 2.6% |
| Humans flagged, non-native writers | 0.0% | 0.5% | 0.0% | **0.6%** | 2.2% | 0.3% |
| AI caught | 0.7% | 25.1% | 35.7% | **41.5%** | 39.3% | 52.2% |
| "Not sure" on human text | 91.2% | 58.6% | 45.8% | **50.2%** | 88.3% | 74.8% |
| "Not sure" on AI text | 98.9% | 70.7% | 56.9% | **54.8%** | 60.4% | 47.2% |
| AUC | 0.751 | 0.863 | 0.840 | **0.885** | 0.868 | 0.910 |
| Time per text on 4 CPU cores, median / p95, ms | 1.8 / 3.4 | 4.1 / 8.9 | 33 / 37 | **37 / 46** | same models | 63 / 67 |
| Size, MB | 1.6 | 3.7 | 329 | **332** | 332 | 499 |
| Cloud Run cost per 1,000 texts | $0.0006 | $0.0008 | $0.0037 | **$0.0041** | same models | $0.0068 |

v2 looks harmless here only because it uses the new, strict cuts. As served today (AI at 50% or more) it
flags 83.3% of the unseen essays (`evaluation/reports/v2.md`).

"Combined, v3" has cuts from the v4 validation split, like every other column. With cuts from v3's own
validation split it says "not sure" on 52% of human text (`TABLE-v3.md`).

## Does the newer data raise false flags?

No, not on the frozen test sets. Over all unseen human texts, the linear model's false flags fell from 0.57%
to 0.24% (change -0.32 points, -0.51 to -0.16) and the combined model's from 0.62% to 0.42% (-0.20 points,
-0.40 to 0.00). This was a one-off calculation from the saved scores.

v4 also catches more of the newer AI models in validation. The combined model caught 53% of GPT-5 mini texts
(0% when trained on v3) and 95% of GPT-4o texts (55%).

For the transformer, part of the gain may come from more training texts (17,173 against 11,845). The linear
model used all of the data both times.

## The three answers

Two cuts, both set on validation only. Above the upper one, at most 1% of human texts were flagged in the
worst of the 13 kinds of writing. Below the lower one, at most 5% of AI texts were missed in the worst one.
Everything between is "not sure".

On unseen writing the combined model says "not sure" for about half the texts: 50% of human ones, 55% of AI
ones. On student essays like the training data it does so for 6%.

## Against the targets in CLAUDE.md

| Target | Combined, v4 | Met? |
|---|---|---|
| At most 5% of unseen human essays flagged | 0.6% (0.2 to 1.1) | yes |
| At most 5% of non-native essays flagged | 0.0%, 0.0% and 0.3% on three sets; 2.2% on TOEFL-91 (2 of 91 texts, 0.0 to 5.5) | yes |
| 80% of GPT essays caught at 1% false flags | 98.7% | yes |
| 50% of Claude essays caught at 1% false flags | 29.8% (12.4% with v3) | **no** |

## What else the runs show

- **The public detector is better on unseen writing**: AUC 0.910 against 0.885, and 0.941 on ordinary, not
  lowercased text. It misses newer models, though: 4% of GPT-5 mini texts caught in validation. It is
  [fakespot-ai/roberta-base-ai-text-detection-v1](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1)
  (Apache 2.0). We could not check whether its training data overlaps our test sets.
- **A second, much larger public detector does best on unseen writing, at a price.**
  [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) (MIT) reaches AUC
  0.938 and catches 61.3% of AI texts, 79.6% of the Claude essays among them. It flags 1.1% of human texts on
  average, but 8 of the 91 TOEFL-91 essays (8.8%), and says "not sure" on 84% of human text. It takes 843 ms
  per text on 4 CPU cores and 1,736 MB. In validation it is just behind the combined model (AUC 0.975, 72.1%
  caught), so the choice stands. It was scored on a Colab GPU with 512 tokens, twice what the others got,
  and only on lowercased text. Its training data may overlap our test sets, which we could not check.
- **Text features matter as much as the data.** On v3, keeping stop words and punctuation and adding
  character n-grams raised AUC on unseen writing by 0.081 (0.070 to 0.092) over the v2 recipe.
- **Unfamiliar human writing stays safe.** With one kind of writing left out of the linear model's training
  (v3 data), it flagged 0% to 3.4% of the human texts of that kind.
- **Typos hide AI text.** With 100 character typos the combined model's catch rate falls from 95.8% to 5.3%.
  False flags on human text do not rise.

## Limits

- The chosen DistilRoBERTa was trained on a CPU: 17,173 of the 57,578 training texts, one epoch, seed 42, and
  only the first 256 tokens of each text. `transformer_gpu.ipynb` made the fully trained ones. Each was
  trained once, so part of the difference may be chance.
- TOEFL-91 has 91 texts, so 5% is 4 or 5 essays. The 5.5% of linear + full DistilRoBERTa is one essay over.
- The public detector was also given 256 tokens.
- Validation holds 74 to 168 human texts for each kind of writing except essays (1,495), so a 1% cut rests
  on one or two texts. Test results, not validation, show the real false flag rate.
- v4 holds academic and news articles, so MAGE's PubMed and CNN sets and Ghostbuster's news are closer to seen
  writing than they were with v3.
- Validation has only 17 texts by Claude, too few to judge.
- The leave-one-out runs cover the linear model on v3 only.
- Times vary between runs of the same machine. Compare them only within one table.
- Costs assume 4 vCPUs, 2 GiB and one request at a time, without the free tier or cold starts
  ([prices](https://cloud.google.com/run/pricing)). The linear model could stay on Cloudflare's free plan,
  which allows [10 ms of CPU per request](https://developers.cloudflare.com/workers/platform/limits/), but its
  JavaScript version is not written or timed.

## Run it again

```bash
pip install -r model_comparison/requirements.txt
python -m model_comparison.data                       # needs data/v4 and data/suites
python -m model_comparison.linear served_v2
python -m model_comparison.linear linear_wc
python -m model_comparison.transformer train distilbert/distilroberta-base \
    --name distilroberta_17k --max-len 256 --train-rows 17316 --dropout 0
python -m model_comparison.transformer reference fakespot-ai/roberta-base-ai-text-detection-v1 \
    --name fakespot_public --max-len 256              # about 50 minutes on 4 cores
python -m model_comparison.combine linear_wc distilroberta_17k
python -m model_comparison.latency                    # with nothing else running
python -m model_comparison.results --baseline served_v2 && python -m model_comparison.track
python -m model_comparison.package combined --version v3
```

Put `COMPARISON_DATA=v3` in front of the commands for the older dataset. `python -m model_comparison.rescore`
brings models from that comparison into this one.
