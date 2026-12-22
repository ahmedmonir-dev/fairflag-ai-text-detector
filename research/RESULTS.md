# Diagnostic results (22 Dec 2026)

Scripts: `ood_ghostbuster.py`, `near_duplicates.py`, `experiments.py`. FPR = human text flagged as AI,
TPR = AI text caught, both at the default threshold. AUC ignores the threshold.
Outside data: [Ghostbuster](https://github.com/vivek3141/ghostbuster-data), texts of 250+ characters.

## Saved models on outside text

| Human text | n | v1 FPR | v2 FPR | v1 wrong at 90%+ confidence | v2 |
|---|---|---|---|---|---|
| Essays | 993 | 82.2% | 82.7% | 25.6% | 76.6% |
| News | 1,000 | 47.6% | 50.5% | 0.7% | 36.5% |
| Stories | 1,000 | 41.1% | 42.4% | 2.9% | 33.4% |
| TOEFL (non-native) | 91 | 85.7% | 86.8% | 5.5% | 76.9% |

Other v2 FPRs: ETS 72.0%, Lang-8 82.3%, PELIC 70.1% (all learner English), BAWE 21.4%.

| v2, AI text | TPR | AUC | TPR at 1% FPR |
|---|---|---|---|
| Essays, GPT-3.5 | 100% | 0.951 | 58.3% |
| Essays, Claude | 98.3% | 0.691 | 6.7% |
| News, GPT-3.5 | 98.4% | 0.955 | 61.1% |
| News, Claude | 95.4% | 0.872 | 21.8% |
| Stories, GPT-3.5 | 93.4% | 0.850 | 3.0% |
| Stories, Claude | 69.1% | 0.668 | 0.1% |

The high TPR means little: the model calls most formal writing AI.

## Near duplicates

- About 76,600 groups in 464,227 rows (MinHash on 5-word shingles). One group of about 65,000 rows is
  chained together by shared source passages, so group counts are approximate.
- Direct check on 3,000 sampled test essays: 77.4% share at least half of their 8-word sequences with
  one single training essay, and 51.7% share at least 80%.

## What helps? (linear SVM, grouped split, one run each)

FPR on outside text. In rows C and C2 the tested domain was left out of training.

| Setup | In-domain accuracy | Essays | News | Stories |
|---|---|---|---|---|
| A: v2 recipe, all copies | 99.59% | 82.0% | 47.3% | 41.2% |
| B: one essay per group | 99.67% | 86.8% | 46.4% | 43.2% |
| B2: B + stop words and punctuation, 1 to 3-grams, C=1 | 99.83% | 92.4% | 25.4% | 24.0% |
| C: B + the two other outside domains | 99.46% to 99.58% | 84.8% | 14.3% | 29.6% |
| C2: C + stop words and punctuation, 1 to 2-grams, C=1 | 99.79% to 99.81% | 91.4% | 18.1% | 19.0% |

C lowered TPR on news too (GPT 81.2%, Claude 73.2%), so part of that gain is a shifted threshold.
C2 kept it (GPT 96.5%, Claude 95.0%), so that gain is real. C2 also has the best learner-English
FPRs (Lang-8 25% to 52%, ETS 32% to 47%), which are still far too high. Essays did not improve in
any setup.
