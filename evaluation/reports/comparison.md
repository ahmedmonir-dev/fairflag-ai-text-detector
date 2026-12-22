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
