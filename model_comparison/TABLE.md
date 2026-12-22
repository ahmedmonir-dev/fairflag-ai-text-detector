| Model | inside_human_flagged | inside_ai_caught | inside_not_sure | outside_human_flagged_mean | outside_human_flagged_worst | outside_worst_domain | outside_ai_caught | outside_not_sure_human | outside_not_sure_ai | outside_auc | outside_tpr_at_1fpr | size MB | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_wc | 0.0% | 98.6% | 1.0% | 26.0% | 85.9% | essays | 79.2% | 59.5% | 20.1% | 0.900 | 52.0% | 3.6 | 4.27 / 7.47 |
| served_v2 | 0.0% | 98.7% | 1.0% | 33.9% | 58.8% | essays | 72.5% | 47.0% | 26.1% | 0.831 | 25.2% | 1.6 | 1.9 / 2.59 |
| svm_recipe | 0.0% | 98.7% | 0.9% | 45.8% | 74.9% | essays | 84.1% | 20.9% | 11.2% | 0.835 | 26.4% | 1.0 | 4.5 / 5.1 |

Mean outside AUC against svm_recipe, paired bootstrap 95% interval:

- linear_wc: +0.065 (+0.060 to +0.071)
- served_v2: -0.004 (-0.008 to -0.000)

Each cell: said AI / said human / not sure

| Domain | Truth | n | linear_wc | served_v2 | svm_recipe |
|---|---|---|---|---|---|
| student essays | human | 3636 | 0.0% / 99.4% / 0.6% | 0.0% / 99.3% / 0.7% | 0.0% / 99.1% / 0.9% |
| student essays | AI | 4025 | 98.6% / 0.1% / 1.3% (AUC 1.000) | 98.7% / 0.0% / 1.3% (AUC 1.000) | 98.7% / 0.4% / 0.9% (AUC 1.000) |
| bawe (university) | human | 1444 | 20.2% / 17.1% / 62.7% | 10.8% / 65.2% / 24.0% | 15.8% / 73.3% / 10.9% |
| essays | human | 993 | 85.9% / 0.0% / 14.1% | 58.8% / 7.3% / 33.9% | 74.9% / 12.1% / 13.0% |
| essays claude | AI | 1000 | 96.9% / 0.0% / 3.1% (AUC 0.713) | 84.7% / 0.0% / 15.3% (AUC 0.691) | 96.4% / 0.3% / 3.3% (AUC 0.696) |
| essays gpt | AI | 1001 | 99.9% / 0.0% / 0.1% (AUC 0.968) | 99.3% / 0.1% / 0.6% (AUC 0.950) | 99.9% / 0.1% / 0.0% (AUC 0.944) |
| ets (non-native) | human | 996 | 19.6% / 20.1% / 60.3% | 36.3% / 9.6% / 54.0% | 47.2% / 26.8% / 26.0% |
| lang8 (non-native) | human | 768 | 23.3% / 7.7% / 69.0% | 48.2% / 4.3% / 47.5% | 69.0% / 10.9% / 20.1% |
| news | human | 1000 | 3.8% / 12.3% / 83.9% | 13.4% / 13.2% / 73.4% | 19.2% / 47.3% / 33.5% |
| news claude | AI | 1000 | 78.0% / 0.2% / 21.8% (AUC 0.956) | 69.4% / 0.3% / 30.3% (AUC 0.872) | 83.2% / 1.6% / 15.2% (AUC 0.906) |
| news gpt | AI | 1000 | 96.5% / 0.0% / 3.5% (AUC 0.994) | 90.8% / 0.1% / 9.1% (AUC 0.955) | 94.5% / 0.9% / 4.6% (AUC 0.960) |
| pelic (non-native) | human | 485 | 15.5% / 16.3% / 68.2% | 35.9% / 10.9% / 53.2% | 50.7% / 26.2% / 23.1% |
| stories | human | 1000 | 3.2% / 37.0% / 59.8% | 18.3% / 36.9% / 44.8% | 30.0% / 50.3% / 19.7% |
| stories claude | AI | 993 | 20.0% / 3.9% / 76.0% (AUC 0.792) | 23.0% / 7.2% / 69.9% (AUC 0.668) | 44.3% / 22.8% / 32.9% (AUC 0.653) |
| stories gpt | AI | 999 | 83.9% / 0.0% / 16.1% (AUC 0.981) | 68.0% / 0.6% / 31.4% (AUC 0.850) | 86.4% / 2.3% / 11.3% (AUC 0.852) |
| toefl (non-native) | human | 91 | 36.3% / 5.5% / 58.2% | 49.5% / 5.5% / 45.1% | 59.3% / 19.8% / 20.9% |
