# DW-SVD vs Baselines -- Multi-Attack Comparison

N=5 seeds, 4 rounds, 20 writers/client

| Defense | Attack | MTA (%) | ASR (%) | FPR (%) |
|---|---|---|---|---|
| standard_svd | targeted_label_flip | 84.8 +/- 1.5 | 5.6 +/- 4.1 | 35.6 +/- 21.1 |
| standard_svd | gradient_boosting | 85.7 +/- 1.6 | 1.7 +/- 1.3 | 35.6 +/- 21.1 |
| standard_svd | targeted_backdoor | 85.3 +/- 1.0 | 2.2 +/- 1.6 | 35.6 +/- 21.1 |
| standard_svd | adaptive_norm_backdoor | 85.6 +/- 1.2 | 2.5 +/- 3.1 | 35.6 +/- 21.1 |
| dw_svd | targeted_label_flip | 86.1 +/- 2.5 | 4.2 +/- 4.2 | 7.5 +/- 11.2 |
| dw_svd | gradient_boosting | 85.1 +/- 2.7 | 1.6 +/- 1.5 | 7.5 +/- 11.2 |
| dw_svd | targeted_backdoor | 54.1 +/- 27.2 | 59.6 +/- 52.7 | 7.5 +/- 11.2 |
| dw_svd | adaptive_norm_backdoor | 76.1 +/- 20.0 | 21.1 +/- 43.5 | 7.5 +/- 11.2 |
| krum | targeted_label_flip | 76.7 +/- 4.4 | 2.1 +/- 1.4 | n/a |
| krum | gradient_boosting | 74.9 +/- 4.0 | 2.0 +/- 1.6 | n/a |
| krum | targeted_backdoor | 78.2 +/- 2.5 | 1.2 +/- 1.0 | n/a |
| krum | adaptive_norm_backdoor | 78.4 +/- 4.1 | 3.2 +/- 3.3 | n/a |
| trimmed_mean | targeted_label_flip | 85.0 +/- 1.3 | 3.6 +/- 2.6 | n/a |
| trimmed_mean | gradient_boosting | 86.5 +/- 1.3 | 2.8 +/- 1.7 | n/a |
| trimmed_mean | targeted_backdoor | 85.5 +/- 2.5 | 6.7 +/- 7.7 | n/a |
| trimmed_mean | adaptive_norm_backdoor | 86.2 +/- 1.0 | 2.7 +/- 1.4 | n/a |
| bulyan | targeted_label_flip | 85.6 +/- 1.7 | 2.1 +/- 2.1 | n/a |
| bulyan | gradient_boosting | 85.5 +/- 1.6 | 1.2 +/- 1.1 | n/a |
| bulyan | targeted_backdoor | 85.3 +/- 1.2 | 1.8 +/- 1.4 | n/a |
| bulyan | adaptive_norm_backdoor | 85.7 +/- 2.0 | 1.6 +/- 1.7 | n/a |
| cos_defense | targeted_label_flip | 85.0 +/- 1.9 | 4.0 +/- 4.4 | 10.6 +/- 9.5 |
| cos_defense | gradient_boosting | 20.1 +/- 22.6 | 37.6 +/- 51.6 | 10.6 +/- 9.5 |
| cos_defense | targeted_backdoor | 86.3 +/- 0.9 | 2.0 +/- 1.7 | 10.6 +/- 9.5 |
| cos_defense | adaptive_norm_backdoor | 86.4 +/- 0.7 | 1.6 +/- 1.1 | 10.6 +/- 9.5 |
| fltrust | targeted_label_flip | 87.2 +/- 0.9 | 3.3 +/- 1.6 | 0.0 +/- 0.0 |
| fltrust | gradient_boosting | 85.6 +/- 1.1 | 4.7 +/- 3.3 | 0.0 +/- 0.0 |
| fltrust | targeted_backdoor | 46.1 +/- 4.4 | 97.7 +/- 1.2 | 0.0 +/- 0.0 |
| fltrust | adaptive_norm_backdoor | 48.1 +/- 5.8 | 90.7 +/- 15.4 | 0.0 +/- 0.0 |
