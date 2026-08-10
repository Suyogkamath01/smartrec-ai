# Baseline comparison

This table is generated from executed demo-data experiments. It is not a claim about full MovieLens performance; full-data training and evaluation are separate resource-intensive runs.

| model                |   k |   evaluated_users |   precision |      recall |        map |        mrr |       ndcg |   hit_rate |   coverage |   novelty |   long_tail_exposure |   ndcg_ci_low |   ndcg_ci_high |   latency_p50_ms |   latency_p95_ms |
|:---------------------|----:|------------------:|------------:|------------:|-----------:|-----------:|-----------:|-----------:|-----------:|----------:|---------------------:|--------------:|---------------:|-----------------:|-----------------:|
| user_user_cf         |  10 |               741 | 0.0681511   | 0.0731204   | 0.0383038  | 0.152044   | 0.0834988  | 0.391363   | 0.0521223  |   8.82349 |           0          |   0.0746763   |     0.0917164  |          6.5385  |          9.07025 |
| matrix_factorization |  10 |               741 | 0.0643725   | 0.0736444   | 0.0375375  | 0.164149   | 0.0830484  | 0.375169   | 0.0813046  |   9.13928 |           0          |   0.0732721   |     0.0920441  |          6.18883 |          7.80867 |
| item_item_cf         |  10 |               741 | 0.0596491   | 0.0627075   | 0.0357125  | 0.157003   | 0.0776631  | 0.373819   | 0.105025   |   9.33236 |           0.0368421  |   0.0684853   |     0.0884513  |          5.23433 |          8.22567 |
| category_popularity  |  10 |               741 | 0.0488529   | 0.0485561   | 0.0282986  | 0.132885   | 0.0624803  | 0.309042   | 0.0132647  |   8.20876 |           0          |   0.0519978   |     0.0721256  |          9.73696 |         11.2167  |
| popularity           |  10 |               741 | 0.0460189   | 0.0471703   | 0.0281235  | 0.128364   | 0.060778   | 0.287449   | 0.0129526  |   8.17787 |           0          |   0.0518375   |     0.071285   |          5.24521 |          6.65117 |
| trending             |  10 |               741 | 0.0398111   | 0.0376313   | 0.018604   | 0.0740842  | 0.0438496  | 0.248313   | 0.00842697 |   9.37489 |           0.00134953 |   0.0372866   |     0.0516809  |          5.29696 |          6.71238 |
| als                  |  10 |               741 | 0.0346829   | 0.0412617   | 0.0164146  | 0.0784247  | 0.0412629  | 0.255061   | 0.161985   |   9.95876 |           0          |   0.0354515   |     0.0479503  |          6.15221 |          7.66704 |
| bpr                  |  10 |               741 | 0.00175439  | 0.0020301   | 0.00100052 | 0.00433723 | 0.00233449 | 0.0161943  | 0.476748   |  14.1637  |           0.559919   |   0.000940852 |     0.00417853 |          6.12525 |          7.69913 |
| random               |  10 |               741 | 0.000809717 | 0.000295142 | 0.0001417  | 0.001417   | 0.00064247 | 0.00809717 | 0.00218477 |  15.4265  |           0.80108    |   0.000187007 |     0.00116064 |          4.75521 |          6.10163 |

## Interpretation policy

- Accuracy metrics are computed against future test ratings meeting the configured relevance threshold.
- Recommendations exclude every item present in the user’s training history.
- Coverage, novelty, long-tail exposure, and latency are reported alongside relevance.
- NDCG uncertainty is a bootstrap interval over evaluated users.
