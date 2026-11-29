# Final adoption model

Model: **LightGBM + CatBoost + logistic regression, universal features (average of class probabilities)**, universal features. Validation QWK 0.448.

| Test metric | Value |
| --- | --- |
| QWK | 0.395 |
| Accuracy (5 classes) | 0.373 |
| Macro F1 | 0.284 |
| Long-stay AUC | 0.815 |

## Risk bands (what the app shows)

Bands are set on the validation cats: high risk = top 20% by long-stay risk, medium = next 40%, low = the rest. Checked on the test cats:

| Band | Test cats | Not adopted within 100 days | Adopted within 30 days |
| --- | --- | --- | --- |
| Low risk | 404 | 6.2% | 70.0% |
| Medium risk | 393 | 30.0% | 52.7% |
| High risk | 182 | 61.5% | 25.8% |

Overall long-stay rate: 26.0%. Cats flagged high risk were **2.4x** as likely as average to wait over 100 days (61.5% vs 26.0%); low-risk cats 6.2%. The high-risk band caught **44%** of all long-stay cats.