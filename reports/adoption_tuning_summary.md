# Adoption model: baseline vs tuned LightGBM

Features: all features. Settings chosen by 5-fold cross-validation on the training set (grouped by rescuer); 30 random settings tried. Validation and test were not used for choosing.

| Metric | Baseline | Tuned |
| --- | --- | --- |
| CV log loss (train folds, lower = better) | 1.3907 | 1.3771 |
| Validation QWK | 0.436 | 0.441 |
| **Test QWK** | **0.361** | **0.397** |
| Test accuracy | 0.377 | 0.376 |
| Test macro F1 | 0.293 | 0.301 |
| Test long-stay AUC | 0.794 | 0.806 |

## Settings

| Setting | Baseline | Tuned |
| --- | --- | --- |
| learning_rate | 0.02 | 0.02 |
| num_leaves | 31 | 7 |
| max_depth | -1 | -1 |
| min_child_samples | 30 | 10 |
| subsample | 0.8 | 0.7 |
| colsample_bytree | 0.8 | 0.6 |
| reg_lambda | 1.0 | 5.0 |
| reg_alpha | 0.0 | 0.1 |

## Top 5 settings by cross-validation

| Candidate | CV log loss | CV QWK |
| --- | --- | --- |
| trial 29 | 1.3771 | 0.242 |
| trial 1 | 1.3778 | 0.241 |
| trial 7 | 1.3797 | 0.236 |
| trial 9 | 1.3802 | 0.244 |
| trial 16 | 1.3805 | 0.241 |