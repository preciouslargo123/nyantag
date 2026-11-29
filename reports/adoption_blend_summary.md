# Adoption model: merging LightGBM with other kinds of models (logistic regression, random forest, CatBoost)

All candidates: all features, the active tuned LightGBM (step 8), the same cat train, validation and test listings. Blends average the class probabilities with equal weights; ordinal cut-offs are tuned on validation for every candidate.

Rule (validation only): the best candidate replaces the current model if its validation QWK is at least 0.01 higher and its validation long-stay AUC is no more than 0.005 lower. Best on validation: **LightGBM + CatBoost + logistic regression (tuned)**. Result: **adopted**.

| Candidate | Val QWK | Val long-stay AUC | Test QWK | Test accuracy | Test macro F1 | Test long-stay AUC |
| --- | --- | --- | --- | --- | --- | --- |
| current (tuned LightGBM) | 0.441 | 0.810 | 0.397 | 0.376 | 0.301 | 0.806 |
| LightGBM + logistic regression | 0.443 | 0.811 | 0.403 | 0.362 | 0.290 | 0.820 |
| LightGBM + random forest | 0.439 | 0.805 | 0.397 | 0.369 | 0.296 | 0.803 |
| LightGBM + logistic regression + random forest | 0.446 | 0.812 | 0.406 | 0.362 | 0.295 | 0.821 |
| LightGBM + CatBoost | 0.449 | 0.810 | 0.412 | 0.364 | 0.295 | 0.811 |
| LightGBM + CatBoost + logistic regression | 0.453 | 0.814 | 0.406 | 0.368 | 0.303 | 0.823 |
| LightGBM + logistic regression (tuned) | 0.450 | 0.812 | 0.402 | 0.366 | 0.293 | 0.817 |
| LightGBM + CatBoost (tuned) | 0.453 | 0.810 | 0.398 | 0.375 | 0.305 | 0.809 |
| LightGBM + CatBoost + logistic regression (tuned) | 0.459 | 0.813 | 0.400 | 0.362 | 0.296 | 0.818 |

## Each partner on its own: untuned vs tuned (report only)

| Model | Val QWK | Val long-stay AUC | Test QWK | Test long-stay AUC |
| --- | --- | --- | --- | --- |
| Logistic regression (untuned) | 0.414 | 0.782 | 0.345 | 0.801 |
| Logistic regression (tuned) | 0.408 | 0.779 | 0.356 | 0.795 |
| CatBoost (untuned) | 0.451 | 0.806 | 0.404 | 0.814 |
| CatBoost (tuned) | 0.451 | 0.806 | 0.390 | 0.811 |

## Tuning the partners (5-fold cross-validation on training cats, grouped by rescuer)

| Model | Settings | Untuned? | CV log loss |
| --- | --- | --- | --- |
| CatBoost | learning_rate=0.03, depth=4, l2_leaf_reg=1, random_strength=0.5, bagging_temperature=0 |  | 1.3645 |
| CatBoost | learning_rate=0.05, depth=6, l2_leaf_reg=5, random_strength=0.5, bagging_temperature=0 |  | 1.3665 |
| CatBoost | learning_rate=0.03, depth=6, l2_leaf_reg=3, random_strength=1, bagging_temperature=1 | yes | 1.3672 |
| CatBoost | learning_rate=0.05, depth=4, l2_leaf_reg=1, random_strength=1, bagging_temperature=0 |  | 1.3678 |
| CatBoost | learning_rate=0.03, depth=5, l2_leaf_reg=3, random_strength=2, bagging_temperature=0 |  | 1.3682 |
| CatBoost | learning_rate=0.05, depth=6, l2_leaf_reg=5, random_strength=0.5, bagging_temperature=1 |  | 1.3687 |
| CatBoost | learning_rate=0.08, depth=4, l2_leaf_reg=1, random_strength=2, bagging_temperature=0.5 |  | 1.3703 |
| CatBoost | learning_rate=0.08, depth=8, l2_leaf_reg=10, random_strength=0.5, bagging_temperature=0.5 |  | 1.3767 |
| CatBoost | learning_rate=0.08, depth=6, l2_leaf_reg=1, random_strength=0.5, bagging_temperature=1 |  | 1.3774 |
| CatBoost | learning_rate=0.08, depth=8, l2_leaf_reg=1, random_strength=2, bagging_temperature=0.5 |  | 1.3784 |
| CatBoost | learning_rate=0.08, depth=8, l2_leaf_reg=1, random_strength=2, bagging_temperature=0 |  | 1.3789 |
| logistic regression | C=0.003 |  | 1.4094 |
| logistic regression | C=0.01 |  | 1.4136 |
| logistic regression | C=0.001 |  | 1.4157 |
| logistic regression | C=0.03 |  | 1.4225 |
| logistic regression | C=0.1 |  | 1.4341 |
| logistic regression | C=0.3 |  | 1.4433 |
| logistic regression | C=0.5 | yes | 1.4466 |
| logistic regression | C=1 |  | 1.4497 |
| logistic regression | C=3 |  | 1.4539 |