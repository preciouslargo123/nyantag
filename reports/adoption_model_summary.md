# Adoption-speed model results

Chosen on validation QWK; test metrics are reported once and never used for choosing.

| Features | Model | Prediction | Val QWK | Test QWK | Test accuracy | Test macro F1 | Long-stay AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| + description text | LightGBM | ordinal cut-offs | 0.401 | 0.314 | 0.361 | 0.246 | 0.752 |
| + description text | Random forest | ordinal cut-offs | 0.375 | 0.314 | 0.338 | 0.258 | 0.735 |
| + description text | Logistic regression | ordinal cut-offs | 0.339 | 0.262 | 0.347 | 0.272 | 0.708 |
| + description text | LightGBM | most likely class | 0.330 | 0.309 | 0.385 | 0.277 | 0.752 |
| + description text | Random forest | most likely class | 0.294 | 0.295 | 0.383 | 0.255 | 0.735 |
| + description text | Logistic regression | most likely class | 0.245 | 0.247 | 0.342 | 0.276 | 0.708 |
| + description text | Baseline (most common class) | most likely class | 0.000 | 0.000 | 0.273 | 0.086 | 0.500 |
| + description text | Baseline (most common class) | ordinal cut-offs | 0.000 | 0.000 | 0.260 | 0.083 | 0.500 |
| + photo embeddings | Random forest | ordinal cut-offs | 0.416 | 0.374 | 0.348 | 0.273 | 0.767 |
| + photo embeddings | LightGBM | ordinal cut-offs | 0.408 | 0.370 | 0.362 | 0.286 | 0.772 |
| + photo embeddings | Logistic regression | ordinal cut-offs | 0.396 | 0.371 | 0.362 | 0.309 | 0.773 |
| + photo embeddings | LightGBM | most likely class | 0.353 | 0.327 | 0.382 | 0.279 | 0.772 |
| + photo embeddings | Random forest | most likely class | 0.350 | 0.332 | 0.370 | 0.245 | 0.767 |
| + photo embeddings | Logistic regression | most likely class | 0.312 | 0.329 | 0.397 | 0.291 | 0.773 |
| + photo embeddings | Baseline (most common class) | most likely class | 0.000 | 0.000 | 0.273 | 0.086 | 0.500 |
| + photo embeddings | Baseline (most common class) | ordinal cut-offs | 0.000 | 0.000 | 0.260 | 0.083 | 0.500 |
| + photo quality tags | LightGBM | ordinal cut-offs | 0.402 | 0.340 | 0.338 | 0.284 | 0.753 |
| + photo quality tags | Random forest | ordinal cut-offs | 0.390 | 0.334 | 0.358 | 0.274 | 0.753 |
| + photo quality tags | Logistic regression | ordinal cut-offs | 0.354 | 0.293 | 0.365 | 0.298 | 0.714 |
| + photo quality tags | LightGBM | most likely class | 0.333 | 0.279 | 0.365 | 0.263 | 0.753 |
| + photo quality tags | Random forest | most likely class | 0.331 | 0.285 | 0.364 | 0.246 | 0.753 |
| + photo quality tags | Logistic regression | most likely class | 0.261 | 0.271 | 0.364 | 0.266 | 0.714 |
| + photo quality tags | Baseline (most common class) | most likely class | 0.000 | 0.000 | 0.273 | 0.086 | 0.500 |
| + photo quality tags | Baseline (most common class) | ordinal cut-offs | 0.000 | 0.000 | 0.260 | 0.083 | 0.500 |
| + rescuer activity | LightGBM | ordinal cut-offs | 0.422 | 0.358 | 0.327 | 0.267 | 0.781 |
| + rescuer activity | Random forest | ordinal cut-offs | 0.413 | 0.356 | 0.374 | 0.259 | 0.780 |
| + rescuer activity | LightGBM | most likely class | 0.365 | 0.328 | 0.384 | 0.275 | 0.781 |
| + rescuer activity | Random forest | most likely class | 0.349 | 0.295 | 0.385 | 0.258 | 0.780 |
| + rescuer activity | Logistic regression | ordinal cut-offs | 0.342 | 0.288 | 0.304 | 0.269 | 0.756 |
| + rescuer activity | Logistic regression | most likely class | 0.253 | 0.287 | 0.384 | 0.282 | 0.756 |
| + rescuer activity | Baseline (most common class) | most likely class | 0.000 | 0.000 | 0.273 | 0.086 | 0.500 |
| + rescuer activity | Baseline (most common class) | ordinal cut-offs | 0.000 | 0.000 | 0.260 | 0.083 | 0.500 |
| All features | LightGBM | ordinal cut-offs | 0.436 | 0.361 | 0.377 | 0.293 | 0.794 |
| All features | Logistic regression | ordinal cut-offs | 0.414 | 0.345 | 0.341 | 0.288 | 0.801 |
| All features | Random forest | ordinal cut-offs | 0.403 | 0.356 | 0.359 | 0.260 | 0.791 |
| All features | LightGBM | most likely class | 0.364 | 0.332 | 0.381 | 0.274 | 0.794 |
| All features | Logistic regression | most likely class | 0.339 | 0.347 | 0.396 | 0.310 | 0.801 |
| All features | Random forest | most likely class | 0.331 | 0.306 | 0.371 | 0.243 | 0.791 |
| All features | Baseline (most common class) | most likely class | 0.000 | 0.000 | 0.273 | 0.086 | 0.500 |
| All features | Baseline (most common class) | ordinal cut-offs | 0.000 | 0.000 | 0.260 | 0.083 | 0.500 |
| Listing details only | LightGBM | ordinal cut-offs | 0.415 | 0.338 | 0.379 | 0.278 | 0.743 |
| Listing details only | Random forest | ordinal cut-offs | 0.396 | 0.346 | 0.358 | 0.284 | 0.739 |
| Listing details only | LightGBM | most likely class | 0.336 | 0.282 | 0.378 | 0.278 | 0.743 |
| Listing details only | Random forest | most likely class | 0.330 | 0.317 | 0.392 | 0.275 | 0.739 |
| Listing details only | Logistic regression | ordinal cut-offs | 0.324 | 0.275 | 0.326 | 0.287 | 0.703 |
| Listing details only | Logistic regression | most likely class | 0.254 | 0.239 | 0.370 | 0.272 | 0.703 |
| Listing details only | Baseline (most common class) | most likely class | 0.000 | 0.000 | 0.273 | 0.086 | 0.500 |
| Listing details only | Baseline (most common class) | ordinal cut-offs | 0.000 | 0.000 | 0.260 | 0.083 | 0.500 |

**Chosen:** LightGBM, all features, ordinal cut-offs.
Test QWK 0.361; accuracy 0.377; long-stay AUC 0.794.

QWK = quadratic weighted kappa: 0 = no better than chance, 1 = perfect; it gives partial
credit for near misses (predicting 3 when the truth is 4 is better than predicting 0).
Long-stay AUC = how well the model ranks cats by risk of not being adopted within 100 days
(0.5 = random, 1.0 = perfect).

## Which features help? (LightGBM, best of the two prediction methods)

| Features | Val QWK | Test QWK |
| --- | --- | --- |
| Listing details only | 0.415 | 0.338 |
| + rescuer activity | 0.422 | 0.358 |
| + description text | 0.401 | 0.314 |
| + photo quality tags | 0.402 | 0.340 |
| + photo embeddings | 0.408 | 0.370 |
| All features | 0.436 | 0.361 |