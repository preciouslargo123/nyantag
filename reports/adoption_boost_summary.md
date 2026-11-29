# Adoption model: cats + dogs, all photos, regression and seed averaging

All candidates: tuned LightGBM settings (step 8), all feature groups, evaluated on the same cat validation and test listings.

Rule (validation only): the best candidate replaces the current model if its validation QWK is at least 0.01 higher and its validation long-stay AUC is no more than 0.005 lower. Best on validation: **Cats + dogs, all photos | regression | 5 seeds**. Result: **current model kept**.

| Candidate | Training rows | Val QWK | Val long-stay AUC | Test QWK | Test accuracy | Test macro F1 | Test long-stay AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cats + dogs, all photos | regression | 5 seeds | 12,365 | 0.460 | 0.790 | 0.409 | 0.378 | 0.300 | 0.781 |
| Cats + dogs, all photos | regression | 1 seed | 12,365 | 0.456 | 0.788 | 0.398 | 0.374 | 0.291 | 0.779 |
| Cats, first photo | regression | 1 seed | 4,903 | 0.455 | 0.792 | 0.413 | 0.381 | 0.311 | 0.794 |
| Cats + dogs, all photos | classifier | 5 seeds | 12,365 | 0.452 | 0.816 | 0.405 | 0.377 | 0.302 | 0.805 |
| Cats + dogs, all photos | classifier | 1 seed | 12,365 | 0.450 | 0.817 | 0.395 | 0.394 | 0.316 | 0.803 |
| Cats, all photos | regression | 5 seeds | 4,903 | 0.449 | 0.796 | 0.411 | 0.364 | 0.296 | 0.790 |
| Cats, all photos | regression | 1 seed | 4,903 | 0.448 | 0.792 | 0.412 | 0.364 | 0.297 | 0.790 |
| Cats, all photos | classifier | 5 seeds | 4,903 | 0.447 | 0.810 | 0.402 | 0.355 | 0.289 | 0.808 |
| Cats, first photo | regression | 5 seeds | 4,903 | 0.446 | 0.789 | 0.421 | 0.378 | 0.304 | 0.791 |
| Cats, all photos | classifier | 1 seed | 4,903 | 0.441 | 0.810 | 0.412 | 0.355 | 0.290 | 0.810 |
| **Cats, first photo | classifier | 1 seed** (current) | 4,903 | 0.441 | 0.810 | 0.397 | 0.376 | 0.301 | 0.806 |
| Cats + dogs, first photo | regression | 1 seed | 12,365 | 0.439 | 0.777 | 0.398 | 0.373 | 0.296 | 0.784 |
| Cats, first photo | classifier | 5 seeds | 4,903 | 0.436 | 0.809 | 0.394 | 0.370 | 0.302 | 0.806 |
| Cats + dogs, first photo | regression | 5 seeds | 12,365 | 0.434 | 0.777 | 0.370 | 0.392 | 0.290 | 0.785 |
| Cats + dogs, first photo | classifier | 1 seed | 12,365 | 0.425 | 0.805 | 0.384 | 0.369 | 0.299 | 0.804 |
| Cats + dogs, first photo | classifier | 5 seeds | 12,365 | 0.424 | 0.803 | 0.411 | 0.363 | 0.299 | 0.806 |