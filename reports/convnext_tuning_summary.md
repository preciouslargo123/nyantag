# ConvNeXt-Tiny: baseline (step 9) vs tuned

Same photo splits; settings chosen on validation only.

| | Baseline | Tuned |
| --- | --- | --- |
| Validation macro F1 | 0.832 | 0.847 |
| Test macro F1 | 0.831 | 0.830 |
| Test mean AUC | 0.922 | 0.931 |

## Settings

| Setting | Baseline | Tuned |
| --- | --- | --- |
| lr_full | 0.0001 | 3e-05 |
| weight_decay | 0.01 | 0.01 |
| head_epochs | 3 | 2 |
| drop_path_rate | 0.0 | 0.2 |

## Test F1 per tag

| Tag | Baseline | Tuned |
| --- | --- | --- |
| Face | 0.955 | 0.955 |
| Eyes | 0.903 | 0.912 |
| Near | 0.950 | 0.949 |
| Blur | 0.533 | 0.487 |
| Occlusion | 0.798 | 0.798 |
| Human | 0.849 | 0.880 |

Trials: 4 (see convnext_tuning_trials.csv). Active ConvNeXt: **tuned**.