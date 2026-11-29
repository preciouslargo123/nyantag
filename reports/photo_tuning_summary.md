# Photo model: baseline vs tuned

Both use the same train/validation/test photos. The tuned settings were chosen on validation only.

| | Baseline | Tuned |
| --- | --- | --- |
| Validation macro F1 | 0.785 | 0.792 |
| Test macro F1 | 0.774 | 0.787 |
| Test mean AUC | 0.853 | 0.865 |

## Settings

| Setting | Baseline | Tuned |
| --- | --- | --- |
| lr_full | 0.0001 | 0.0001 |
| lr_head | 0.001 | 0.001 |
| head_epochs | 2 | 3 |
| batch_size | 32 | 16 |
| weight_decay | 0.0001 | 0.01 |

## Test results per tag

| Tag | F1 baseline | F1 tuned | AUC baseline | AUC tuned |
| --- | --- | --- | --- | --- |
| Face | 0.932 | 0.935 | 0.777 | 0.779 |
| Eyes | 0.873 | 0.886 | 0.752 | 0.789 |
| Near | 0.923 | 0.927 | 0.865 | 0.878 |
| Blur | 0.391 | 0.397 | 0.843 | 0.842 |
| Occlusion | 0.724 | 0.747 | 0.919 | 0.932 |
| Human | 0.802 | 0.827 | 0.965 | 0.972 |

Trials run: 6 (see photo_tuning_trials.csv).
Active model: **tuned**.