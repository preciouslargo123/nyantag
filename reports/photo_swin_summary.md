# Photo model: adding a Vision Transformer (Swin-Tiny)

Swin-Tiny was trained on the same 8 tags and photo splits, with its own settings, chosen by a random search on validation (see below). All candidates use test-time augmentation.

Rule (validation only): the best candidate replaces the current model if its 8-tag macro F1 is at least 0.005 higher and its 6-tag macro F1 is no more than 0.005 lower. Best on validation: **current**. Result: **current model kept**.

| Candidate | Val F1 (8 tags) | Val F1 (6 tags) | Test F1 (8 tags) | Test F1 (6 tags) | Test AUC (8 tags) | Test AUC (6 tags) | Test AP (8 tags) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current | 0.793 | 0.859 | 0.782 | 0.841 | 0.941 | 0.936 | 0.805 |
| Swin-Tiny alone | 0.776 | 0.847 | 0.751 | 0.818 | 0.921 | 0.913 | 0.780 |
| all three + Swin-Tiny | 0.790 | 0.860 | 0.762 | 0.831 | 0.940 | 0.935 | 0.804 |

## Test F1 per tag

| Tag | current | Swin-Tiny alone | all three + Swin-Tiny |
| --- | --- | --- | --- |
| Face | 0.957 | 0.946 | 0.956 |
| Eyes | 0.914 | 0.896 | 0.912 |
| Near | 0.956 | 0.952 | 0.958 |
| Blur | 0.541 | 0.462 | 0.475 |
| Occlusion | 0.798 | 0.772 | 0.792 |
| Human | 0.879 | 0.881 | 0.894 |
| Focus | 0.391 | 0.348 | 0.289 |
| Group | 0.819 | 0.753 | 0.818 |

## Tuning Swin-Tiny for itself (validation macro F1, 8 tags)

Baseline = borrowed ConvNeXt settings: 0.770.

| Trial | lr_full | weight_decay | head_epochs | drop_path_rate | Val macro F1 |
| --- | --- | --- | --- | --- | --- |
| borrowed | 3e-05 | 0.01 | 2 | 0.2 | 0.770 |
| 1 | 0.0001 | 0.01 | 1 | 0.3 | 0.773 |
| 2 | 5e-05 | 0.01 | 1 | 0.1 | 0.760 |
| 3 | 2e-05 | 0.01 | 1 | 0.3 | 0.772 |
| 4 | 2e-05 | 0.05 | 1 | 0.2 | 0.776 |