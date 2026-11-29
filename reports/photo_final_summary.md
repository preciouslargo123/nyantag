# Final photo model: adding the Focus and Group tags

Rule: the 8-tag model replaces the current model if its 6-tag validation macro F1 is at least the current one minus 0.005. Result: **replaced**.

| | Current model | New model (8 tags) |
| --- | --- | --- |
| Model | ConvNeXt-Tiny + TTA | ConvNeXt-Tiny + TTA |
| Validation macro F1, original 6 tags | 0.849 | 0.850 |
| Test macro F1, original 6 tags | 0.828 | 0.832 |
| Test mean AUC, original 6 tags | 0.932 | 0.926 |
| Validation macro F1, all 8 tags | - | 0.781 |
| Test macro F1, all 8 tags | - | 0.768 |
| Test mean AUC, all 8 tags | - | 0.932 |

## Test results per tag

| Tag | Positives in test | Current F1 | New F1 | New AUC |
| --- | --- | --- | --- | --- |
| Face | 1351 | 0.955 | 0.955 | 0.887 |
| Eyes | 1166 | 0.911 | 0.912 | 0.870 |
| Near | 1263 | 0.950 | 0.950 | 0.936 |
| Blur | 81 | 0.463 | 0.493 | 0.907 |
| Occlusion | 253 | 0.809 | 0.803 | 0.964 |
| Human | 230 | 0.882 | 0.882 | 0.989 |
| Focus | 30 | - | 0.339 | 0.927 |
| Group | 200 | - | 0.809 | 0.978 |