# Retraining with Focus oversampled

Focus photos drawn 5x as often (share of what the network sees: 3.1% -> 13.6%), with an extra random rotation of up to 5 degrees.

Rule (validation only): Focus average precision must improve by at least 0.02, and 6-tag macro F1 may not drop by more than 0.005. Result: **current model kept**.

| | Current | Focus oversampled |
| --- | --- | --- |
| Validation Focus AP | 0.244 | 0.161 |
| Validation macro F1, 6 tags | 0.850 | 0.853 |
| Validation macro F1, 8 tags | 0.781 | 0.775 |
| Test Focus F1 | 0.339 | 0.256 |
| Test Focus AUC | 0.927 | 0.898 |
| Test Focus AP (chance = 0.020) | 0.327 | 0.132 |
| Test macro F1, 6 tags | 0.832 | 0.837 |
| Test macro F1, 8 tags | 0.768 | 0.758 |
| Test mean AUC, 8 tags | 0.932 | 0.929 |

## Test results per tag

| Tag | Current F1 | New F1 | Current AP | New AP |
| --- | --- | --- | --- | --- |
| Face | 0.955 | 0.960 | 0.986 | 0.987 |
| Eyes | 0.912 | 0.911 | 0.955 | 0.956 |
| Near | 0.950 | 0.950 | 0.984 | 0.986 |
| Blur | 0.493 | 0.519 | 0.506 | 0.543 |
| Occlusion | 0.803 | 0.798 | 0.858 | 0.866 |
| Human | 0.882 | 0.881 | 0.927 | 0.923 |
| Focus | 0.339 | 0.256 | 0.327 | 0.132 |
| Group | 0.809 | 0.790 | 0.901 | 0.886 |