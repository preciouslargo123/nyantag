# Photo model: higher resolution and averaging

Rule (validation only): the best candidate replaces the current model if its 8-tag macro F1 is at least 0.005 higher and its 6-tag macro F1 is no more than 0.005 lower. Best on validation: **all three**. Result: **adopted**.

| Candidate | Val F1 (8 tags) | Val F1 (6 tags) | Test F1 (8 tags) | Test F1 (6 tags) | Test AUC (8 tags) | Test AUC (6 tags) | Test AP (8 tags) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| current | 0.781 | 0.850 | 0.768 | 0.832 | 0.932 | 0.926 | 0.806 |
| high-res alone | 0.783 | 0.849 | 0.774 | 0.842 | 0.940 | 0.935 | 0.814 |
| current + high-res | 0.790 | 0.855 | 0.781 | 0.841 | 0.941 | 0.935 | 0.821 |
| current + oversampled | 0.785 | 0.856 | 0.775 | 0.841 | 0.935 | 0.930 | 0.796 |
| all three | 0.793 | 0.859 | 0.782 | 0.841 | 0.941 | 0.936 | 0.805 |

## Test F1 per tag

| Tag | current | high-res alone | current + high-res | current + oversampled | all three |
| --- | --- | --- | --- | --- | --- |
| Face | 0.955 | 0.955 | 0.953 | 0.959 | 0.957 |
| Eyes | 0.912 | 0.908 | 0.914 | 0.911 | 0.914 |
| Near | 0.950 | 0.945 | 0.954 | 0.955 | 0.956 |
| Blur | 0.493 | 0.543 | 0.532 | 0.545 | 0.541 |
| Occlusion | 0.803 | 0.815 | 0.810 | 0.802 | 0.798 |
| Human | 0.882 | 0.884 | 0.885 | 0.877 | 0.879 |
| Focus | 0.339 | 0.333 | 0.390 | 0.351 | 0.391 |
| Group | 0.809 | 0.804 | 0.808 | 0.799 | 0.819 |