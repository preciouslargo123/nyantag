# Photo-quality model results

Test photos: 1487. Thresholds tuned per tag on the validation photos.

## Average over tags (macro)

| Version | Precision | Recall | F1 | AUC |
| --- | --- | --- | --- | --- |
| finetune | 0.74 | 0.822 | 0.774 | 0.853 |
| frozen | 0.656 | 0.729 | 0.686 | 0.788 |

## Per tag

| Version | Tag | F1 | AUC | Positives in test |
| --- | --- | --- | --- | --- |
| frozen | Face | 0.933 | 0.764 | 1351 |
| frozen | Eyes | 0.874 | 0.715 | 1166 |
| frozen | Near | 0.928 | 0.854 | 1263 |
| frozen | Blur | 0.167 | 0.654 | 81 |
| frozen | Occlusion | 0.561 | 0.855 | 253 |
| frozen | Human | 0.652 | 0.885 | 230 |
| finetune | Face | 0.932 | 0.777 | 1351 |
| finetune | Eyes | 0.873 | 0.752 | 1166 |
| finetune | Near | 0.923 | 0.865 | 1263 |
| finetune | Blur | 0.391 | 0.843 | 81 |
| finetune | Occlusion | 0.724 | 0.919 | 253 |
| finetune | Human | 0.802 | 0.965 | 230 |

Saved model: **finetune** (chosen by higher macro F1 on the validation photos).