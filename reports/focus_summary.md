# Improving the Focus tag

Focus photos: 32 in validation, 30 in test. Options were compared with repeated 5-fold cross-validation on the validation photos; a more complex option had to beat the simpler one by at least 0.01 F1. **Chosen: B1: stacker on all tag scores.**

| Option | CV F1 (validation) | CV AP (validation) | Test F1 | Test precision | Test recall | Test AUC | Test AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Current: network, 0.05-step cut-off | 0.312 ± 0.011 | 0.244 | 0.339 | 0.227 | 0.667 | 0.927 | 0.327 |
| A: network, stable cut-off | 0.311 ± 0.009 | 0.244 | 0.348 | 0.235 | 0.667 | 0.927 | 0.327 |
| B1: stacker on all tag scores | 0.359 ± 0.018 | 0.212 | 0.313 | 0.212 | 0.600 | 0.929 | 0.323 |
| B2: stacker + clutter measures | 0.311 ± 0.029 | 0.237 | 0.338 | 0.277 | 0.433 | 0.936 | 0.291 |

Chance-level average precision for Focus on test = 0.020 (its share of photos).

## Average precision per tag (test)

Average precision (PR-AUC) summarises precision and recall over all cut-offs. Random guessing scores the tag's share of photos, so 'times chance' shows how far above guessing the model is.

| Tag | Share of photos | Average precision | Times chance | AUC |
| --- | --- | --- | --- | --- |
| Face | 0.909 | 0.986 | 1.1x | 0.887 |
| Eyes | 0.784 | 0.955 | 1.2x | 0.870 |
| Near | 0.849 | 0.984 | 1.2x | 0.936 |
| Blur | 0.054 | 0.506 | 9.3x | 0.907 |
| Occlusion | 0.170 | 0.858 | 5.0x | 0.964 |
| Human | 0.155 | 0.927 | 6.0x | 0.989 |
| Focus | 0.020 | 0.327 | 16.2x | 0.927 |
| Group | 0.134 | 0.901 | 6.7x | 0.978 |