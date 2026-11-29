# Photo-quality model: EfficientNet-B0, ConvNeXt-Tiny and their combinations

All versions use the same validation and test photos. Thresholds and the stacking model are fitted on validation photos only; the stacked version's validation score is out-of-fold. TTA = test-time augmentation (each photo also scored as a mirror image, predictions averaged).

| Version | TTA | Validation macro F1 | Test macro F1 | Test mean AUC |
| --- | --- | --- | --- | --- |
| EfficientNet-B0 | no | 0.792 | 0.786 | 0.865 |
| ConvNeXt-Tiny | no | 0.847 | 0.830 | 0.931 |
| Average of both | no | 0.837 | 0.823 | 0.918 |
| Stacked (both + image measures) | no | 0.845 | 0.832 | 0.934 |
| EfficientNet-B0 | yes | 0.797 | 0.783 | 0.867 |
| ConvNeXt-Tiny | yes | 0.849 | 0.828 | 0.932 |
| Average of both | yes | 0.840 | 0.822 | 0.918 |
| Stacked (both + image measures) | yes | 0.846 | 0.836 | 0.934 |

**Chosen (best validation macro F1): ConvNeXt-Tiny + TTA.**

## Test F1 per tag (with TTA)

| Tag | EfficientNet-B0 | ConvNeXt-Tiny | Average of both | Stacked (both + image measures) |
| --- | --- | --- | --- | --- |
| Face | 0.938 | 0.955 | 0.951 | 0.956 |
| Eyes | 0.882 | 0.911 | 0.904 | 0.911 |
| Near | 0.926 | 0.950 | 0.946 | 0.950 |
| Blur | 0.371 | 0.463 | 0.466 | 0.490 |
| Occlusion | 0.740 | 0.809 | 0.789 | 0.812 |
| Human | 0.840 | 0.882 | 0.876 | 0.894 |

Stacking weights per tag: reports/photo_stacking_weights.csv.