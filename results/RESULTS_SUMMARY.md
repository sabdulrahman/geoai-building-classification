# Results summary (full run, results_full_v2)

Split: grid groups, seeds [0, 1, 2], image size 224, epochs <= 25, recipe + LS + MixUp + CutMix, GPU NVIDIA GeForce GTX 1650 Ti with Max-Q Design.

## Data

Images on disk: 7604 (Commercial 1599, High 995, Hospital 833, Industrial 993, Multi 1286, Schools 1130, Single 768). Split by location groups (grid, 1946 groups): train 6084, val 760, test 760. No group spans two splits. Near-duplicate pairs across splits: 268.

## Dedup

{'files': 10089, 'unique': 7705, 'excluded': 100, 'label_conflicts': 15, 'kept': 7604}

## Comment 2

DenseNet-201, 3 seeds, segmentation stage: RefineNet, Inria-pretrained (original):

| Configuration                      |   seeds | Test accuracy (%)   | Macro F1 (%)   | F1 Commercial   | F1 High     | F1 Hospital   | F1 Industrial   | F1 Multi    | F1 Schools   | F1 Single   | No building found (fallback to full image)   |
|:-----------------------------------|--------:|:--------------------|:---------------|:----------------|:------------|:--------------|:----------------|:------------|:-------------|:------------|:---------------------------------------------|
| (a) Classifier only                |       3 | 70.09 ± 1.15        | 71.44 ± 1.35   | 0.59 ± 0.04     | 0.81 ± 0.02 | 0.79 ± 0.01   | 0.79 ± 0.03     | 0.63 ± 0.03 | 0.63 ± 0.04  | 0.76 ± 0.04 | –                                            |
| (b) + Segmentation                 |       3 | 57.98 ± 1.57        | 59.30 ± 1.52   | 0.47 ± 0.02     | 0.65 ± 0.04 | 0.66 ± 0.01   | 0.65 ± 0.01     | 0.52 ± 0.04 | 0.50 ± 0.03  | 0.70 ± 0.01 | 27.4%                                        |
| (c) + Segmentation + TTA           |       3 | 57.15 ± 1.45        | 58.58 ± 1.71   | 0.42 ± 0.02     | 0.60 ± 0.05 | 0.71 ± 0.05   | 0.65 ± 0.02     | 0.51 ± 0.01 | 0.53 ± 0.05  | 0.68 ± 0.01 | 29.3%                                        |
| (d) + Seg + TTA + Watershed (full) |       3 | 58.64 ± 0.72        | 59.78 ± 1.17   | 0.46 ± 0.03     | 0.62 ± 0.04 | 0.73 ± 0.02   | 0.65 ± 0.02     | 0.52 ± 0.00 | 0.53 ± 0.05  | 0.68 ± 0.05 | 32.6%                                        |

## Comment 3

Under identical splits, augmentation, head and training budget (3 seeds each), Swin-T reached 73.51 ± 0.42% test accuracy versus 70.09 ± 1.15% for DenseNet-201.

| model_label                        |   seeds | Test accuracy (%)   | Macro F1 (%)   | F1 Commercial   | F1 High     | F1 Hospital   | F1 Industrial   | F1 Multi    | F1 Schools   | F1 Single   |
|:-----------------------------------|--------:|:--------------------|:---------------|:----------------|:------------|:--------------|:----------------|:------------|:-------------|:------------|
| Swin-T                             |       3 | 73.51 ± 0.42        | 74.82 ± 0.29   | 0.63 ± 0.02     | 0.81 ± 0.01 | 0.83 ± 0.01   | 0.80 ± 0.01     | 0.63 ± 0.02 | 0.73 ± 0.01  | 0.82 ± 0.02 |
| ViT-B/16 (IN-21k)                  |       3 | 72.59 ± 1.22        | 73.71 ± 1.06   | 0.63 ± 0.03     | 0.82 ± 0.01 | 0.79 ± 0.01   | 0.80 ± 0.02     | 0.64 ± 0.01 | 0.69 ± 0.02  | 0.79 ± 0.02 |
| DenseNet-201                       |       3 | 70.09 ± 1.15        | 71.44 ± 1.35   | 0.59 ± 0.04     | 0.81 ± 0.02 | 0.79 ± 0.01   | 0.79 ± 0.03     | 0.63 ± 0.03 | 0.63 ± 0.04  | 0.76 ± 0.04 |
| DINOv3 ViT-L/16 (SAT-493M, frozen) |       1 | 65.13               | 66.22          | 0.55            | 0.74        | 0.68          | 0.78            | 0.59        | 0.56         | 0.73        |

## Comment 6

Exact McNemar tests against DenseNet-201 on the shared test set:

| comparison                                         | seed     |   ref_right_other_wrong |   ref_wrong_other_right |   p_value |   p_holm |
|:---------------------------------------------------|:---------|------------------------:|------------------------:|----------:|---------:|
| DINOv3 ViT-L/16 (SAT-493M, frozen) vs DenseNet-201 | 0        |                     104 |                      64 |     0.003 |    0.008 |
| Swin-T vs DenseNet-201                             | 0        |                      56 |                      76 |     0.098 |    0.200 |
| ViT-B/16 (IN-21k) vs DenseNet-201                  | 0        |                      60 |                      74 |     0.260 |    0.260 |
| Swin-T vs DenseNet-201                             | 1        |                      56 |                      77 |     0.082 |    0.140 |
| ViT-B/16 (IN-21k) vs DenseNet-201                  | 1        |                      56 |                      78 |     0.069 |    0.140 |
| Swin-T vs DenseNet-201                             | 2        |                      52 |                      89 |     0.002 |    0.005 |
| ViT-B/16 (IN-21k) vs DenseNet-201                  | 2        |                      63 |                      84 |     0.099 |    0.099 |
| Swin-T vs DenseNet-201                             | ensemble |                      36 |                      70 |     0.001 |    0.003 |
| ViT-B/16 (IN-21k) vs DenseNet-201                  | ensemble |                      41 |                      66 |     0.020 |    0.020 |

## Comment 7

DenseNet-201, 3 seeds per recipe, mean ± SD. Selected recipe (best validation accuracy): + LS + MixUp + CutMix.

| Recipe                |   seeds | Test accuracy (%)   | Macro F1 (%)   | Train acc (%)   | Val acc (%)   | Train-val gap (pts)   |
|:----------------------|--------:|:--------------------|:---------------|:----------------|:--------------|:----------------------|
| + LS + MixUp + CutMix |       3 | 70.09 ± 1.15        | 71.44 ± 1.35   | 89.97 ± 4.86    | 66.54 ± 0.72  | 23.43 ± 4.26          |
| Baseline              |       3 | 68.86 ± 0.95        | 70.30 ± 0.94   | 94.38 ± 2.57    | 65.48 ± 0.77  | 28.90 ± 1.91          |

## Comment 9

Commercial confusion flows for Swin-T (mean counts over seeds):

| Other class   |   Commercial predicted as other (n) |   % of true Commercial |   Other predicted as Commercial (n) |
|:--------------|------------------------------------:|-----------------------:|------------------------------------:|
| Multi         |                              19.000 |                 11.900 |                              23.700 |
| Schools       |                              16.300 |                 10.200 |                              15.000 |
| High          |                              10.700 |                  6.700 |                               2.000 |
| Industrial    |                               7.700 |                  4.800 |                               5.700 |
| Single        |                               7.000 |                  4.400 |                               0.000 |
| Hospital      |                               1.000 |                  0.600 |                               7.000 |

## Comment 10

**Swin-T**

| Census region   |   Test images | Accuracy (%)   | Macro F1 (%)   |
|:----------------|--------------:|:---------------|:---------------|
| Northeast       |            69 | 67.15 ± 2.21   | 72.39 ± 1.56   |
| Midwest         |           166 | 73.69 ± 1.25   | 64.04 ± 0.43   |
| South           |           388 | 75.34 ± 0.98   | 77.94 ± 1.07   |
| West            |           135 | 71.36 ± 2.38   | 70.42 ± 1.89   |
| Territory       |             2 | 66.67 ± 28.87  | 77.78 ± 19.25  |

**DenseNet-201**

| Census region   |   Test images | Accuracy (%)   | Macro F1 (%)   |
|:----------------|--------------:|:---------------|:---------------|
| Northeast       |            69 | 66.18 ± 0.84   | 71.07 ± 0.49   |
| Midwest         |           166 | 70.48 ± 2.17   | 61.09 ± 2.41   |
| South           |           388 | 72.16 ± 0.93   | 74.01 ± 1.34   |
| West            |           135 | 66.17 ± 2.14   | 64.29 ± 2.14   |
| Territory       |             2 | 33.33 ± 28.87  | 44.44 ± 38.49  |

## Comment 14

Segmentation quality on test-split tiles (osm reference masks):

| Segmenter                                         | TTA   |   IoU |   Dice |   Precision |   Recall |   mean_image_IoU |   n_images |   target_building_IoU |   n_target |
|:--------------------------------------------------|:------|------:|-------:|------------:|---------:|-----------------:|-----------:|----------------------:|-----------:|
| RefineNet, Inria-pretrained (original, zero-shot) | False | 0.443 |  0.614 |       0.629 |    0.600 |            0.419 |        445 |                 0.159 |        445 |
| RefineNet, Inria-pretrained (original, zero-shot) | True  | 0.446 |  0.617 |       0.628 |    0.606 |            0.422 |        445 |                 0.159 |        445 |
| U-Net (trained on osm masks)                      | False | 0.505 |  0.671 |       0.650 |    0.694 |            0.481 |        445 |                 0.194 |        445 |
| U-Net (trained on osm masks)                      | True  | 0.511 |  0.676 |       0.653 |    0.701 |            0.489 |        445 |                 0.194 |        445 |
| DeepLabV3+ (trained on osm masks)                 | False | 0.501 |  0.667 |       0.609 |    0.738 |            0.479 |        445 |                 0.171 |        445 |
| DeepLabV3+ (trained on osm masks)                 | True  | 0.501 |  0.668 |       0.610 |    0.738 |            0.480 |        445 |                 0.171 |        445 |
| RefineNet (trained on osm masks)                  | False | 0.498 |  0.664 |       0.585 |    0.769 |            0.477 |        445 |                 0.130 |        445 |
| RefineNet (trained on osm masks)                  | True  | 0.498 |  0.665 |       0.585 |    0.771 |            0.478 |        445 |                 0.130 |        445 |

Downstream classification accuracy with each segmenter (full pipeline):

| Segmenter                              |   seeds | Test accuracy (%)   | Macro F1 (%)   |
|:---------------------------------------|--------:|:--------------------|:---------------|
| U-Net (trained on osm masks)           |       3 | 65.44 ± 1.90        | 66.68 ± 2.19   |
| RefineNet (trained on osm masks)       |       3 | 65.09 ± 1.22        | 66.33 ± 1.15   |
| DeepLabV3+ (trained on osm masks)      |       3 | 64.96 ± 0.50        | 66.37 ± 0.20   |
| RefineNet, Inria-pretrained (original) |       3 | 58.64 ± 0.72        | 59.78 ± 1.17   |

## Comment 15

Source crop size (pixel_per_side) is recorded for 64% of images (median 183 px); zoom level for 0%. Median effective GSD 0.36 m/pixel (IQR 0.29–0.43).

| region    |   images |   median_crop_px |   median_gsd_m |
|:----------|---------:|-----------------:|---------------:|
| Midwest   |     1633 |          200.000 |          0.351 |
| Northeast |     1203 |          162.000 |          0.337 |
| South     |     2420 |          206.000 |          0.414 |
| Territory |       36 |          300.000 |        nan     |
| Unknown   |        1 |          nan     |        nan     |
| West      |     2311 |          154.000 |          0.372 |

With zoom 18 (calibrated against OSM footprints), effective GSD for the 4869 tiles with a recorded crop size: median 0.173 m/pixel, IQR 0.099–0.298, range 0.005–2.214.

| region    |   tiles_with_gsd |   median_gsd_m |
|:----------|-----------------:|---------------:|
| Midwest   |             1021 |          0.177 |
| Northeast |              837 |          0.146 |
| South     |             1629 |          0.210 |
| Territory |               27 |          0.341 |
| Unknown   |                0 |        nan     |
| West      |             1355 |          0.149 |

Accuracy by source crop size (quartiles):

| Source crop size (px)   |   n |   acc_mean |   acc_sd |
|:------------------------|----:|-----------:|---------:|
| (15.999, 108.25]        | 128 |      0.682 |    0.030 |
| (108.25, 190.0]         | 129 |      0.705 |    0.021 |
| (190.0, 300.0]          | 127 |      0.790 |    0.025 |
| (300.0, 1800.0]         | 126 |      0.889 |    0.008 |

## Comment 16

Grad-CAM figures: figures/comment16_gradcam_best.png and figures/comment16_gradcam_densenet201.png (one correct and one incorrect test example per class).

## Not run

No results for: Comment 12 (see the messages above).