# Results

Everything here was produced by `notebooks/experiments.ipynb` (executed copy: `notebooks/experiments_executed.ipynb`). File names are the ones the notebook writes, so a re-run regenerates them in place.

## Runs

`runs/<model>__<recipe>__<pipeline>__s<seed>/`

- `test_preds.csv`: one row per test image, with `key` (joins to `data/manifest.csv` → `image_id`), true class `y`, prediction `pred` and class probabilities `p_*`
- `metrics.json`: accuracy, macro F1, per-class precision/recall/F1, best epoch, train/val accuracy, training time
- `history.csv`: per-epoch training curve

Pipelines: `raw` = classifier on the full tile; `refinenet_inria-seg[_tta][_ws]` = original segmenter crop (with test-time augmentation and watershed); `{unet,deeplabv3plus,refinenet}_osm-seg_tta_ws` = segmenters trained on OpenStreetMap footprints. Recipe `all` = label smoothing 0.1 + MixUp 0.2 + CutMix; `base` = none. Seed-ensemble predictions are the mean of `p_*` over seeds 0–2.

`runs_index.csv` lists all 31 runs with their headline metrics.

## Tables (`tables/`, each as .csv and .md)

| File | Contents |
|---|---|
| `table2_images_per_state_and_class` | Images per state and class |
| `table3_split_counts` | Train/val/test counts per class |
| `near_duplicates` | Perceptual-hash (dHash ≤ 3) near-duplicate pairs across splits |
| `comment3_6_architectures` | Model comparison: accuracy, macro F1, per-class F1 |
| `comment6_mcnemar` | Exact McNemar tests vs DenseNet-201, per seed and seed ensemble, Holm-corrected |
| `comment7_regularisation` | Baseline vs LS + MixUp + CutMix, train–val gap |
| `table5_classification_report_{best,densenet201}` | Per-class precision/recall/F1 (best = Swin-T) |
| `comment9_commercial_flow_{best,densenet201}` | Where Commercial images are misclassified |
| `comment10_regions_{best,densenet201}` | Accuracy and macro F1 per Census region (macro over classes present in each region) |
| `comment10_test_images_per_region_and_class` | Test images per region and class |
| `comment2_ablation` | Original segmentation pipeline ablation (segmentation, TTA, watershed) |
| `comment14_segmentation_iou` | Footprint IoU, Dice, precision, recall on 445 test tiles |
| `comment14_downstream_accuracy` | Classifier accuracy with each segmenter's crops (760 test images) |
| `comment15_accuracy_by_crop_size` | Accuracy by source crop-size quartile |
| `comment15_gsd_by_region`, `comment15_resolution_by_region` | Effective resolution by region |
| `osm_zoom_calibration` | Choice of zoom level for placing OSM footprints |

## Figures (`figures/`)

| File | Contents |
|---|---|
| `fig7_model_comparison.png` | Accuracy and macro F1 per model |
| `confusion_{best,densenet201}.png` | Confusion matrices |
| `fig9_training_curves.png`, `comment7_curves.png` | Training curves |
| `comment9_commercial_errors.png` | Examples of misclassified Commercial images |
| `comment10_regions_{best,densenet201}.png` | Regional performance |
| `comment15_resolution.png` | Distribution of effective resolution |
| `comment16_gradcam_{best,densenet201}.png` | Grad-CAM examples |

The `commentN_` prefixes refer to the reviewer comment each analysis was originally written to address.
