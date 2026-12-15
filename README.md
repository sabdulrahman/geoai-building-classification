# GeoAI for Cities: what is that building used for?

**Classifying building use from a single satellite image, across 48 US states and territories, with an honest look at what helps and what doesn't.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3](https://img.shields.io/badge/python-3-blue)
![PyTorch + timm](https://img.shields.io/badge/PyTorch-timm-ee4c2c)

![One correctly classified test image per class](docs/class_examples.png)

City planners, emergency managers and infrastructure researchers need to know not just *where* buildings are, but *what they are used for*: a hospital, a school, a warehouse, an apartment block. Footprint maps are now easy to get; building **use** is not. It is usually missing, out of date, or locked in local records that don't line up across cities.

This repository accompanies the paper *GeoAI for Cities: Building Class Identification via Neural Network-Based Analysis of Satellite Imagery* (under review). It contains everything needed to check the paper's numbers and to build on them: the image manifest and geographic split, the training and analysis code, per-image predictions for all 31 runs, and every table and figure.

---

## The short version

| | |
|---|---|
| **Task** | Assign one of 7 use classes to the building at the centre of a satellite tile |
| **Data** | 7,604 de-duplicated Google Earth tiles from 48 US states and territories |
| **Best model** | Swin-T: **73.5% accuracy, 74.8% macro F1** on a geographically held-out test set (3 seeds) |
| **Surprise** | Cropping to the building with a segmentation model made accuracy *worse* (70.1% to 58.6%) |
| **Biggest driver** | Context. Tiles showing more surrounding area scored up to 89% accuracy; the tightest crops scored 68% |

### Four things we learned

**1. Modern transformers beat the CNN baseline, and the gap holds up statistically.**
Under identical splits, augmentation, head and training budget, Swin-T and ViT-B/16 both beat DenseNet-201. The Swin-T seed ensemble is significantly better (exact McNemar, Holm-corrected *p* = 0.003). A frozen satellite foundation model (DINOv3 ViT-L, SAT-493M) with only a linear head trailed all of them, so pretraining on satellite imagery alone did not substitute for fine-tuning.

![Model comparison](results/figures/fig7_model_comparison.png)

| Model | Test accuracy (%) | Macro F1 (%) | Seeds |
|---|---|---|---|
| **Swin-T** (IN-22k → 1k) | **73.51 ± 0.42** | **74.82 ± 0.29** | 3 |
| ViT-B/16 (IN-21k) | 72.59 ± 1.22 | 73.71 ± 1.06 | 3 |
| DenseNet-201 (IN-1k) | 70.09 ± 1.15 | 71.44 ± 1.35 | 3 |
| DINOv3 ViT-L/16 (SAT-493M, frozen) | 65.13 | 66.22 | 1 |

**2. Isolating the building throws away the evidence.**
The intuitive pipeline (segment the building, crop it, classify the crop) cost about 11 accuracy points. Training better segmenters on OpenStreetMap footprints raised footprint IoU from 0.45 to 0.51 and recovered some of the loss, but every segment-then-classify variant stayed below the plain classifier. Segmentation is still useful for *locating* buildings, just not as a pre-filter for classifying them.

| Pipeline (DenseNet-201, 3 seeds) | Test accuracy (%) |
|---|---|
| Classifier on the full tile | **70.09 ± 1.15** |
| + U-Net segmentation crop (trained on OSM) | 65.44 ± 1.90 |
| + original RefineNet crop + TTA + watershed | 58.64 ± 0.72 |

**3. Context beats resolution.**
Tiles cut from a larger source area (coarser per-pixel resolution, but more surroundings: parking lots, playgrounds, loading docks) were classified far more accurately.

| Source crop size (px) | 16–108 | 108–190 | 190–300 | 300–1,800 |
|---|---|---|---|---|
| Swin-T accuracy | 68.2% | 70.5% | 79.0% | **88.9%** |

**4. Errors are interpretable, and mostly about ambiguous classes.**
The two most common confusions, Commercial vs Multi-unit residential (21% of Swin-T errors) and Commercial vs School (16%), involve classes that often share flat roofs and large parking areas. Grad-CAM shows the model attending to rooftops, courtyards and surrounding layout rather than background.

![Grad-CAM examples](results/figures/comment16_gradcam_best.png)

---

## How the study was set up

```mermaid
flowchart LR
    A["10,089 collected tiles"] -->|"MD5 de-dup, drop removed and<br/>double-labelled files"| B["7,604 unique images"]
    B -->|"group by state + 0.05° cell<br/>StratifiedGroupKFold"| C["Train 6,084 / Val 760 / Test 760<br/>no location in two splits"]
    C --> D["Fine-tune 4 backbones<br/>3 seeds each"]
    C --> E["Segmentation pipelines<br/>RefineNet, U-Net, DeepLabV3+"]
    D --> F["Accuracy, macro F1, McNemar,<br/>regional and resolution analysis,<br/>Grad-CAM"]
    E --> F
```

**Classes:** Commercial (1,599), High-rise (995), Hospital (833), Industrial (993), Multi-unit residential (1,286), School (1,130), Single-unit residential (768).

**Labels.** Volunteer annotators assigned each building's class after confirming its use from web sources such as Google Search, business listings and official websites.

**A split that respects geography.** Random splits let near-identical neighbouring buildings land in both train and test, which inflates accuracy. Here, images are grouped by state and ~5 km grid cell, and no group appears in more than one split. Among 30 candidate splits, the one chosen keeps each class's test images spread across many states (no state supplies more than 39% of any class). The test set covers 48 states and territories.

**Training.** PyTorch + timm. AdamW (weight decay 0.05), 1-epoch warm-up then cosine decay, up to 25 epochs with early stopping, effective batch 32 at 224 px. Label smoothing (0.1), MixUp (0.2) and CutMix narrowed the train–validation gap from 28.9 to 23.4 points and were used for every model. All settings are in [`results/run_settings.json`](results/run_settings.json). Everything ran on a single 4 GB laptop GPU (GTX 1650 Ti), so the pipeline is reproducible on modest hardware.

**Regional performance (Swin-T).** South 75.3%, Midwest 73.7%, West 71.4%, Northeast 67.2%. See [`results/tables/comment10_regions_best.md`](results/tables/comment10_regions_best.md).

---

## Repository layout

```
├── data/
│   ├── manifest.csv          one row per image: class, split, location group, state, region, city, lat/lon, crop size
│   └── README.md             column dictionary and how to rebuild the imagery
├── src/                      the experiment code (imported by the notebook)
│   ├── rev_data.py           indexing, de-duplication, geographic split, resolution estimates
│   ├── rev_train.py          model zoo, training loop, augmentation recipes, evaluation
│   ├── rev_analysis.py       tables, McNemar tests, regional metrics, figures, Grad-CAM
│   ├── rev_osm.py            OpenStreetMap footprints as reference masks
│   └── rev_seg_orig.py       the original Inria-pretrained RefineNet segmentation pipeline
├── notebooks/
│   ├── experiments.ipynb           runs the whole study end to end
│   └── experiments_executed.ipynb  the executed run behind the paper, with outputs
├── results/
│   ├── runs/<run_id>/        test_preds.csv (per-image probabilities), metrics.json, history.csv
│   ├── runs_index.csv        one row per run
│   ├── tables/  figures/     everything reported in the paper
│   ├── RESULTS_SUMMARY.md    all headline numbers in one place
│   ├── run_settings.json     every hyperparameter, weight ID and seed
│   └── README.md             which file is which table or figure
├── examples/
│   └── reproduce_headline_numbers.py
├── docs/                     README images and figure provenance
├── requirements.txt          direct dependencies
└── requirements-lock.txt     exact environment used for the paper (pip freeze)
```

---

## Using this repository

### 1. Check the paper's numbers in 30 seconds (no GPU, no images)

```bash
git clone https://github.com/sabdulrahman/geoai-building-classification.git
cd geoai-building-classification
pip install pandas numpy scipy scikit-learn
python examples/reproduce_headline_numbers.py
```

This recomputes the model table and the seed-ensemble McNemar tests directly from the released per-image predictions.

### 2. Use the predictions in your own analysis

Each `results/runs/<run_id>/test_preds.csv` has one row per test image: the true class `y`, the prediction `pred` and the seven class probabilities `p_*`. Class codes: 0 Commercial, 1 High-rise, 2 Hospital, 3 Industrial, 4 Multi-unit, 5 School, 6 Single-unit. Join on `key` with `data/manifest.csv` to slice results by state, region, city or crop size.

### 3. Re-run the full study

1. Create an environment: `pip install -r requirements.txt`. Install the CUDA build of PyTorch for your GPU first; [pytorch.org](https://pytorch.org/get-started/locally/) has the command. `requirements-lock.txt` pins the exact versions used.
2. Rebuild the imagery from the coordinates in `data/manifest.csv` (see [`data/README.md`](data/README.md)) and place it under `BuildingDataset/`, one folder per class.
3. Optional: to include DINOv3, accept its licence on [Hugging Face](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) and set the `HF_TOKEN` environment variable. **Never paste a token into the notebook.**
4. Open `notebooks/experiments.ipynb`, run it once with `QUICK_TEST = True` to check the setup, then set it to `False`. Finished runs are skipped, so an interrupted run can be resumed.

On a 4 GB GPU a DenseNet-201 run takes about an hour; the 31 classifier runs total roughly 40 GPU-hours, plus segmentation training.

---

## Limitations

- **Imagery is not redistributed.** Google Earth terms don't allow it. The manifest gives coordinates so the tiles can be rebuilt, but imagery dates were not recorded and the zoom level is known for only 56 images, so a rebuilt tile may differ from the original.
- **Some visual near-duplicates remain.** The split prevents the same location from appearing in two splits, but a perceptual-hash check still finds 268 visually similar val/test–train pairs taken at different locations (listed in `results/tables/near_duplicates.csv`).
- **Reference footprints are OpenStreetMap polygons**, not manually verified masks, so segmentation IoU is a relative comparison, not an absolute score.
- **US only.** Building form and land-use conventions differ elsewhere; expect a drop in accuracy outside the US without fine-tuning.
- **Trained weights (~1.8 GB) are not included.** They are available from the authors on request.

---

## Citation

If you use this code, split or predictions, please cite the paper (citation details will be updated on publication):

```bibtex
@unpublished{uddin_geoai_cities,
  title  = {GeoAI for Cities: Building Class Identification via Neural Network-Based Analysis of Satellite Imagery},
  author = {Uddin, Mohammed Sohaib and Ambati, Madhu Goutham Reddy and Shaikh, Abdul Rahman and Hughes, M. Courtney and Vaezi, Mahdi},
  note   = {Manuscript under review, ASCE Journal of Urban Planning and Development},
  year   = {2026}
}
```

## License and attribution

Code and released data (manifest, predictions, tables) are under the [MIT License](LICENSE). Satellite imagery in the figures is © Google; it is shown for research illustration only and is not covered by this licence. Pretrained weights come from [timm](https://github.com/huggingface/pytorch-image-models) and [Meta DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) under their own licences. Building footprints © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL).

**Contact:** Abdul Rahman Shaikh, Northern Illinois University. Please open an issue for questions or problems.
