# Dataset manifest

`manifest.csv` lists the 7,604 images used in the study, one row per image.

| Column | Meaning |
|---|---|
| `image_id` | Lower-case file stem; the join key used in `results/runs/*/test_preds.csv` (`key`) |
| `filename` | Original image file name |
| `class_label` | Commercial, High-Rise, Hospital, Industrial, Multi-unit Residential, School, Single-unit Residential |
| `split` | `train` (6,084), `val` (760) or `test` (760) |
| `geo_group_id` | State + 0.05° latitude/longitude cell. All images in a group share one split |
| `state`, `region`, `city` | US state or territory, Census region, city |
| `lat`, `lon` | Building coordinates (WGS84) |
| `source_crop_px` | Side length in pixels of the source area resampled into the saved tile (recorded for 5,944 images) |
| `zoom` | Google Earth zoom level at download (recorded for 56 images; 18 is assumed elsewhere) |
| `imagery_date` | Not recorded for this collection (empty) |
| `source_collection_csv` | Collection file the record came from |

## How the list was built

10,089 collected files were hashed (MD5). Exact duplicates were merged, and the following were excluded: files in "Removed" folders and images filed under two different classes. This left 7,604 images. The split groups images by `geo_group_id` with `StratifiedGroupKFold` (10 folds, split seed 42); among 30 candidate shuffles, the one with the most even spread of states within each class was kept. Code: `src/rev_data.py` (`dedup_images`, `make_split`).

## Rebuilding the imagery

The tiles are Google Earth captures and can't be redistributed. To rebuild a comparable set, capture a tile centred on (`lat`, `lon`) at zoom 18 covering about `source_crop_px` × `source_crop_px` source pixels, and save it at 500 × 500 px under `BuildingDataset/<class>/<filename>`. Imagery dates were not recorded, so a rebuilt tile can show a newer capture than the original.

Effective ground sampling distance (metres per pixel) is approximately
`156543.03 × cos(lat) / 2^zoom × source_crop_px / 500`, with a median of 0.17 m/px (IQR 0.10–0.30).
