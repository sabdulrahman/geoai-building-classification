| Segmenter                              |   seeds | Test accuracy (%)   | Macro F1 (%)   |
|:---------------------------------------|--------:|:--------------------|:---------------|
| U-Net (trained on osm masks)           |       3 | 65.44 ± 1.90        | 66.68 ± 2.19   |
| RefineNet (trained on osm masks)       |       3 | 65.09 ± 1.22        | 66.33 ± 1.15   |
| DeepLabV3+ (trained on osm masks)      |       3 | 64.96 ± 0.50        | 66.37 ± 0.20   |
| RefineNet, Inria-pretrained (original) |       3 | 58.64 ± 0.72        | 59.78 ± 1.17   |