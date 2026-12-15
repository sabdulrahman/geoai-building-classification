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