# WSI EDA on original CAMELYON-16 training slides (auto-generated)

## Slides

| slide | center | label | mpp | patch_size_level0 | n_tiles | n_tumour_tiles | tumour_tile_frac | n_ambiguous_tiles |
|---|---|---|---|---|---|---|---|---|
| normal_042 | Radboud | normal | 0.2431 | 527 | 121 | 0 | 0.0000 | 0 |
| normal_108 | Utrecht | normal | 0.2269 | 564 | 1106 | 0 | 0.0000 | 0 |
| tumor_058 | Radboud | tumour | 0.2431 | 527 | 3755 | 1278 | 0.3403 | 141 |
| tumor_065 | Radboud | tumour | 0.2431 | 527 | 2551 | 5 | 0.0020 | 32 |
| tumor_091 | Utrecht | tumour | 0.2263 | 566 | 2413 | 156 | 0.0646 | 78 |

## Encoder comparison on patch features

| encoder | n_patches | tumour_auc_all_slides | tumour_auc_within_tumour_slides | tumour_silhouette | center_auc_normal_patches | center_silhouette |
|---|---|---|---|---|---|---|
| resnet50 | 7166 | 0.9585 | 0.9703 | 0.1915 | 1.0000 | 0.1524 |

![normal_042](../figures/wsi_overview_normal_042.png)
![normal_042 zoom](../figures/wsi_zoom_normal_042.png)
![normal_108](../figures/wsi_overview_normal_108.png)
![normal_108 zoom](../figures/wsi_zoom_normal_108.png)
![tumor_058](../figures/wsi_overview_tumor_058.png)
![tumor_058 zoom](../figures/wsi_zoom_tumor_058.png)
![tumor_065](../figures/wsi_overview_tumor_065.png)
![tumor_065 zoom](../figures/wsi_zoom_tumor_065.png)
![tumor_091](../figures/wsi_overview_tumor_091.png)
![tumor_091 zoom](../figures/wsi_zoom_tumor_091.png)
![resnet50](../figures/wsi_patch_embedding_resnet50.png)
