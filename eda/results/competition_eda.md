# Competition data EDA

## Label balance per center

| center | normal | tumour | total | tumour_rate | test_slides |
|---|---|---|---|---|---|
| Radboud | 100 | 71 | 171 | 0.4152 | 74 |
| Utrecht | 59 | 40 | 99 | 0.4040 | 55 |

## Bag sizes

![bag sizes](../figures/bag_sizes.png)

| split | group | center_name | count | mean | median | min | max |
|---|---|---|---|---|---|---|---|
| test | test | Radboud | 74.0000 | 5674.9459 | 4716.5000 | 1243.0000 | 16262.0000 |
| test | test | Utrecht | 55.0000 | 10749.0182 | 9798.0000 | 1849.0000 | 34960.0000 |
| train | normal | Radboud | 100.0000 | 5580.1300 | 4806.5000 | 136.0000 | 20981.0000 |
| train | normal | Utrecht | 59.0000 | 9062.4407 | 9003.0000 | 1235.0000 | 20760.0000 |
| train | tumour | Radboud | 71.0000 | 7617.4225 | 7373.0000 | 1561.0000 | 21281.0000 |
| train | tumour | Utrecht | 40.0000 | 9812.0750 | 9334.5000 | 3422.0000 | 27011.0000 |

### Bag size as a predictor of the label

| subset | auc_n_patches | mannwhitney_p |
|---|---|---|
| all | 0.6026 | 0.0041 |
| Radboud | 0.6694 | 0.0002 |
| Utrecht | 0.5148 | 0.8057 |

## Feature shift between centers

| encoder | center_auc_slide_all | center_auc_slide_normal_train | train_vs_test_auc | center_auc_patch_normal_train | mean_patch_norm_radboud | mean_patch_norm_utrecht | frac_dims_abs_d_gt_0.8 | median_abs_d |
|---|---|---|---|---|---|---|---|---|
| resnet50 | 1.0000 | 1.0000 | 0.7575 | 0.9994 | 2.3077 | 2.2495 | 0.6025 | 1.0200 |
| uni | 1.0000 | 1.0000 | 0.7971 | 1.0000 | 38.6081 | 39.2681 | 0.7002 | 1.3010 |

![resnet50 slides](../figures/slide_embedding_resnet50.png)
![resnet50 shift](../figures/center_shift_resnet50.png)
![uni slides](../figures/slide_embedding_uni.png)
![uni shift](../figures/center_shift_uni.png)
