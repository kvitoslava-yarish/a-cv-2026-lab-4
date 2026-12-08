# MIL analysis (auto-generated)

## resnet50_abmil

![curves](figures/curves_resnet50_abmil.png)
![errors](figures/errors_resnet50_abmil.png)

| outcome | center | n | median_n_patches | median_entropy | median_pred |
|---|---|---|---|---|---|
| FN | Radboud | 26 | 6700.5000 | 0.7349 | 0.1996 |
| FN | Utrecht | 11 | 6569.0000 | 0.8736 | 0.0956 |
| FP | Radboud | 3 | 2963.0000 | 0.2679 | 0.6566 |
| FP | Utrecht | 2 | 10927.0000 | 0.3315 | 0.7490 |
| TN | Radboud | 97 | 4810.0000 | 0.7875 | 0.1284 |
| TN | Utrecht | 57 | 9003.0000 | 0.8863 | 0.0849 |
| TP | Radboud | 45 | 7614.0000 | 0.3933 | 0.9288 |
| TP | Utrecht | 29 | 9909.0000 | 0.2648 | 0.9573 |

Mann-Whitney p-values: FN_vs_TP_n_patches_p=0.0293, FN_vs_TP_attn_entropy_p=1.03e-15, FP_vs_TN_n_patches_p=0.794, FP_vs_TN_attn_entropy_p=4.78e-08

## resnet50_dtfd

![curves](figures/curves_resnet50_dtfd.png)
![errors](figures/errors_resnet50_dtfd.png)

| outcome | center | n | median_n_patches | median_entropy | median_pred |
|---|---|---|---|---|---|
| FN | Radboud | 32 | 6998.5000 | 0.6498 | 0.2315 |
| FN | Utrecht | 13 | 6569.0000 | 0.7870 | 0.2550 |
| FP | Radboud | 3 | 6534.0000 | 0.6183 | 0.5638 |
| FP | Utrecht | 2 | 5402.5000 | 0.6071 | 0.6145 |
| TN | Radboud | 97 | 4803.0000 | 0.6888 | 0.1319 |
| TN | Utrecht | 57 | 9007.0000 | 0.8251 | 0.1332 |
| TP | Radboud | 39 | 7480.0000 | 0.4816 | 0.9572 |
| TP | Utrecht | 27 | 9947.0000 | 0.4000 | 0.8704 |

Mann-Whitney p-values: FN_vs_TP_n_patches_p=0.013, FN_vs_TP_attn_entropy_p=2.01e-09, FP_vs_TN_n_patches_p=0.574, FP_vs_TN_attn_entropy_p=0.0388

## Attention stability, resnet50

![stability](figures/stability_resnet50.png)

## uni_abmil

![curves](figures/curves_uni_abmil.png)
![errors](figures/errors_uni_abmil.png)

| outcome | center | n | median_n_patches | median_entropy | median_pred |
|---|---|---|---|---|---|
| FN | Radboud | 4 | 6262.0000 | 0.8364 | 0.0107 |
| FP | Radboud | 1 | 4401.0000 | 0.1694 | 0.9999 |
| TN | Radboud | 99 | 4810.0000 | 0.9437 | 0.0000 |
| TN | Utrecht | 59 | 9003.0000 | 0.9482 | 0.0000 |
| TP | Radboud | 67 | 7373.0000 | 0.4357 | 1.0000 |
| TP | Utrecht | 40 | 9334.5000 | 0.5296 | 1.0000 |

Mann-Whitney p-values: FN_vs_TP_n_patches_p=0.448, FN_vs_TP_attn_entropy_p=0.0017, FP_vs_TN_n_patches_p=0.549, FP_vs_TN_attn_entropy_p=0.0126

## uni_dtfd

![curves](figures/curves_uni_dtfd.png)
![errors](figures/errors_uni_dtfd.png)

| outcome | center | n | median_n_patches | median_entropy | median_pred |
|---|---|---|---|---|---|
| FN | Radboud | 2 | 3941.5000 | 0.6979 | 0.0534 |
| FP | Radboud | 2 | 5584.5000 | 0.5088 | 0.7667 |
| TN | Radboud | 98 | 4806.5000 | 0.8742 | 0.0001 |
| TN | Utrecht | 59 | 9003.0000 | 0.9311 | 0.0001 |
| TP | Radboud | 69 | 7480.0000 | 0.4814 | 1.0000 |
| TP | Utrecht | 40 | 9334.5000 | 0.5400 | 1.0000 |

Mann-Whitney p-values: FN_vs_TP_n_patches_p=0.0737, FN_vs_TP_attn_entropy_p=0.448, FP_vs_TN_n_patches_p=0.74, FP_vs_TN_attn_entropy_p=0.000637

## Attention stability, uni

![stability](figures/stability_uni.png)

## Attention stability summary

Epoch columns compare the first snapshot with the final one; seed columns compare final attention between seeds on the same fold (top-k = top 1%, at least 10 patches).

| encoder | method | first_epoch_spearman_vs_final | first_epoch_topk_vs_final | seed_spearman | seed_topk_overlap |
|---|---|---|---|---|---|
| resnet50 | dtfd | 0.3012 | 0.0969 | 0.9797 | 0.9056 |
| uni | abmil | 0.5512 | 0.2842 | 0.8170 | 0.5586 |
| uni | dtfd | 0.5150 | 0.3076 | 0.7568 | 0.5326 |

## CV vs public leaderboard

![cv vs public](figures/cv_vs_public.png)

| submission | public_auc | auc_mean | auc_std_folds | oof_auc |
|---|---|---|---|---|
| uni_meanmax_lr | 0.9010 | 0.8718 | 0.0660 | 0.8674 |
| uni_max_lr | 0.8800 | 0.8606 | 0.0592 | 0.8607 |
| resnet50_mean_lr | 0.7380 | 0.7955 | 0.0514 | 0.7908 |
| random | 0.4430 | 0.5064 | 0.0429 | 0.5184 |

{'pearson': 0.988384100554372, 'spearman': 1.0}
