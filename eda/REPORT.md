# EDA, baselines and MIL report

> Status (2026-12-06): the competition EDA, the ResNet-50 WSI EDA and all baselines are done. Of the MIL methods (Section 8), ResNet-50 ABMIL is complete, ResNet-50 DTFD has 2 of 3 seeds, and UNI DTFD has a full-data submission (public 1.000).
> Still pending: the CV runs of UNI ABMIL and UNI DTFD, the third DTFD seed on ResNet-50, the MIL deeper analysis, the UNI part of the WSI EDA (gated Hugging Face model, 401) and public scores for 6 submissions.

## 1. Data

| | slides | labels | encoders |
|---|---|---|---|
| train | 270 (159 normal, 111 metastasis) | slide-level only | ResNet-50 (layer3, avg-pool), UNI (ViT-L/16 CLS) |
| test | 129 (38 public, 91 private) | hidden | same |

Each slide is a bag of N 1024-d patch features, with N between 136 and 34,960. Patches are 256 px at 20× (0.5 µm/px), resized to 224 px for the encoder. `coords / patch_size_level0` gives the patch's grid position on the slide.

## 2. Validation protocol

- **Repeated stratified CV.** 3 × 5-fold on the 270 training slides, stratified by `label × center` (4 strata). Slides are sorted by `slide_id`. Repeat r is split with `StratifiedKFold(shuffle=True, random_state=42 + r)`, so repeat 0 is the original single split. All three splits are saved once to [`data/folds.csv`](../data/folds.csv) (`fold_r0`–`fold_r2`) and reused by every experiment. One split alone hides how much of a result comes from that split: fold 0 of repeat 0 is the hardest fold for every baseline (0.71–0.81).
- Every fold has 54 slides: 34 Radboud and 20 Utrecht (35 and 19 in fold 4), with a tumour rate of 0.40–0.43 in both centers.
- Every method runs with seeds {0, 1, 2}. Seeds barely matter for the convex heads (seed std ≈ 0.001), so the independent units are the 15 repeat × fold splits, not the 45 runs. We report:
  - the mean CV AUC and its std over the 15 seed-averaged splits, plus the std across repeats and across seeds;
  - the AUC of the OOF predictions averaged over seeds and repeats, overall and per center. Per-center AUC is computed on the pooled OOF, because a fold holds only 20 Utrecht slides (8 tumours) and its per-center AUC ranges from 0.72 to 0.99.
- **Leave-one-center-out (LOCO).** Each method is also trained on one center and validated on the other (`loco_auc_val_c0`, `loco_auc_val_c1`). This is a stress test for the scanner and stain shift that CV cannot see (Section 4.3). It is not used to make test predictions.
- **Paired comparisons** ([`src/evaluation.py`](../src/evaluation.py), `outputs/baselines/comparison.md`). Every method is compared with the best one, and UNI with ResNet-50 for each method, on the same splits:
  - the per-split AUC difference with the Nadeau–Bengio corrected resampled t-test. The training sets of different folds overlap, so a plain t-test is overconfident;
  - a paired bootstrap over slides (positives and negatives resampled separately) of the OOF AUC difference: 95% CI and P(a > b);
  - the same bootstrap on the LOCO predictions.

  A method counts as better only if the CI excludes 0. The best method is picked on the same folds, so its "vs best" p-values are optimistic (winner's curse).
- **No selection on the validation folds.** Heads train for a fixed budget with no early stopping. MIL models must do the same, or select inside the training fold.
- Test predictions are the mean over 3 repeats × 5 folds × 3 seeds. No model is refit on all data and nothing is tuned on the public LB.
- Final submissions are chosen by CV. The public LB has only 38 slides. Resampling our OOF predictions as 38 public / 91 private slides gives a public-AUC std of about 0.06 for the same model, compared with 0.03 on private. Public and private disagree on the better of the top two baselines in about half of the draws. Section 4.3 shows a second reason: part of the test set is shifted away from the training data.

> The baseline numbers in Section 6 come from the earlier 1 × 5-fold run without LOCO. Rerunning `train_baselines.py` refreshes them.

## 3. Metrics

The target metric is **slide-level ROC AUC**. We also report the following complementary metrics for every experiment, from [`src/metrics.py`](../src/metrics.py):

| metric | why |
|---|---|
| **AP (PR-AUC)** | Focuses on the positive class. AUC can stay high while the top-ranked slides are false positives. AP penalises that. |
| **Sensitivity @ 95% specificity** | A clinical operating point: how many metastatic slides are caught when only 5% of normal slides are flagged. AUC averages over all thresholds, including ones nobody would use. |
| **Balanced accuracy, F1 @ 0.5** | Tests whether the scores are usable as a decision without threshold tuning. Classes are 59/41. |
| **Brier score** | Calibration. Fold/seed averaging and later ensembling need comparable probabilities. AUC ignores calibration. |
| **AUC per center** (`auc_c0` Radboud, `auc_c1` Utrecht) | Detects a model that ranks slides partly by center (scanner or stain) rather than by tumour. |
| **fit time, peak RAM/GPU memory** | Required for the cost comparison of methods. |

## 4. Competition data EDA

Script: `python -m eda.competition_eda`. Full tables: [`results/competition_eda.md`](results/competition_eda.md).

### 4.1 Label balance per center

| center | normal | tumour | total | tumour rate | test slides |
|---|---|---|---|---|---|
| Radboud (0) | 100 | 71 | 171 | 0.415 | 74 |
| Utrecht (1) | 59 | 40 | 99 | 0.404 | 55 |

- The tumour rate is almost the same in both centers, so center alone carries no label signal. A model cannot gain AUC by recognising the scanner.
- Utrecht's share is larger in test (43%) than in train (37%).

### 4.2 Bag size

![bag sizes](figures/bag_sizes.png)

| split | group | center | n | median | min | max |
|---|---|---|---|---|---|---|
| train | normal | Radboud | 100 | 4,807 | 136 | 20,981 |
| train | tumour | Radboud | 71 | 7,373 | 1,561 | 21,281 |
| train | normal | Utrecht | 59 | 9,003 | 1,235 | 20,760 |
| train | tumour | Utrecht | 40 | 9,335 | 3,422 | 27,011 |
| test | – | Radboud | 74 | 4,717 | 1,243 | 16,262 |
| test | – | Utrecht | 55 | 9,798 | 1,849 | 34,960 |

How well `n_patches` alone predicts the label:

| subset | AUC | Mann–Whitney p |
|---|---|---|
| all | 0.603 | 0.004 |
| Radboud | 0.669 | 0.0002 |
| Utrecht | 0.515 | 0.81 |

Findings:
- **Bag size varies over two orders of magnitude.** Utrecht slides are about 2× larger than Radboud slides. The largest bag (35k × 1024 float32 = 143 MB) is in the Utrecht test set. Batch size 1, or pad-and-mask with patch sampling, is needed.
- **Bag size is a weak, center-dependent shortcut.** Radboud tumour slides have more tissue (AUC 0.67); Utrecht ones don't. An aggregator that can see N could learn "big Radboud slide → tumour", which does not transfer. Examples are sum pooling, unnormalised attention, or anything that uses the patch count. Mean, max and softmax attention are invariant to N. Bag-size AUC (0.60) is a floor that any real model must clearly beat.
- **Mean pooling dilutes small tumours.** A micro-metastasis covers a few patches (5 of 2,551 in tumor_065, Section 5). Mean pooling gives it weight 1/N ≈ 0.002.

### 4.3 Feature shift between centers and between train and test

![resnet50 slide embedding](figures/slide_embedding_resnet50.png)
![uni slide embedding](figures/slide_embedding_uni.png)
![resnet50 center shift](figures/center_shift_resnet50.png)
![uni center shift](figures/center_shift_uni.png)

| encoder | center AUC, slides (all) | center AUC, slides (normal train) | center AUC, patches (normal train, grouped by slide) | dims with \|d\| > 0.8 | median \|d\| | train vs test AUC | train vs test, Radboud | train vs test, Utrecht |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 1.000 | 1.000 | 0.999 | 60% | 1.02 | 0.757 | 0.53 | 0.95 |
| UNI | 1.000 | 1.000 | 1.000 | 70% | 1.30 | 0.797 | 0.53 | 0.99 |

The per-center train-vs-test columns come from a check run after the Kaggle job: probe on the cached pooled features, with test slides assigned to a center by the center probe (AUC 1.0). `competition_eda.py` now computes them from the real `test.csv` centers. A rerun will refresh these numbers.

Findings:
- **The scanner is perfectly visible in both encoders.** This holds at slide and patch level, even on normal slides only. UNI is *not* less center-sensitive than ResNet-50: it shifts more dimensions and by more. Pathology pre-training does not remove the scanner signature. UMAPs of slide means and of patches split into two islands by center before anything else.
- **The tumour signal is invisible in slide-mean features.** In the PCA and UMAP of slide means, tumour and normal slides mix completely inside each center. This is the dilution problem seen directly.
- **The Utrecht test slides are shifted away from the Utrecht train slides.** The train-vs-test probe is at chance for Radboud (0.53) but near-perfect for Utrecht (0.95 for ResNet-50, 0.99 for UNI). In the UNI UMAP the Utrecht test slides form their own cluster next to the Utrecht train cluster. They are also larger (median 9.8k vs 9.0k patches, max 35k vs 27k).

Consequences:
- **CV cannot measure about 43% of the test set.** Every fold contains only train-distribution Utrecht slides, so CV AUC is an estimate for Radboud-like and train-Utrecht-like slides only. A CV-vs-LB gap is expected, more so on the 38-slide public part, whose center mix is unknown.
- **This shift is the main failure mode to target in Task 3.** Candidates:
  - per-slide feature standardisation (instance normalisation of the bag);
  - per-center or test-time feature alignment, such as mean/covariance matching (CORAL). This is allowed because it uses only unlabeled test features;
  - feature or patch dropout, so the model cannot rely on a few stain-specific dimensions.
- **Monitor the predicted scores.** Compare the distribution of predicted probabilities on Utrecht test slides with OOF Utrecht train slides. A shifted mean would mean the threshold-based metrics (balanced accuracy, F1) do not transfer, even if the ranking does.

## 5. WSI EDA on original training slides

Script: `python -m eda.wsi_eda`. Full tables: [`results/wsi_eda.md`](results/wsi_eda.md).

These slides are used **for understanding only**. They come from the original CAMELYON-16 `training/` set and are never matched to competition slide IDs. Their annotations and features are never used to train or select a submitted model. The code refuses any slide name other than `normal_*` or `tumor_*`.

| slide | center | mpp | patch_size_level0 | tiles | tumour tiles (≥ 50%) | tumour fraction | ambiguous (0–50%) | why chosen |
|---|---|---|---|---|---|---|---|---|
| normal_042 | Radboud | 0.243 | 527 | 121 | 0 | 0 | 0 | normal reference |
| normal_108 | Utrecht | 0.227 | 564 | 1,106 | 0 | 0 | 0 | normal, other scanner |
| tumor_058 | Radboud | 0.243 | 527 | 3,755 | 1,278 | 34.0% | 141 | macro-metastasis |
| tumor_065 | Radboud | 0.243 | 527 | 2,551 | 5 | 0.2% | 32 | micro-metastasis |
| tumor_091 | Utrecht | 0.226 | 566 | 2,413 | 156 | 6.5% | 78 | medium, has an Exclusion region |

### 5.1 Preprocessing, reproduced

1. **Tissue segmentation.** A thumbnail at 1/32 of level 0 is converted to HSV. We take the saturation channel, apply a median blur (7) and an Otsu threshold (at least 15), drop near-black pixels, apply a morphological close (7×7) and remove components smaller than 200 px.
2. **Tiling.** A non-overlapping grid of `patch_size_level0 = round(256 · 0.5 / mpp0)` level-0 px. That is 527 px on Radboud (0.243 µm/px) and 564–566 px on Utrecht (0.226 µm/px), so every tile is 256 px at 0.5 µm/px. A tile is kept if at least 25% of it is tissue.
3. **Tumour labels.** The ASAP XML polygons are rasterised. The `Tumor`, `_0` and `_1` groups are filled and `Exclusion` and `_2` are cut out. A tile counts as tumour if at least 50% of it is annotated tumour and as normal if 0% is. Tiles in between are ambiguous and left out of the probes.
4. **Encoding.** Each tile is read at the closest pyramid level, resized to 224 and ImageNet-normalised.
   - ResNet-50 (ImageNet), truncated after layer3, then global average pooling, gives 1024-d.
   - UNI (`hf-hub:MahmoodLab/UNI`), CLS token, gives 1024-d.
   - Features are stored in the competition format with extra `tumour_frac` per tile. Later we use them to compare attention maps with the annotations.

Observations:
- **The two centers use different pixel sizes** (0.243 vs 0.226 µm/px), so a "20×" patch covers different level-0 extents. This is one concrete source of the center signature, on top of stain.
- **Fat is excluded.** The saturation threshold drops adipose tissue (low saturation), as in normal_042, which is mostly fat around a small node: 121 tiles. That matches the smallest competition bag (136 patches). Bag size measures *lymph-node* area, not total section area.
- **Micro-metastases are tiny.** In tumor_065 only 5 of 2,551 tiles (0.2%) are tumour, plus 32 partially covered tiles. At 1.25× the lesion is a few pixels. At 20×, which is the encoding scale, it is clearly recognisable tumour cells next to lymphocytes. This is the case where mean pooling fails and max or attention pooling is necessary.

### 5.2 Visualisations

For each slide there are two figures. The first shows the thumbnail, the tissue mask, the patch grid (tumour tiles in red) and the annotation overlay. The second shows a magnification pyramid (1.25×, 5×, 10×, 20×, 40×) around the largest tumour.

![tumor_058](figures/wsi_overview_tumor_058.png)
![tumor_058 zoom](figures/wsi_zoom_tumor_058.png)
![tumor_065](figures/wsi_overview_tumor_065.png)
![tumor_065 zoom](figures/wsi_zoom_tumor_065.png)
![tumor_091](figures/wsi_overview_tumor_091.png)
![tumor_091 zoom](figures/wsi_zoom_tumor_091.png)
![normal_042](figures/wsi_overview_normal_042.png)
![normal_108](figures/wsi_overview_normal_108.png)

### 5.3 Which encoder separates tumour patches better?

![resnet50 patches](figures/wsi_patch_embedding_resnet50.png)

| encoder | patches | tumour AUC, LOSO, all slides | tumour AUC, LOSO, tumour slides | tumour silhouette | center AUC, normal patches (LOSO) | center silhouette |
|---|---|---|---|---|---|---|
| ResNet-50 | 7,166 | 0.959 | 0.970 | 0.19 | 1.000 | 0.15 |
| UNI | pending | | | | | |

LOSO is leave-one-slide-out.

Findings for ResNet-50:
- **Patch-level tumour detection works.** A linear probe separates tumour from normal patches on held-out slides (AUC 0.96).
- **The center dominates the geometry.** The UMAP splits into a Radboud island and a Utrecht island first. Tumour patches form a separate sub-cluster *inside* each island, so the tumour direction is not shared across centers. Normal patches identify their center perfectly (AUC 1.0).
- **Dilution at slide level.** Patch-level separability (0.96) is much higher than the slide-level AUC of the mean-pooling baseline (0.80, Section 6). The information is in the patches, and the aggregation loses it.

The UNI comparison is pending. It needs an `HF_TOKEN` with granted access to `MahmoodLab/UNI`.

## 6. Baselines

Script: `python train_baselines.py --config configs/baselines.yaml`. Full table: [`outputs/baselines/summary.md`](../outputs/baselines/summary.md).

| # | pooling | head | why |
|---|---|---|---|
| 1 | mean | logistic regression | Required. Shows how much averaging dilutes small tumours. |
| 2 | max | logistic regression | Required. Fits the "one tumour patch is enough" assumption. |
| 3 | mean ⊕ max | logistic regression | Combines both signals. |
| 4 | max | random forest | Tests whether a non-linear head helps compared with row 2. |
| 5 | none | random 0/1 | Floor and noise level of the CV. |

Setup:
- Features are pooled from the float32 patch features and standardised on the training fold.
- Logistic regression is a Lightning `nn.Linear` with BCE, full-batch Adam (lr 1e-2, weight decay 1e-2) and 300 epochs. There is no early stopping, so the validation fold is never used for selection.
- The random forest has 500 trees, `max_features=sqrt` and is seeded.

### Results (5 folds × 3 seeds)

| encoder | method | CV AUC | std (seeds) | OOF AUC | AP | sens@spec95 | bal. acc | F1 | Brier | AUC Radboud | AUC Utrecht | fit s/fold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UNI | mean ⊕ max LR | **0.872 ± 0.061** | 0.001 | **0.867** | **0.859** | **0.564** | 0.758 | 0.715 | **0.158** | 0.879 | 0.879 | 4.2 |
| UNI | max LR | 0.861 ± 0.055 | 0.001 | 0.861 | 0.848 | 0.535 | **0.769** | **0.726** | 0.159 | 0.858 | 0.886 | 4.0 |
| UNI | max RF | 0.831 ± 0.039 | 0.005 | 0.830 | 0.803 | 0.427 | 0.723 | 0.644 | 0.189 | 0.837 | 0.811 | 1.9 |
| UNI | mean LR | 0.810 ± 0.062 | 0.001 | 0.810 | 0.787 | 0.437 | 0.705 | 0.645 | 0.205 | 0.804 | 0.838 | 4.4 |
| ResNet-50 | mean LR | 0.796 ± 0.048 | 0.001 | 0.791 | 0.765 | 0.333 | 0.709 | 0.656 | 0.196 | 0.795 | 0.812 | 4.6 |
| ResNet-50 | max RF | 0.793 ± 0.051 | 0.008 | 0.791 | 0.762 | 0.353 | 0.683 | 0.587 | 0.194 | 0.796 | 0.805 | 1.8 |
| ResNet-50 | mean ⊕ max LR | 0.785 ± 0.062 | 0.003 | 0.789 | 0.759 | 0.365 | 0.722 | 0.676 | 0.216 | 0.785 | 0.790 | 4.2 |
| ResNet-50 | max LR | 0.781 ± 0.066 | 0.001 | 0.785 | 0.745 | 0.335 | 0.706 | 0.660 | 0.211 | 0.792 | 0.786 | 4.1 |
| – | random 0/1 | 0.506 ± 0.066 | 0.032 | 0.518 | 0.419 | 0.000 | 0.506 | 0.457 | 0.494 | 0.474 | 0.563 | 0.0 |

CV AUC is the mean ± std over the 15 fold runs. Peak process memory was ≤ 650 MB for every run, and pooling is done once and cached.

Findings:
- **The encoder matters more than the head or the pooling.** UNI beats ResNet-50 with every head, by +0.015 (mean LR) up to +0.087 (mean ⊕ max LR). The spread between the best and worst ResNet-50 baselines is only 0.015.
- **Max pooling helps only with a good encoder.**
  - With UNI, max pooling beats mean pooling by +0.05, as the MIL assumption predicts: one tumour patch decides the slide.
  - With ResNet-50, max pooling is *worse* than mean pooling. Our hypothesis, still to be checked with the attention and top-k patch analysis in Task 2: the per-dimension maxima come from patches that are extreme in the ImageNet feature space (artefacts, stain, and center-specific features, Section 5.3), not from tumour.
- **Mean ⊕ max is the best baseline with UNI (0.872)**, but its lead over max LR (+0.011) is a fifth of the fold std (0.06). The two are statistically tied.
- **A non-linear head does not help.** With 216 training slides per fold, a random forest on max-pooled UNI features loses 0.03 to logistic regression. On ResNet-50 it ties.
- **Fold variance dominates.** Fold std is 0.04–0.07, while seed std of the logistic regression is about 0.001, because the problem is convex. The random baseline's fold std (0.066) shows the measurement noise on 54-slide folds. Only differences of about 0.05 or more between methods are worth reading. Later MIL methods must therefore be compared on the same folds, with paired differences.
- **The clinical operating point is weak.** At 95% specificity even the best baseline finds only 56% of metastatic slides. The misses are most likely micro-metastases diluted by pooling. Attention-based MIL should improve this metric most.
- **No center bias within the training distribution.** Per-center AUCs are close for every method. That says nothing about the shifted Utrecht test slides (Section 4.3).
- **All baselines beat the bag-size shortcut** (AUC 0.60) clearly.

### CV vs public leaderboard

All submissions, baselines and MIL ([`outputs/public_scores.csv`](../outputs/public_scores.csv)):

| submission | CV AUC | OOF AUC | public AUC |
|---|---|---|---|
| uni_dtfd_full (Section 8; all 270 slides, 1 seed, no CV of its own) | pending (UNI DTFD CV) | – | 1.000 |
| uni_abmil_prelim (Section 7) | 0.996 ± 0.006 | 0.998 | 1.000 |
| resnet50_dtfd (Section 8, 2 of 3 seeds, no submission yet) | 0.900 ± 0.026 | – | – |
| resnet50_abmil (Section 8) | 0.873 ± 0.031 | 0.870 | TBD |
| uni_meanmax_lr | 0.872 ± 0.061 | 0.867 | 0.901 |
| uni_max_lr | 0.861 ± 0.055 | 0.861 | 0.880 |
| uni_max_rf | 0.831 ± 0.039 | 0.830 | TBD |
| uni_mean_lr | 0.810 ± 0.062 | 0.810 | TBD |
| resnet50_mean_lr | 0.796 ± 0.048 | 0.791 | 0.738 |
| resnet50_max_rf | 0.793 ± 0.051 | 0.791 | TBD |
| resnet50_meanmax_lr | 0.785 ± 0.062 | 0.789 | TBD |
| resnet50_max_lr | 0.781 ± 0.066 | 0.785 | TBD |
| random | 0.506 ± 0.066 | 0.518 | 0.443 |

Over the 5 submissions with both scores, the public AUC keeps the CV ranking exactly (Spearman 1.0, Pearson 0.99).
- The UNI models score 0.004–0.03 *above* CV on public; ResNet-50 mean LR scores 0.06 *below*; random scores 0.44.
- **The public set is saturated.** Two different UNI MIL models (ABMIL, DTFD) both rank all 38 public slides perfectly, so public AUC can no longer tell the strong models apart. Only CV and the 91 private slides can.

All differences are within the ±0.05 noise of a 38-slide public set. The ResNet-50 drop fits its higher sensitivity to the shifted Utrecht test slides, but 4 points cannot show it.


## 7. Preliminary ABMIL run (earlier implementation)

Before `train_mil.py` above was merged, a separate gated-ABMIL implementation was run once on Kaggle (Tesla T4). Its code is in commit `b89d2e0` and was replaced by `train_mil.py`, so these numbers are **not reproducible from the current code**. They are kept as a reference until `train_mil.py` is run.

Setup: gated ABMIL (hidden 256, attention 128, dropout 0.25), at most 8,192 random patches per training bag, training-fold feature standardisation, AdamW (lr 2e-4), cosine schedule, 40 epochs, 1 × 5-fold CV × 3 seeds.

| encoder | CV AUC | OOF AUC | AP | sens@spec95 | public AUC |
|---|---|---|---|---|---|
| UNI | 0.996 ± 0.006 | 0.998 | 0.995 | 0.991 | 1.000 |
| ResNet-50 | 0.902 ± 0.061 | 0.904 | 0.913 | 0.792 | – |

- Attention pooling beat every pooling baseline on both encoders in all 5 folds: +0.124 over the best UNI baseline (paired bootstrap CI [+0.09, +0.17]). Sensitivity at 95% specificity rose from 0.56 to 0.99.
- UNI ABMIL made 3 OOF errors out of 270 slides (slide_1687 FP; slide_3471, slide_6278 FN); ResNet-50 ABMIL made 31.
- With UNI, CV is close to its ceiling: choosing among strong MIL methods needs the 3 × 5 protocol and LOCO.

## 8. MIL methods (`train_mil.py`)

Script: `python train_mil.py --encoder <enc> --exp <method>` ([`configs/mil.yaml`](../configs/mil.yaml)). Models: [`src/models/mil.py`](../src/models/mil.py); Lightning module: [`src/mil_module.py`](../src/mil_module.py).

### 8.1 Methods

Each slide is a bag $H = \{h_1, \dots, h_N\}$ of 1024-d patch features. Both models first embed every patch, $\tilde h_k = \mathrm{ReLU}(W_e h_k)$ (1024 → 512, dropout 0.25).

**Gated ABMIL** (Ilse et al., 2018). Attention pooling with a gate:

$$a_k = \frac{\exp\{w^\top(\tanh(V\tilde h_k) \odot \sigma(U\tilde h_k))\}}{\sum_j \exp\{w^\top(\tanh(V\tilde h_j) \odot \sigma(U\tilde h_j))\}}, \qquad z = \sum_k a_k \tilde h_k, \qquad \hat y = \sigma(c^\top z)$$

- $V, U \in \mathbb{R}^{128 \times 512}$. The sigmoid gate lets the model switch off dimensions where $\tanh$ saturates.
- It fixes the dilution of mean pooling: a few tumour patches can take most of the weight.
- Why: the standard attention MIL, and the reference point for the other methods.

**DTFD-MIL** (Zhang et al., CVPR 2022). Double-tier feature distillation with pseudo-bags:

1. The N patches are split at random into $M = 4$ pseudo-bags, each with the slide label. A new split is drawn every step, which acts as augmentation.
2. Tier 1: a gated ABMIL on each pseudo-bag gives $z_m$ and a 2-class prediction, with loss $\mathcal{L}_1 = \frac{1}{M}\sum_m \mathrm{BCE}(\hat y_m, y)$.
3. Instance probabilities by Grad-CAM on the tier-1 classifier $W$ (Appendix 2, Exercise 2): $p_k = \mathrm{softmax}_c\big(a_k W_c^\top \tilde h_k\big)\big|_{c=1}$.
4. Distillation, **MaxMinS**: from each pseudo-bag keep the patch with the highest and the one with the lowest $p_k$, i.e. the strongest tumour evidence and a normal reference from the same slide.
5. Tier 2: a gated ABMIL over the $2M = 8$ distilled patches predicts the slide, with loss $\mathcal{L}_2$. The training loss is $\mathcal{L}_1 + \mathcal{L}_2$.
6. Inference averages the slide logit over 5 fixed random splits, so predictions are deterministic.

- Why: pseudo-bags multiply the 216 training bags per fold, which matters on a small dataset, and MaxMinS keeps the "one tumour patch is enough" signal that made max pooling work with UNI (Section 6).
- Choices fixed before running: MaxMinS and $M = 4$. A tumour slide such as tumor_065 (5 tumour tiles out of 2,551, Section 5) leaves most pseudo-bags without any tumour but with a tumour label; a small $M$ keeps that label noise low.
- Ablations in the config (UNI only): `dtfd_afs` (tier 2 gets the pooled $z_m$ instead of patches) and `dtfd_m8` ($M = 8$).

### 8.2 Setup

- Same folds (`fold_r0`, the original split), seeds {0, 1, 2} and training budget for every (encoder, method): 50 epochs, batch size 1 (one bag per step), Adam (lr 1e-4, weight decay 1e-4), cosine schedule, gradient clipping 5, **no early stopping**. The validation fold is never used for selection.
- All patches of a bag are used; features are float16 in memory and float32 in the model.
- Logged per fold: train/val slide BCE and AUC per epoch, validation attention entropy per epoch (W&B and `logs/seed*_fold*/version_0/metrics.csv`), attention and instance probabilities of the validation slides at epochs 1, 5, 10, 20, 30, 40, 50 (for attention stability), checkpoints, OOF predictions with attention entropy, time and peak memory.

### 8.3 Results so far (1 × 5-fold CV)

| encoder | method | seeds | CV AUC | std (seeds) | OOF AUC | AP | sens@spec95 | bal. acc | F1 | Brier | AUC Radboud | AUC Utrecht | min/fold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | DTFD (MaxMinS, M=4) | 2 of 3 | **0.900 ± 0.026** | 0.001 | 0.890* | **0.898** | 0.652 | 0.778 | 0.710 | 0.129 | 0.883* | 0.903* | 28 |
| ResNet-50 | gated ABMIL | 3 | 0.873 ± 0.031 | 0.001 | 0.870 | 0.883 | **0.657** | **0.823** | **0.784** | **0.124** | 0.861 | 0.889 | 25 |
| ResNet-50 | best baseline (mean LR) | 3 | 0.796 ± 0.048 | 0.001 | 0.791 | 0.765 | 0.333 | 0.709 | 0.656 | 0.196 | 0.795 | 0.812 | 0.1 |
| UNI | DTFD, all 270 slides (`--full`) | 1 | – | – | – | – | – | – | – | – | – | – | 76 (CPU) |
| UNI | gated ABMIL, DTFD (CV) | | pending | | | | | | | | | | |

CV AUC is mean ± std over the 5 seed-averaged folds. ResNet-50 DTFD comes from the W&B fold tables of seeds 0 and 1; the third seed was stopped by the 12-hour Kaggle limit and is being rerun. \*Mean of the two per-seed OOF values, not the OOF of the seed-averaged predictions. Public AUC of the UNI DTFD full-data model: **1.000**.

Findings:
- **Attention MIL beats every pooling baseline on ResNet-50.** ABMIL gains +0.077 CV AUC over the best ResNet-50 baseline and wins all 5 folds (corrected t-test p = 0.023; paired bootstrap over slides of the OOF difference: +0.080, 95% CI [+0.019, +0.141]). Sensitivity at 95% specificity doubles, 0.33 → 0.66, the clinical operating point that pooling handled worst.
- **ResNet-50 ABMIL reaches the best UNI baseline.** 0.873 vs 0.872 for UNI mean ⊕ max LR. With a good aggregator, the generic encoder catches up with the pathology encoder used with pooling. The encoder-vs-aggregator question needs the UNI MIL runs.
- **DTFD beats ABMIL on ResNet-50** by +0.027 CV AUC (seeds 0 and 1, same folds), winning 3 of 5 folds. That is about the size of the fold std (0.026–0.031), so it is not yet a reliable difference.
- **Seeds matter little, folds a lot**, as for the baselines: seed std 0.001, fold std 0.03.
- **The earlier ABMIL implementation (Section 7) scored higher on ResNet-50** (0.902 vs 0.873). It differs in training-fold feature standardisation, random subsets of 8,192 patches per step, lr 2e-4, hidden size 256 and 40 epochs. Standardisation and patch subsets are candidates for the Task 3 modification, each ablated separately.

### 8.4 Cost

- The first Kaggle run (Tesla T4) took 25 min per ABMIL fold and 28 min per DTFD fold; peak process memory 8.9 GB (all bags of one encoder in RAM as float16), peak GPU memory 0.5 GB.
- W&B system metrics showed the GPU idle about 98% of the time while one CPU core was at 100%: the run was bound by copying every bag from RAM to the GPU at each step, not by the model. All bags now go to GPU memory once (~6 GB per encoder); the earlier ABMIL implementation with the same approach needed about 43 s per fold.
- The UNI DTFD full-data model was trained on CPU (no GPU attached): 76 min for one fit.
