# EDA and baselines report

> Status: methods are final. Numbers and findings marked **TBD** are filled in from
> `eda/results/*.md` and `outputs/baselines/summary.md` after the Kaggle run.

## 1. Data

| | slides | labels | encoders |
|---|---|---|---|
| train | 270 (159 normal, 111 metastasis) | slide-level only | ResNet-50 (layer3, avg-pool), UNI (ViT-L/16 CLS) |
| test | 129 (38 public, 91 private) | hidden | same |

Each slide is a bag of N (about 140 to 35,000) 1024-d patch features. The patches are 256 px at 20× (0.5 µm/px), resized to 224 px for the encoder. `coords / patch_size_level0` gives the patch's grid position on the slide.

## 2. Validation protocol

- Stratified 5-fold CV on the 270 training slides, stratified by `label × center` (4 strata). Slides are sorted by `slide_id` and split with `StratifiedKFold(shuffle=True, random_state=42)`. The split is saved once to `data/folds.csv` and reused by every experiment.
- Every method runs with seeds {0, 1, 2}. We report the mean ± std of the fold AUC over all folds and seeds, the std of the seed-level mean, and the AUC of the seed-averaged OOF predictions.
- Test predictions are the mean over 5 folds × 3 seeds, so no model is refit on all data and nothing is tuned on the public LB.
- Final submissions are chosen by CV. The public LB has only 38 slides, so one slide changes its AUC by up to about 0.05.

## 3. Metrics

The target metric is **slide-level ROC AUC**. We also report the following complementary metrics for every experiment, from `src/metrics.py`:

| metric | why |
|---|---|
| **AP (PR-AUC)** | Focuses on the positive class. AUC can stay high while the top-ranked slides are false positives. AP penalises that. |
| **Sensitivity @ 95% specificity** | A clinical operating point: how many metastatic slides are caught when only 5% of normal slides are flagged. AUC averages over all thresholds, including ones nobody would use. |
| **Balanced accuracy, F1 @ 0.5** | Tests whether the scores are usable as a decision without threshold tuning. Classes are 59/41. |
| **Brier score** | Calibration. Fold/seed averaging and later ensembling need comparable probabilities. AUC ignores calibration. |
| **AUC per center** (`auc_c0` Radboud, `auc_c1` Utrecht) | Detects a model that ranks slides partly by center (scanner or stain) rather than by tumour. Center is a confounder whenever tumour prevalence differs between centers. |
| **fit time, peak RAM/GPU memory** | Required for the cost comparison of methods. |

## 4. Competition data EDA

Script: `python -m eda.competition_eda`. Full tables: [`results/competition_eda.md`](results/competition_eda.md).

### 4.1 Label balance per center

Table: `results/competition_eda.md#label-balance-per-center`.

Findings: **TBD**. Check whether the tumour rate differs by center. If it does, center alone carries label signal, and the per-center AUC becomes important.

### 4.2 Bag size

![bag sizes](figures/bag_sizes.png)

What we look at:
- the distribution of `n_patches` per label × center, for train and test;
- AUC of `n_patches` alone as a label predictor, plus a Mann–Whitney test. This is a sanity check for a shortcut: a large tissue area means more chances to contain a metastasis.

Findings: **TBD**. The implications for MIL:
- with batch size 1, the gradient per slide does not depend on bag size;
- mean pooling dilutes a small tumour by a factor of about 1/N, so large bags hurt the mean-pooling baseline most;
- memory is set by the largest bags (35k × 1024).

### 4.3 Feature shift between centers

![resnet50 slide embedding](figures/slide_embedding_resnet50.png)
![uni slide embedding](figures/slide_embedding_uni.png)
![resnet50 center shift](figures/center_shift_resnet50.png)
![uni center shift](figures/center_shift_uni.png)

Checks, run for each encoder:
1. **Center probe on slides.** A linear probe (5-fold CV) predicts the center from mean-pooled slide features. It is run on normal training slides only, so tumour cannot drive it, and also on all slides.
2. **Center probe on patches.** 64 random patches per normal training slide, with GroupKFold by slide so the probe cannot memorise slides.
3. **Per-dimension Cohen's d** between centers, on normal slides.
4. **Train vs test probe** (adversarial validation). An AUC near 0.5 means the test set follows the training distribution.
5. PCA and UMAP of the slide mean features, coloured by center and by label.

Interpretation: a center AUC near 1.0 means the scanner and stain signature is linearly visible. We expect it to be higher for ResNet-50 (ImageNet colour statistics) than for UNI, which was trained on multi-site H&E.

Findings: **TBD**.

## 5. WSI EDA on original training slides

Script: `python -m eda.wsi_eda`. Full tables: [`results/wsi_eda.md`](results/wsi_eda.md).

These slides are used **for understanding only**. They come from the original CAMELYON-16 `training/` set and are never matched to competition slide IDs. Their annotations and features are never used to train or select a submitted model. The code refuses any slide name other than `normal_*` or `tumor_*`.

| slide | center | why |
|---|---|---|
| normal_042 | Radboud | normal reference |
| normal_108 | Utrecht | normal reference, other scanner |
| tumor_058 | Radboud | macro-metastasis (about 21 mm²) |
| tumor_065 | Radboud | micro-metastasis (about 0.1 mm², a few patches): the "< 1% of the slide" case |
| tumor_091 | Utrecht | medium metastasis, has an Exclusion region |

### 5.1 Preprocessing, reproduced

1. **Tissue segmentation.** A thumbnail at 1/32 of level 0 is converted to HSV. We take the saturation channel, apply a median blur (7) and an Otsu threshold (at least 15), drop near-black pixels, apply a morphological close (7×7) and remove components smaller than 200 px.
2. **Tiling.** A non-overlapping grid of `patch_size_level0 = round(256 · 0.5 / mpp0)` level-0 px, which is about 527 px at 0.243 µm/px, so each tile is 256 px at 20×. A tile is kept if at least 25% of it is tissue.
3. **Tumour labels.** The ASAP XML polygons are rasterised. The `Tumor`, `_0` and `_1` groups are filled and `Exclusion` and `_2` are cut out. A tile counts as tumour if at least 50% of it is annotated tumour and as normal if 0% is. Tiles in between are ambiguous and left out of the probes.
4. **Encoding.** Each tile is read at the closest pyramid level, resized to 224 and ImageNet-normalised.
   - ResNet-50 (ImageNet), truncated after layer3, then global average pooling, gives 1024-d.
   - UNI (`hf-hub:MahmoodLab/UNI`), CLS token, gives 1024-d.
   - Features are saved in the competition format to `eda/wsi_features/features_<enc>.h5`, with extra `tumour_frac` per tile. Later we use these to compare attention maps with the annotations.

### 5.2 Visualisations

For each slide there are two figures. The first shows the thumbnail, the tissue mask, the patch grid (tumour tiles in red) and the annotation overlay. The second shows a magnification pyramid (1.25×, 5×, 10×, 20×, 40×) around the largest tumour.

![tumor_058](figures/wsi_overview_tumor_058.png)
![tumor_058 zoom](figures/wsi_zoom_tumor_058.png)
![tumor_065](figures/wsi_overview_tumor_065.png)
![tumor_065 zoom](figures/wsi_zoom_tumor_065.png)
![tumor_091](figures/wsi_overview_tumor_091.png)
![normal_042](figures/wsi_overview_normal_042.png)
![normal_108](figures/wsi_overview_normal_108.png)

### 5.3 Which encoder separates tumour patches better?

![resnet50 patches](figures/wsi_patch_embedding_resnet50.png)
![uni patches](figures/wsi_patch_embedding_uni.png)

Measures:
- leave-one-slide-out linear-probe AUC for tumour vs normal patches, over all slides and within tumour slides only;
- cosine silhouette of the tumour label;
- leave-one-slide-out center-probe AUC on normal patches, which measures stain sensitivity;
- UMAP coloured by tumour, center and slide.

Findings: **TBD**.

## 6. Baselines

Script: `python train_baselines.py --config configs/baselines.yaml`.

| # | pooling | head | why |
|---|---|---|---|
| 1 | mean | logistic regression | Required. Shows how much averaging dilutes small tumours. |
| 2 | max | logistic regression | Required. Fits the "one tumour patch is enough" assumption. |
| 3 | mean ⊕ max | logistic regression | Combines both signals. Usually the strongest pooling baseline. |
| 4 | max | random forest | Tests whether a non-linear head helps compared with row 2. |
| 5 | none | random 0/1 | Floor. Fold AUC around 0.5, with spread that shows the CV noise level. |

Setup:
- Features are pooled from the float32 patch features and standardised on the training fold.
- Logistic regression is a Lightning `nn.Linear` with BCE, full-batch Adam (lr 1e-2, weight decay 1e-2) and 300 epochs. There is no early stopping, so the validation fold is never used for selection.
- The random forest has 500 trees, `max_features=sqrt` and is seeded.
- Each run logs per-fold train/val loss and AUC per epoch to W&B.

Results (`outputs/baselines/summary.md`): **TBD**.

### CV vs public leaderboard

| submission | CV AUC (mean ± std) | OOF AUC | public AUC |
|---|---|---|---|
| random | TBD | TBD | TBD |
| resnet50_mean_lr | TBD | TBD | TBD |
| resnet50_max_lr | TBD | TBD | TBD |
| resnet50_meanmax_lr | TBD | TBD | TBD |
| resnet50_max_rf | TBD | TBD | TBD |
| uni_mean_lr | TBD | TBD | TBD |
| uni_max_lr | TBD | TBD | TBD |
| uni_meanmax_lr | TBD | TBD | TBD |
| uni_max_rf | TBD | TBD | TBD |
