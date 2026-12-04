# a-cv-2026-lab-4: MIL for CAMELYON-16

Slide-level metastasis classification from frozen ResNet-50 / UNI patch features.

## Layout

```
configs/            experiment configs (baselines.yaml, eda_wsi.yaml)
src/                data loading, folds, metrics, Lightning models, heads
eda/                competition EDA, WSI EDA, figures, results, REPORT.md
train_baselines.py  pooling baselines on fixed folds -> OOF/fold CSVs + submissions
data/folds.csv      fixed stratified (label x center) 5-fold split, created on first run
outputs/            per-run CSVs, summaries, submissions
```

## Running on Kaggle

Notebook inputs: the competition data and the dataset `vladimirsydor/camelyon16_features`.
The scripts find `train.csv`, `test.csv` and `features_*.h5` anywhere under `/kaggle/input`. Pass `--data-root` to override that.
Secrets: `WANDB_API_KEY`, plus `HF_TOKEN` for the WSI EDA, which needs access to the gated `MahmoodLab/UNI` model.

```bash
!git clone https://github.com/kvitoslava-yarish/a-cv-2026-lab-4.git
%cd a-cv-2026-lab-4
!pip install -q -r requirements.txt

!python -m eda.competition_eda
!python train_baselines.py --config configs/baselines.yaml
```

To run only some experiments: `--encoder uni --exp max_lr meanmax_lr`.

WSI EDA (GPU + Internet on, downloads 5 original **training** slides, ~4.5 GB):

```bash
!pip install -q -r requirements-wsi.txt
!python -m eda.wsi_eda --config configs/eda_wsi.yaml
```

Collect the results:

```bash
!zip -qr results.zip data/folds.csv eda/figures eda/results outputs/baselines outputs/submissions
```

## Outputs

- `outputs/baselines/<encoder>/<method>/fold_metrics.csv`: per seed and fold: AUC, AP, sens@spec95, balanced acc, F1, Brier, per-center AUC, time, memory
- `outputs/baselines/<encoder>/<method>/oof.csv`: OOF predictions per seed
- `outputs/baselines/summary.{csv,md}`: encoder x method table
- `outputs/submissions/<encoder>_<method>.csv`: test predictions averaged over folds and seeds
- W&B project `camelyon16-mil`: per-fold train/val loss and AUC curves, fold tables, EDA figures
