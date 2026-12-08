# a-cv-2026-lab-4: MIL for CAMELYON-16

Slide-level metastasis classification from frozen ResNet-50 / UNI patch features.

Report with all results: [eda/REPORT.md](eda/REPORT.md).

## Layout

```
configs/            experiment configs (baselines.yaml, mil.yaml, eda_wsi.yaml)
src/                data loading, folds, metrics, results, Lightning modules
src/models/mil.py   MIL models (gated ABMIL, DTFD-MIL), registered in src/models/__init__.py
eda/                competition EDA, WSI EDA, figures, results, REPORT.md
analysis/           MIL analysis: curves, heat-maps, errors, attention stability, EDA slides, CV vs public
train_baselines.py  pooling baselines on fixed splits -> OOF/fold CSVs, comparisons, submissions
train_mil.py        MIL methods on the same splits -> OOF/fold CSVs, logs, attention, checkpoints, comparisons, submissions
data/folds.csv      fixed stratified (label x center) 3 x 5-fold split (fold_r0..fold_r2), created on first run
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

### MIL methods

Turn the GPU on (Settings → Accelerator → GPU T4) and check it before training: on CPU one DTFD fold takes about an hour.
All bags of one encoder are loaded to GPU memory once as float16 (~6 GB for 3M patches; `bags_on_gpu: false` keeps them in RAM).

```bash
!nvidia-smi
!python train_mil.py --encoder uni --exp dtfd
!python -m analysis.mil_analysis
```

Each (encoder, method) runs 3 seeds × 5 folds with the same budget (`configs/mil.yaml`: 50 epochs, Adam 1e-4, cosine schedule).
The two notebooks we used, in parallel:

| notebook | commands |
|---|---|
| A | `--encoder uni --exp dtfd` |
| B | `--encoder uni --exp abmil`, then `--encoder resnet50 --exp dtfd` |
| ablations (UNI) | `--exp dtfd_afs dtfd_m8` |

- Every fold prints `... fold=k auc=... time=...s`; the total is about 15 × that per (encoder, method).
- CSVs and the submission are written after every seed. After a timeout, rerun the same command with `--resume`: finished seeds are skipped.
- `--full` trains on all 270 training slides without CV and writes `outputs/submissions/<encoder>_<method>_full.csv`
  (e.g. `--encoder uni --exp dtfd --full --seeds 0`). It is a quick submission only; the CV run of the same config validates it.
- `--seeds 0 1` overrides the seeds from the config.
- `configs/mil.yaml` is set for screening (1 × 5-fold CV, no LOCO); for the final candidates set `n_repeats: 3` and `loco: true`.
- Run the analysis in the same session as training: it reads the attention files and checkpoints, which are not in git.
  It also uses the EDA slide features in `eda/wsi_features` if they are there,
  and `outputs/public_scores.csv` (add public AUCs by hand) for the CV-vs-public plot.

Collect the results:

```bash
!zip -qr results.zip data/folds.csv eda/figures eda/results outputs/baselines outputs/mil outputs/mil_full outputs/submissions -x "*.pt" "*.h5"
```

## Adding a MIL method

Write an `nn.Module` subclass of `MILModel` in `src/models/` whose `forward(x)` takes one bag `(n_patches, dim)` and returns
`{"logit": scalar, "attn": (n_patches,)}` (plus any extra per-patch maps). Override `loss(out, y)` if the method needs extra terms
(return a dict with `loss` and any parts to log). Register it in `MIL_MODELS` and add an experiment to `configs/mil.yaml`.
Folds, seeds, training budget, logging and all outputs are then shared.

## Outputs

- `outputs/baselines/<encoder>/<method>/fold_metrics.csv`: per seed, scheme (`cv` or `loco`), repeat and fold: AUC, AP, sens@spec95, balanced acc, F1, Brier, per-center AUC, time, memory. For `loco`, the fold is the held-out center.
- `outputs/baselines/<encoder>/<method>/oof.csv`: OOF predictions per seed, scheme and repeat
- `outputs/baselines/summary.{csv,md}`: encoder x method table
- `outputs/baselines/comparison.{csv,md}`: paired comparisons against the best method and UNI vs ResNet-50: corrected t-test over splits, paired bootstrap CI over slides for CV and LOCO
- `outputs/submissions/<encoder>_<method>.csv`: test predictions averaged over CV repeats, folds and seeds
- `outputs/mil/<encoder>/<method>/`: the same CSVs (with `scheme`/`repeat` columns), plus `oof.csv` with attention entropy and max per slide,
  `logs/seed*_fold*/version_0/metrics.csv` (train/val loss and AUC, val attention entropy per epoch),
  `attention/seed*_fold*.h5` (final attention and instance probabilities for the val slides, attention snapshots at `attn_epochs`),
  `checkpoints/seed*_fold*.pt`. Logs, attention and checkpoints are kept for CV repeat 0 only.
- `outputs/mil/summary.{csv,md}`, `comparison.{csv,md}`: encoder x method table and paired comparisons, baselines included
- `outputs/mil/analysis/`: analysis.md and figures
- `outputs/mil_full/<encoder>/<method>/`: `--full` runs (training curves, test predictions, checkpoints)
- `outputs/public_scores.csv`: public leaderboard AUC per submission
- W&B project `camelyon16-mil`: per-fold train/val loss and AUC curves, fold tables, EDA and analysis figures
