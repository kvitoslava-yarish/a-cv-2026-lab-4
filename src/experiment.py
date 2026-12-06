"""Shared experiment loop: every seed x split of one (encoder, method), written to CSVs.

Baselines and MIL models plug in through a `fit` callable:

    fit(tr, va, seed, run, split, predict_test) -> (p_va, p_te, extra)

tr and va are boolean masks over the training table and split is (scheme, repeat, fold).
p_te holds test predictions, or None when predict_test is False (LOCO splits never predict
the test set). extra is None or a dict of per-validation-slide columns added to oof.csv
(e.g. attention entropy).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

from .metrics import compute_metrics
from .results import save_outputs
from .utils import track_resources

OOF_KEYS = ["slide_id", "label", "center", "n_patches"]


def split_prefix(scheme, r, k):
    return f"{scheme}_r{r}_f{k}"


def finished_seeds(exp_dir, n_splits):
    """Seeds whose every split is already in exp_dir, so --resume can skip them."""
    try:
        fm, oof, tp = (pd.read_csv(Path(exp_dir) / f) for f in ("fold_metrics.csv", "oof.csv", "test_preds.csv"))
    except FileNotFoundError:
        return {}
    counts = fm.groupby("seed").size()
    return {s: (fm[fm.seed == s], oof[oof.seed == s], tp[tp.seed == s]) for s in counts[counts == n_splits].index}


def run_cv(fit, encoder, method, train, test, splits, cfg, out_dir, group, run_config=None, test_agg="mean", resume=False):
    y, center = train.label.values, train.center.values
    keys = [c for c in OOF_KEYS if c in train]
    n_cv = sum(scheme == "cv" for scheme, *_ in splits)
    sub_name = method if encoder == "none" else f"{encoder}_{method}"
    exp_dir, sub_path = Path(out_dir) / encoder / method, Path(out_dir).parent / "submissions" / f"{sub_name}.csv"
    done = finished_seeds(exp_dir, len(splits)) if resume else {}
    fold_rows, oof_frames, test_frames = [], [], []
    for seed in cfg["seeds"]:
        if seed in done:
            fm, oof, tp = done[seed]
            fold_rows += fm.to_dict("records")
            oof_frames.append(oof)
            test_frames.append(tp)
            print(f"{encoder} {method} seed={seed}: already done, skipped", flush=True)
            continue
        run = wandb.init(
            project=cfg["wandb"]["project"],
            group=f"{group}/{encoder}-{method}",
            name=f"{encoder}-{method}-s{seed}",
            job_type=group,
            config={"encoder": encoder, "method": method, "seed": seed, "n_folds": cfg["n_folds"], "n_repeats": cfg["n_repeats"], **(run_config or {})},
        )
        oof, extras, p_test, rows = {}, {}, np.zeros(len(test)), []
        for scheme, r, k, va in splits:
            with track_resources() as res:
                p_va, p_te, extra = fit(~va, va, seed, run, (scheme, r, k), scheme == "cv")
            oof.setdefault((scheme, r), np.full(len(train), np.nan))[va] = p_va
            for name, v in (extra or {}).items():
                extras.setdefault((scheme, r), {}).setdefault(name, np.full(len(train), np.nan))[va] = v
            if scheme == "cv":
                p_test += p_te / n_cv
            m = compute_metrics(y[va], p_va, center[va])
            rows.append({"encoder": encoder, "method": method, "seed": seed, "scheme": scheme, "repeat": r, "fold": k, **m, **res})
            print(f"{encoder} {method} seed={seed} {scheme} r={r} fold={k} auc={m['auc']:.4f} time={res['time_s']:.0f}s", flush=True)
        seed_df = pd.DataFrame(rows)
        cv_df, loco_df = seed_df[seed_df.scheme == "cv"], seed_df[seed_df.scheme == "loco"]
        run.summary.update({"cv_auc_mean": cv_df.auc.mean(), "cv_auc_std": cv_df.auc.std(), "train_time_s": seed_df.time_s.sum(), "peak_gpu_mb": seed_df.peak_gpu_mb.max()})
        run.summary.update({f"loco_auc_val_c{c}": a for c, a in zip(loco_df.fold, loco_df.auc)})
        for (scheme, r), p in oof.items():
            if scheme == "cv":
                run.summary.update({f"oof_r{r}/{k}": v for k, v in compute_metrics(y, p, center).items()})
            fold = train[f"fold_r{r}"].values if scheme == "cv" else center
            oof_frames.append(train[keys].assign(scheme=scheme, repeat=r, fold=fold, seed=seed, pred=p, **extras.get((scheme, r), {})))
        run.log({"fold_metrics": wandb.Table(dataframe=seed_df)})
        run.finish()
        fold_rows += rows
        test_frames.append(pd.DataFrame({"slide_id": test.slide_id, "seed": seed, "pred": p_test}))
        save_outputs(exp_dir, sub_path, fold_rows, oof_frames, test_frames, test, test_agg)
