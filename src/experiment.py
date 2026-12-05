"""Shared experiment loop: every seed x split of one (encoder, method), written to CSVs.

Baselines and MIL models plug in through a `fit` callable:

    fit(tr, va, seed, run, prefix, predict_test) -> (p_va, p_te)

tr and va are boolean masks over the training table. p_te holds predictions for the test
table, or None when predict_test is False (LOCO splits never predict the test set).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import wandb

from .evaluation import comparison_table, summarize_run
from .metrics import compute_metrics
from .utils import df_to_md, track_resources


def run_cv(fit, encoder, method, train, test, splits, cfg, out_dir, group, run_config=None, test_agg="mean"):
    y, center = train.label.values, train.center.values
    n_cv = sum(scheme == "cv" for scheme, *_ in splits)
    fold_rows, oof_frames, test_frames = [], [], []
    for seed in cfg["seeds"]:
        run = wandb.init(
            project=cfg["wandb"]["project"],
            group=f"{group}/{encoder}-{method}",
            name=f"{encoder}-{method}-s{seed}",
            job_type=group,
            config={"encoder": encoder, "method": method, "seed": seed, "n_folds": cfg["n_folds"], "n_repeats": cfg["n_repeats"], **(run_config or {})},
        )
        oof, p_test, rows = {}, np.zeros(len(test)), []
        for scheme, r, k, va in splits:
            with track_resources() as res:
                p_va, p_te = fit(~va, va, seed, run, f"{scheme}_r{r}_f{k}", scheme == "cv")
            oof.setdefault((scheme, r), np.full(len(train), np.nan))[va] = p_va
            if scheme == "cv":
                p_test += p_te / n_cv
            m = compute_metrics(y[va], p_va, center[va])
            rows.append({"encoder": encoder, "method": method, "seed": seed, "scheme": scheme, "repeat": r, "fold": k, **m, **res})
            print(f"{encoder} {method} seed={seed} {scheme} r={r} fold={k} auc={m['auc']:.4f} ({res['time_s']:.0f}s)", flush=True)
        seed_df = pd.DataFrame(rows)
        cv_df, loco_df = seed_df[seed_df.scheme == "cv"], seed_df[seed_df.scheme == "loco"]
        run.summary.update({"cv_auc_mean": cv_df.auc.mean(), "cv_auc_std": cv_df.auc.std(), "train_time_s": seed_df.time_s.sum()})
        run.summary.update({f"loco_auc_val_c{c}": a for c, a in zip(loco_df.fold, loco_df.auc)})
        for (scheme, r), p in oof.items():
            if scheme == "cv":
                run.summary.update({f"oof_r{r}/{k}": v for k, v in compute_metrics(y, p, center).items()})
            fold = train[f"fold_r{r}"].values if scheme == "cv" else center
            oof_frames.append(pd.DataFrame({
                "slide_id": train.slide_id, "label": y, "center": center,
                "scheme": scheme, "repeat": r, "fold": fold, "seed": seed, "pred": p,
            }))
        run.log({"fold_metrics": wandb.Table(dataframe=seed_df)})
        run.finish()
        fold_rows += rows
        test_frames.append(pd.DataFrame({"slide_id": test.slide_id, "seed": seed, "pred": p_test}))

    exp_dir = Path(out_dir) / encoder / method
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(exp_dir / "fold_metrics.csv", index=False)
    pd.concat(oof_frames).to_csv(exp_dir / "oof.csv", index=False)
    test_preds = pd.concat(test_frames)
    test_preds.to_csv(exp_dir / "test_preds.csv", index=False)
    sub = test_preds.groupby("slide_id", as_index=False).pred.agg(test_agg).rename(columns={"pred": "target"})
    sub_dir = Path(out_dir).parent / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_name = method if encoder == "none" else f"{encoder}_{method}"
    test[["slide_id"]].merge(sub, on="slide_id").to_csv(sub_dir / f"{sub_name}.csv", index=False)


def summarize(result_dirs, out_dir, n_boot=2000, wandb_cfg=None, name="summary"):
    """Summary and paired comparisons over every run found under result_dirs, written to out_dir."""
    runs = {}
    for d in result_dirs:
        for path in sorted(Path(d).glob("*/*/fold_metrics.csv")):
            runs[f"{path.parent.parent.name}/{path.parent.name}"] = (pd.read_csv(path), pd.read_csv(path.parent / "oof.csv"))
    summary = pd.DataFrame([summarize_run(fm, oof) for fm, oof in runs.values()])
    summary = summary.sort_values(["encoder", "auc_mean"], ascending=[True, False])
    comparison = comparison_table(runs, summary, n_boot)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for df, stem in [(summary, "summary"), (comparison, "comparison")]:
        df.to_csv(out_dir / f"{stem}.csv", index=False)
        (out_dir / f"{stem}.md").write_text(df_to_md(df))
    print(df_to_md(summary))
    print(df_to_md(comparison))
    if wandb_cfg:
        run = wandb.init(project=wandb_cfg["project"], name=name, job_type="summary")
        run.log({"summary": wandb.Table(dataframe=summary), "comparison": wandb.Table(dataframe=comparison)})
        run.finish()
    return summary, comparison
