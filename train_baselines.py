import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from lightning.pytorch.loggers import WandbLogger

from src.data import load_tables, make_folds, make_splits, pooled_features
from src.evaluation import comparison_table, summarize_run
from src.heads import HEADS
from src.metrics import compute_metrics
from src.utils import df_to_md, load_config, track_resources, wandb_login


def run_experiment(exp, encoder, x, x_test, train, test, splits, cfg, out_dir):
    y, center = train.label.values, train.center.values
    head = exp["head"]
    fit, head_cfg = HEADS[head], cfg.get(head, {})
    n_cv = sum(scheme == "cv" for scheme, *_ in splits)
    fold_rows, oof_frames, test_frames = [], [], []
    for seed in cfg["seeds"]:
        run = wandb.init(
            project=cfg["wandb"]["project"],
            group=f"baselines/{encoder}-{exp['name']}",
            name=f"{encoder}-{exp['name']}-s{seed}",
            job_type="baseline",
            config={"encoder": encoder, "seed": seed, "n_folds": cfg["n_folds"], "n_repeats": cfg["n_repeats"], **exp, head: head_cfg},
        )
        oof, p_test, rows = {}, np.zeros(len(test)), []
        for scheme, r, k, va in splits:
            tr = ~va
            logger = WandbLogger(experiment=run, prefix=f"{scheme}_r{r}_f{k}") if head == "lr" else None
            with track_resources() as res:
                p_va, p_te = fit(x[tr], y[tr], x[va], y[va], x_test, head_cfg, seed, logger)
            oof.setdefault((scheme, r), np.full(len(train), np.nan))[va] = p_va
            if scheme == "cv":
                p_test += p_te / n_cv
            m = compute_metrics(y[va], p_va, center[va])
            rows.append({"encoder": encoder, "method": exp["name"], "seed": seed, "scheme": scheme, "repeat": r, "fold": k, **m, **res})
            print(f"{encoder} {exp['name']} seed={seed} {scheme} r={r} fold={k} auc={m['auc']:.4f}")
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

    exp_dir = out_dir / encoder / exp["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(exp_dir / "fold_metrics.csv", index=False)
    pd.concat(oof_frames).to_csv(exp_dir / "oof.csv", index=False)
    test_preds = pd.concat(test_frames)
    test_preds.to_csv(exp_dir / "test_preds.csv", index=False)
    agg = "first" if head == "random" else "mean"
    sub = test_preds.groupby("slide_id", as_index=False).pred.agg(agg).rename(columns={"pred": "target"})
    sub_dir = out_dir.parent / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_name = exp["name"] if encoder == "none" else f"{encoder}_{exp['name']}"
    test[["slide_id"]].merge(sub, on="slide_id").to_csv(sub_dir / f"{sub_name}.csv", index=False)


def summarize(out_dir, n_boot=2000):
    runs = {}
    for path in sorted(out_dir.glob("*/*/fold_metrics.csv")):
        runs[f"{path.parent.parent.name}/{path.parent.name}"] = (pd.read_csv(path), pd.read_csv(path.parent / "oof.csv"))
    summary = pd.DataFrame([summarize_run(fm, oof) for fm, oof in runs.values()])
    summary = summary.sort_values(["encoder", "auc_mean"], ascending=[True, False])
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(df_to_md(summary))
    comparison = comparison_table(runs, summary, n_boot)
    comparison.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(df_to_md(comparison))
    return summary, comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--encoder", nargs="*")
    parser.add_argument("--exp", nargs="*")
    parser.add_argument("--data-root")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wandb_login()
    out_dir = Path(cfg["output_dir"])
    train, test = load_tables(args.data_root)
    cfg.setdefault("n_repeats", 1)
    train = make_folds(train, cfg["n_folds"], cfg["n_repeats"], cfg["folds_seed"], cfg["folds_path"])
    splits = make_splits(train, cfg["n_repeats"], cfg.get("loco", False))
    ids = list(train.slide_id) + list(test.slide_id)

    for exp in cfg["experiments"]:
        if args.exp and exp["name"] not in args.exp:
            continue
        encoders = exp.get("encoders", cfg["encoders"])
        for encoder in encoders:
            if args.encoder and encoder not in args.encoder and encoder != "none":
                continue
            if exp["head"] == "random":
                x, x_test = np.zeros((len(train), 1)), np.zeros((len(test), 1))
            else:
                feats = pooled_features(encoder, ids, cfg["cache_dir"], args.data_root)[exp["pooling"]]
                x, x_test = feats[: len(train)], feats[len(train):]
            run_experiment(exp, encoder, x, x_test, train, test, splits, cfg, out_dir)

    summary, comparison = summarize(out_dir)
    print(df_to_md(summary))
    print(df_to_md(comparison))
    run = wandb.init(project=cfg["wandb"]["project"], name="baselines-summary", job_type="summary")
    run.log({"summary": wandb.Table(dataframe=summary), "comparison": wandb.Table(dataframe=comparison)})
    run.finish()


if __name__ == "__main__":
    main()
