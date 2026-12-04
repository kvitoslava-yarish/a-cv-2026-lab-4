import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from lightning.pytorch.loggers import WandbLogger

from src.data import load_tables, make_folds, pooled_features
from src.heads import HEADS
from src.metrics import compute_metrics
from src.utils import df_to_md, load_config, track_resources, wandb_login


def run_experiment(exp, encoder, x, x_test, train, test, cfg, out_dir):
    y, center, fold = train.label.values, train.center.values, train.fold.values
    head, n_folds = exp["head"], cfg["n_folds"]
    fit, head_cfg = HEADS[head], cfg.get(head, {})
    fold_rows, oof_frames, test_frames = [], [], []
    for seed in cfg["seeds"]:
        run = wandb.init(
            project=cfg["wandb"]["project"],
            group=f"baselines/{encoder}-{exp['name']}",
            name=f"{encoder}-{exp['name']}-s{seed}",
            job_type="baseline",
            config={"encoder": encoder, "seed": seed, "n_folds": n_folds, **exp, head: head_cfg},
        )
        oof, p_test, rows = np.zeros(len(train)), np.zeros(len(test)), []
        for k in range(n_folds):
            tr, va = fold != k, fold == k
            logger = WandbLogger(experiment=run, prefix=f"fold{k}") if head == "lr" else None
            with track_resources() as res:
                p_va, p_te = fit(x[tr], y[tr], x[va], y[va], x_test, head_cfg, seed, logger)
            oof[va] = p_va
            p_test += p_te / n_folds
            m = compute_metrics(y[va], p_va, center[va])
            rows.append({"encoder": encoder, "method": exp["name"], "seed": seed, "fold": k, **m, **res})
            print(f"{encoder} {exp['name']} seed={seed} fold={k} auc={m['auc']:.4f}")
        seed_df = pd.DataFrame(rows)
        run.summary.update({f"oof/{k}": v for k, v in compute_metrics(y, oof, center).items()})
        run.summary.update({"cv_auc_mean": seed_df.auc.mean(), "cv_auc_std": seed_df.auc.std(), "train_time_s": seed_df.time_s.sum()})
        run.log({"fold_metrics": wandb.Table(dataframe=seed_df)})
        run.finish()
        fold_rows += rows
        oof_frames.append(pd.DataFrame({"slide_id": train.slide_id, "label": y, "center": center, "fold": fold, "seed": seed, "pred": oof}))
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


def summarize(out_dir):
    rows = []
    for path in sorted(out_dir.glob("*/*/fold_metrics.csv")):
        fm, oof = pd.read_csv(path), pd.read_csv(path.parent / "oof.csv")
        avg = oof.groupby(["slide_id", "label", "center"], as_index=False).pred.mean()
        oof_m = compute_metrics(avg.label, avg.pred, avg.center)
        metric_cols = [c for c in fm.columns if c not in ("encoder", "method", "seed", "fold", "time_s", "peak_rss_mb", "peak_gpu_mb")]
        rows.append({
            "encoder": fm.encoder[0],
            "method": fm.method[0],
            "auc_mean": fm.auc.mean(),
            "auc_std_folds": fm.auc.std(),
            "auc_std_seeds": fm.groupby("seed").auc.mean().std(),
            **{c: fm[c].mean() for c in metric_cols if c != "auc"},
            "oof_auc": oof_m["auc"],
            "fit_time_s": fm.time_s.mean(),
            "peak_rss_mb": fm.peak_rss_mb.max(),
        })
    summary = pd.DataFrame(rows).sort_values(["encoder", "auc_mean"], ascending=[True, False])
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(df_to_md(summary))
    return summary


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
    train = make_folds(train, cfg["n_folds"], cfg["folds_seed"], cfg["folds_path"])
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
            run_experiment(exp, encoder, x, x_test, train, test, cfg, out_dir)

    summary = summarize(out_dir)
    print(df_to_md(summary))
    run = wandb.init(project=cfg["wandb"]["project"], name="baselines-summary", job_type="summary")
    run.log({"summary": wandb.Table(dataframe=summary)})
    run.finish()


if __name__ == "__main__":
    main()
