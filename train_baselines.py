import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from lightning.pytorch.loggers import WandbLogger

from src.data import load_tables, make_folds, pooled_features
from src.heads import HEADS
from src.metrics import compute_metrics
from src.results import save_outputs, summarize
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

    agg = "first" if head == "random" else "mean"
    sub_name = exp["name"] if encoder == "none" else f"{encoder}_{exp['name']}"
    save_outputs(out_dir / encoder / exp["name"], out_dir.parent / "submissions" / f"{sub_name}.csv", fold_rows, oof_frames, test_frames, test, agg)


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
