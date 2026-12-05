import argparse
from pathlib import Path

import numpy as np
from lightning.pytorch.loggers import WandbLogger

from src.data import load_tables, make_folds, make_splits, pooled_features
from src.experiment import run_cv, split_prefix
from src.heads import HEADS
from src.results import summarize
from src.utils import load_config, wandb_login


def baseline_fit(head, head_cfg, x, y, x_test):
    fit = HEADS[head]

    def f(tr, va, seed, run, split, predict_test):
        logger = WandbLogger(experiment=run, prefix=split_prefix(*split)) if head == "lr" else None
        return (*fit(x[tr], y[tr], x[va], y[va], x_test, head_cfg, seed, logger), None)

    return f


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
            head = exp["head"]
            head_cfg = cfg.get(head, {})
            fit = baseline_fit(head, head_cfg, x, train.label.values, x_test)
            run_cv(
                fit, encoder, exp["name"], train, test, splits, cfg, out_dir, group="baselines",
                run_config={**exp, head: head_cfg}, test_agg="first" if head == "random" else "mean",
            )

    summarize([out_dir], out_dir, wandb_cfg=cfg["wandb"], name="baselines-summary")


if __name__ == "__main__":
    main()
