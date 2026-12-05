"""MIL aggregators on frozen patch features, on the same fixed splits as the baselines.

    python train_mil.py --config configs/mil.yaml [--encoder uni] [--exp abmil]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.data import load_bags, load_tables, make_folds, make_splits
from src.experiment import run_cv, summarize
from src.mil import fit_mil, pick_device
from src.utils import load_config, wandb_login


def mil_fit(bags, y, n_train, exp, cfg, device, model_dir):
    te_idx = np.arange(n_train, len(bags))

    def f(tr, va, seed, run, prefix, predict_test):
        run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/epoch")

        def log(epoch, metrics):
            run.log({f"{prefix}/epoch": epoch, **{f"{prefix}/{k}": v for k, v in metrics.items()}})

        save = model_dir / f"{prefix}_s{seed}.pt" if cfg.get("save_models") else None
        return fit_mil(
            bags, y, np.flatnonzero(tr), np.flatnonzero(va), te_idx if predict_test else [],
            exp, cfg["train"], seed, device, log, save,
        )

    return f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mil.yaml")
    parser.add_argument("--encoder", nargs="*")
    parser.add_argument("--exp", nargs="*")
    parser.add_argument("--data-root")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wandb_login()
    out_dir = Path(cfg["output_dir"])
    device = pick_device(cfg.get("device", "auto"))
    print(f"device: {device}")
    train, test = load_tables(args.data_root)
    train = make_folds(train, cfg["n_folds"], cfg["n_repeats"], cfg["folds_seed"], cfg["folds_path"])
    splits = make_splits(train, cfg["n_repeats"], cfg.get("loco", False))
    ids = list(train.slide_id) + list(test.slide_id)
    y = train.label.values
    exps = [e for e in cfg["experiments"] if not args.exp or e["name"] in args.exp]

    for encoder in cfg["encoders"]:
        if args.encoder and encoder not in args.encoder:
            continue
        bag_device = device if cfg.get("bags_on_device") else torch.device("cpu")
        bags = [torch.from_numpy(b).to(bag_device) for b in load_bags(encoder, ids, args.data_root)]
        for exp in exps:
            model_dir = out_dir / encoder / exp["name"] / "models"
            fit = mil_fit(bags, y, len(train), exp, cfg, device, model_dir)
            run_cv(fit, encoder, exp["name"], train, test, splits, cfg, out_dir, group="mil", run_config={**exp, "train": cfg["train"]})
        del bags
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dirs = [out_dir] + ([cfg["baseline_dir"]] if cfg.get("baseline_dir") and Path(cfg["baseline_dir"]).exists() else [])
    summarize(dirs, out_dir, wandb_cfg=cfg["wandb"], name="mil-summary")


if __name__ == "__main__":
    main()
