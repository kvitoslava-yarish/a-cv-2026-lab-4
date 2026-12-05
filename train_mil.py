import argparse
import shutil
from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from src.bags import BagStore, bag_loader
from src.data import load_tables, make_folds, make_splits
from src.experiment import run_cv, split_prefix
from src.mil_module import MILModule, attn_entropy, predict
from src.paths import feature_path
from src.results import summarize
from src.utils import load_config, wandb_login


def save_attention(path, slide_ids, preds, snapshots):
    with h5py.File(path, "w") as f:
        for s, p in zip(slide_ids, preds):
            for key in ("attn", "inst_prob"):
                if key in p:
                    f.create_dataset(f"final/{key}/{s}", data=p[key].astype(np.float16))
        for epoch, attn in snapshots.items():
            for i, a in attn.items():
                f.create_dataset(f"epochs/{epoch:03d}/{slide_ids[i]}", data=a.numpy())


def artifact_name(seed, scheme, r, k):
    """Logs, attention and checkpoints are kept for the main split (CV repeat 0) only; analysis/ reads them."""
    return f"seed{seed}_fold{k}" if (scheme, r) == ("cv", 0) else None


def fit_fold(exp, cfg, store, tr, va, test, seed, run, split, exp_dir, predict_test):
    tcfg = cfg["train"]
    name = artifact_name(seed, *split)
    loggers = [WandbLogger(experiment=run, prefix=split_prefix(*split))]
    if name:
        shutil.rmtree(exp_dir / "logs" / name, ignore_errors=True)
        loggers.append(CSVLogger(exp_dir / "logs", name=name, version=0))
    L.seed_everything(seed, workers=True, verbose=False)
    model_cfg = {"in_dim": store.dim, **cfg["model_defaults"], **exp.get("params", {})}
    module = MILModule(exp["model"], model_cfg, tcfg["lr"], tcfg["weight_decay"], tcfg["epochs"], cfg["attn_epochs"] if name else ())
    trainer = L.Trainer(
        max_epochs=tcfg["epochs"],
        accelerator="auto",
        devices=1,
        logger=loggers,
        gradient_clip_val=tcfg["grad_clip"],
        num_sanity_val_steps=0,
        deterministic="warn",
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, bag_loader(store, tr, True), bag_loader(store, va, False))
    p_va = predict(module, store, va.slide_id)
    p_te = np.array([p["prob"] for p in predict(module, store, test.slide_id)]) if predict_test else None
    if name:
        for d in ("checkpoints", "attention"):
            (exp_dir / d).mkdir(exist_ok=True)
        torch.save({"model": exp["model"], "model_cfg": model_cfg, "state_dict": module.model.state_dict()}, exp_dir / "checkpoints" / f"{name}.pt")
        save_attention(exp_dir / "attention" / f"{name}.h5", list(va.slide_id), p_va, module.snapshots)
    extra = {"attn_entropy": [attn_entropy(p["attn"]) for p in p_va], "attn_max": [float(p["attn"].max()) for p in p_va]}
    return np.array([p["prob"] for p in p_va]), p_te, extra


def mil_fit(exp, cfg, store, train, test, exp_dir):
    def f(tr, va, seed, run, split, predict_test):
        return fit_fold(exp, cfg, store, train[tr], train[va], test, seed, run, split, exp_dir, predict_test)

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
    train, test = load_tables(args.data_root)
    cfg.setdefault("n_repeats", 1)
    train = make_folds(train, cfg["n_folds"], cfg["n_repeats"], cfg["folds_seed"], cfg["folds_path"])
    splits = make_splits(train, cfg["n_repeats"], cfg.get("loco", False))
    exps = [e for e in cfg["experiments"] if not args.exp or e["name"] in args.exp]

    for encoder in cfg["encoders"]:
        if args.encoder and encoder not in args.encoder:
            continue
        todo = [e for e in exps if encoder in e.get("encoders", cfg["encoders"])]
        if not todo:
            continue
        store = BagStore(feature_path(encoder, args.data_root), list(train.slide_id) + list(test.slide_id))
        for exp in todo:
            exp_dir = out_dir / encoder / exp["name"]
            exp_dir.mkdir(parents=True, exist_ok=True)
            run_config = {**exp, "train": cfg["train"], "model_defaults": cfg["model_defaults"]}
            run_cv(mil_fit(exp, cfg, store, train, test, exp_dir), encoder, exp["name"], train, test, splits, cfg, out_dir, group="mil", run_config=run_config)
        del store

    baseline_dir = cfg.get("baseline_dir")
    dirs = [out_dir] + ([baseline_dir] if baseline_dir and Path(baseline_dir).exists() else [])
    summarize(dirs, out_dir, wandb_cfg=cfg["wandb"], name="mil-summary")


if __name__ == "__main__":
    main()
