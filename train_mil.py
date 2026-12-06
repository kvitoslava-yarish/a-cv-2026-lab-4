import argparse
import shutil
from pathlib import Path

import h5py
import lightning as L
import numpy as np
import pandas as pd
import torch
import wandb
from lightning.pytorch.loggers import CSVLogger, WandbLogger

from src.bags import BagStore, bag_loader
from src.data import load_tables, make_folds
from src.metrics import compute_metrics
from src.mil_module import MILModule, attn_entropy, predict
from src.paths import feature_path
from src.results import save_outputs, summarize
from src.utils import df_to_md, load_config, track_resources, wandb_login


def save_attention(path, slide_ids, preds, snapshots):
    with h5py.File(path, "w") as f:
        for s, p in zip(slide_ids, preds):
            for key in ("attn", "inst_prob"):
                if key in p:
                    f.create_dataset(f"final/{key}/{s}", data=p[key].astype(np.float16))
        for epoch, attn in snapshots.items():
            for i, a in attn.items():
                f.create_dataset(f"epochs/{epoch:03d}/{slide_ids[i]}", data=a.numpy())


def build(exp, cfg, store, seed, loggers):
    tcfg = cfg["train"]
    L.seed_everything(seed, workers=True, verbose=False)
    model_cfg = {"in_dim": store.dim, **cfg["model_defaults"], **exp.get("params", {})}
    module = MILModule(exp["model"], model_cfg, tcfg["lr"], tcfg["weight_decay"], tcfg["epochs"], cfg["attn_epochs"])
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
    return module, trainer, model_cfg


def save_checkpoint(module, exp, model_cfg, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": exp["model"], "model_cfg": model_cfg, "state_dict": module.model.state_dict()}, path)


def fit_fold(exp, cfg, store, train, test, k, seed, run, exp_dir):
    tr, va = train[train.fold != k], train[train.fold == k]
    name = f"seed{seed}_fold{k}"
    shutil.rmtree(exp_dir / "logs" / name, ignore_errors=True)
    loggers = [WandbLogger(experiment=run, prefix=f"fold{k}"), CSVLogger(exp_dir / "logs", name=name, version=0)]
    module, trainer, model_cfg = build(exp, cfg, store, seed, loggers)
    trainer.fit(module, bag_loader(store, tr, True), bag_loader(store, va, False))
    p_va, p_te = predict(module, store, va.slide_id), predict(module, store, test.slide_id)
    save_checkpoint(module, exp, model_cfg, exp_dir / "checkpoints" / f"{name}.pt")
    (exp_dir / "attention").mkdir(exist_ok=True)
    save_attention(exp_dir / "attention" / f"{name}.h5", list(va.slide_id), p_va, module.snapshots)
    return va, p_va, np.array([p["prob"] for p in p_te])


def run_full(exp, encoder, store, train, test, cfg, out_dir):
    exp_dir = out_dir.parent / "mil_full" / encoder / exp["name"]
    sub_path = out_dir.parent / "submissions" / f"{encoder}_{exp['name']}_full.csv"
    frames = []
    for seed in cfg["seeds"]:
        run = wandb.init(
            project=cfg["wandb"]["project"],
            group=f"mil-full/{encoder}-{exp['name']}",
            name=f"{encoder}-{exp['name']}-full-s{seed}",
            job_type="mil-full",
            config={"encoder": encoder, "seed": seed, **exp, "train": cfg["train"], "model_defaults": cfg["model_defaults"]},
        )
        shutil.rmtree(exp_dir / "logs" / f"seed{seed}", ignore_errors=True)
        with track_resources() as res:
            module, trainer, model_cfg = build(exp, cfg, store, seed, [WandbLogger(experiment=run), CSVLogger(exp_dir / "logs", name=f"seed{seed}", version=0)])
            trainer.fit(module, bag_loader(store, train, True))
            p_te = np.array([p["prob"] for p in predict(module, store, test.slide_id)])
        save_checkpoint(module, exp, model_cfg, exp_dir / "checkpoints" / f"seed{seed}.pt")
        run.summary.update(res)
        run.finish()
        frames.append(pd.DataFrame({"slide_id": test.slide_id, "seed": seed, "pred": p_te}))
        test_preds = pd.concat(frames)
        test_preds.to_csv(exp_dir / "test_preds.csv", index=False)
        sub = test_preds.groupby("slide_id", as_index=False).pred.mean().rename(columns={"pred": "target"})
        sub_path.parent.mkdir(parents=True, exist_ok=True)
        test[["slide_id"]].merge(sub, on="slide_id").to_csv(sub_path, index=False)
        print(f"{encoder} {exp['name']} full seed={seed} time={res['time_s']:.0f}s -> {sub_path}")


def finished_seeds(exp_dir, n_folds):
    try:
        fm, oof, tp = (pd.read_csv(exp_dir / f) for f in ("fold_metrics.csv", "oof.csv", "test_preds.csv"))
    except FileNotFoundError:
        return {}
    counts = fm.groupby("seed").fold.nunique()
    return {s: (fm[fm.seed == s], oof[oof.seed == s], tp[tp.seed == s]) for s in counts[counts == n_folds].index}


def run_experiment(exp, encoder, store, train, test, cfg, out_dir, resume=False):
    exp_dir = out_dir / encoder / exp["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    n_folds = cfg["n_folds"]
    sub_path = out_dir.parent / "submissions" / f"{encoder}_{exp['name']}.csv"
    done = finished_seeds(exp_dir, n_folds) if resume else {}
    fold_rows, oof_frames, test_frames = [], [], []
    for seed in cfg["seeds"]:
        if seed in done:
            fm, oof, tp = done[seed]
            fold_rows += fm.to_dict("records")
            oof_frames.append(oof)
            test_frames.append(tp)
            print(f"{encoder} {exp['name']} seed={seed}: already done, skipped")
            continue
        run = wandb.init(
            project=cfg["wandb"]["project"],
            group=f"mil/{encoder}-{exp['name']}",
            name=f"{encoder}-{exp['name']}-s{seed}",
            job_type="mil",
            config={"encoder": encoder, "seed": seed, "n_folds": n_folds, **exp, "train": cfg["train"], "model_defaults": cfg["model_defaults"]},
        )
        oof, p_test, rows = [], np.zeros(len(test)), []
        for k in range(n_folds):
            with track_resources() as res:
                va, p_va, p_te = fit_fold(exp, cfg, store, train, test, k, seed, run, exp_dir)
            prob = np.array([p["prob"] for p in p_va])
            m = compute_metrics(va.label, prob, va.center)
            rows.append({"encoder": encoder, "method": exp["name"], "seed": seed, "fold": k, **m, **res})
            oof.append(va[["slide_id", "label", "center", "fold", "n_patches"]].assign(
                seed=seed,
                pred=prob,
                attn_entropy=[attn_entropy(p["attn"]) for p in p_va],
                attn_max=[float(p["attn"].max()) for p in p_va],
            ))
            p_test += p_te / n_folds
            print(f"{encoder} {exp['name']} seed={seed} fold={k} auc={m['auc']:.4f} time={res['time_s']:.0f}s")
        oof, seed_df = pd.concat(oof), pd.DataFrame(rows)
        run.summary.update({f"oof/{k}": v for k, v in compute_metrics(oof.label, oof.pred, oof.center).items()})
        run.summary.update({"cv_auc_mean": seed_df.auc.mean(), "cv_auc_std": seed_df.auc.std(), "train_time_s": seed_df.time_s.sum(), "peak_gpu_mb": seed_df.peak_gpu_mb.max()})
        run.log({"fold_metrics": wandb.Table(dataframe=seed_df), "oof": wandb.Table(dataframe=oof)})
        run.finish()
        fold_rows += rows
        oof_frames.append(oof)
        test_frames.append(pd.DataFrame({"slide_id": test.slide_id, "seed": seed, "pred": p_test}))
        save_outputs(exp_dir, sub_path, fold_rows, oof_frames, test_frames, test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mil.yaml")
    parser.add_argument("--encoder", nargs="*")
    parser.add_argument("--exp", nargs="*")
    parser.add_argument("--data-root")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true", help="train on all training slides (no CV) and write a submission")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seeds:
        cfg["seeds"] = args.seeds
    wandb_login()
    device = "cuda" if torch.cuda.is_available() and cfg["train"].get("bags_on_gpu", True) else "cpu"
    out_dir = Path(cfg["output_dir"])
    train, test = load_tables(args.data_root)
    folds = make_folds(train, cfg["n_folds"], cfg["folds_seed"], cfg["folds_path"])
    train = train.merge(folds[["slide_id", "fold"]], on="slide_id")
    exps = [e for e in cfg["experiments"] if not args.exp or e["name"] in args.exp]

    for encoder in cfg["encoders"]:
        if args.encoder and encoder not in args.encoder:
            continue
        todo = [e for e in exps if encoder in e.get("encoders", cfg["encoders"])]
        if not todo:
            continue
        store = BagStore(feature_path(encoder, args.data_root), list(train.slide_id) + list(test.slide_id), device)
        for exp in todo:
            if args.full:
                run_full(exp, encoder, store, train, test, cfg, out_dir)
            else:
                run_experiment(exp, encoder, store, train, test, cfg, out_dir, args.resume)
        del store
        torch.cuda.empty_cache()

    if args.full:
        return

    summary = summarize(out_dir)
    print(df_to_md(summary))
    run = wandb.init(project=cfg["wandb"]["project"], name="mil-summary", job_type="summary")
    run.log({"summary": wandb.Table(dataframe=summary)})
    run.finish()


if __name__ == "__main__":
    main()
