import argparse
import itertools
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr

from src.metrics import safe_auc
from src.mil_module import load_module, predict
from src.paths import feature_path
from src.utils import df_to_md, load_config, log_to_wandb, wandb_login

CENTERS = {0: "Radboud", 1: "Utrecht"}
OUTCOMES = ["TP", "FN", "FP", "TN"]


def to_grid(coords, patch, values):
    g = (np.asarray(coords) // patch).astype(int)
    g -= g.min(0)
    img = np.full(g.max(0)[::-1] + 1, np.nan)
    img[g[:, 1], g[:, 0]] = values
    return img, g


def rank01(a):
    return (rankdata(a) - 1) / max(len(a) - 1, 1)


def topk(a, k):
    k = min(k, len(a))
    return set(np.argpartition(-a, k - 1)[:k])


def k_for(n):
    return max(10, int(0.01 * n))


def seed_avg_oof(exp_dir):
    oof = pd.read_csv(exp_dir / "oof.csv")
    if "scheme" in oof:  # attention, logs and checkpoints exist for CV repeat 0 only
        oof = oof[(oof.scheme == "cv") & (oof.repeat == 0)]
    avg = oof.groupby(["slide_id", "label", "center", "fold", "n_patches"], as_index=False)[["pred", "attn_entropy", "attn_max"]].mean()
    pos = avg.pred >= 0.5
    avg["outcome"] = np.select([pos & (avg.label == 1), ~pos & (avg.label == 1), pos & (avg.label == 0)], ["TP", "FN", "FP"], "TN")
    return avg


def training_curves(exp_dir, tag, fig_dir, seed=0):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for log in sorted(exp_dir.glob(f"logs/seed{seed}_fold*/version_0/metrics.csv")):
        h = pd.read_csv(log).groupby("epoch").mean(numeric_only=True)
        k = log.parts[-3].split("_")[1]
        for ax, metric in zip(axes, ["slide_bce", "auc"]):
            line = ax.plot(h.index + 1, h[f"train_{metric}"], label=f"{k} train")[0]
            ax.plot(h.index + 1, h[f"val_{metric}"], "--", color=line.get_color(), label=f"{k} val")
    for ax, metric in zip(axes, ["slide BCE loss", "AUC"]):
        ax.set_xlabel("epoch")
        ax.set_title(f"{tag}: {metric} per epoch (seed {seed}, solid = train, dashed = val)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = fig_dir / f"curves_{tag}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def read_final(exp_dir, seed, fold, slide):
    with h5py.File(exp_dir / "attention" / f"seed{seed}_fold{fold}.h5", "r") as f:
        return {k: f[f"final/{k}/{slide}"][:].astype(np.float32) for k in f["final"] if slide in f[f"final/{k}"]}


def heatmaps(exp_dir, tag, oof, encoder, data_root, fig_dir, top_k, per_outcome=2):
    picks = []
    for outcome, asc in [("TP", False), ("FN", True), ("FP", False), ("TN", True)]:
        sub = oof[oof.outcome == outcome].sort_values("pred", ascending=asc)
        picks += [(outcome, r) for _, r in sub.head(per_outcome).iterrows()]
    if not picks:
        return None
    first = read_final(exp_dir, 0, int(picks[0][1].fold), picks[0][1].slide_id)
    keys = [k for k in ("attn", "inst_prob") if k in first]
    fig, axes = plt.subplots(len(keys), len(picks), figsize=(3.2 * len(picks), 3.4 * len(keys)), squeeze=False)
    with h5py.File(feature_path(encoder, data_root), "r") as f:
        for j, (outcome, r) in enumerate(picks):
            g = f[r.slide_id]
            coords, patch = g["coords"][:], int(g.attrs["patch_size_level0"])
            vals = read_final(exp_dir, 0, int(r.fold), r.slide_id)
            for i, key in enumerate(keys):
                v = vals[key]
                img, grid = to_grid(coords, patch, rank01(v))
                ax = axes[i, j]
                ax.imshow(img, cmap="jet", vmin=0, vmax=1, interpolation="nearest")
                if key == "attn":
                    top = np.array(sorted(topk(v, top_k)))
                    ax.scatter(grid[top, 0], grid[top, 1], s=40, facecolors="none", edgecolors="white", linewidths=1.2)
                ax.set_title(f"{outcome} {r.slide_id} {CENTERS[r.center]}\np={r.pred:.2f} H={r.attn_entropy:.2f}" if i == 0 else f"{key} (rank)", fontsize=8)
                ax.axis("off")
    fig.suptitle(f"{tag}: attention and instance probability as percentile ranks (white = top-{top_k} attention), seed 0")
    fig.tight_layout()
    path = fig_dir / f"heatmaps_{tag}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def error_analysis(oof, tag, fig_dir):
    rows = []
    for (outcome, c), g in oof.groupby(["outcome", "center"]):
        rows.append({"outcome": outcome, "center": CENTERS[c], "n": len(g), "median_n_patches": g.n_patches.median(), "median_entropy": g.attn_entropy.median(), "median_pred": g.pred.median()})
    table = pd.DataFrame(rows)
    tests = {}
    for err, ok in [("FN", "TP"), ("FP", "TN")]:
        for col in ("n_patches", "attn_entropy"):
            a, b = oof[oof.outcome == err][col], oof[oof.outcome == ok][col]
            tests[f"{err}_vs_{ok}_{col}_p"] = float(mannwhitneyu(a, b).pvalue) if len(a) and len(b) else float("nan")
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for c, mk in [(0, "o"), (1, "^")]:
        for y, col in [(0, "tab:green"), (1, "tab:red")]:
            m = (oof.center == c) & (oof.label == y)
            kw = dict(c=col, marker=mk, s=22, alpha=0.7, label=f"{CENTERS[c]} {'tumour' if y else 'normal'}")
            axes[0].scatter(oof.n_patches[m], oof.pred[m], **kw)
            axes[1].scatter(oof.attn_entropy[m], oof.pred[m], **kw)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("patches per slide")
    axes[1].set_xlabel("normalised attention entropy")
    for ax in axes[:2]:
        ax.axhline(0.5, color="gray", lw=0.8)
        ax.set_ylabel("OOF prediction (seed mean)")
        ax.legend(fontsize=7)
    counts = oof.groupby(["center", "outcome"]).size().unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0)
    counts.index = [CENTERS[c] for c in counts.index]
    counts.plot.bar(ax=axes[2], rot=0)
    axes[2].set_title("outcomes per center (threshold 0.5)")
    fig.suptitle(f"{tag}: error analysis")
    fig.tight_layout()
    path = fig_dir / f"errors_{tag}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return table, tests, path


def attention_stability(exp_dir):
    files = sorted(exp_dir.glob("attention/seed*_fold*.h5"))
    by_epoch, by_seed = [], []
    for path in files:
        with h5py.File(path, "r") as f:
            epochs = sorted(f["epochs"])
            if not epochs:
                continue
            last = f["epochs"][epochs[-1]]
            for e in epochs:
                for s in last:
                    a, b = f["epochs"][e][s][:].astype(np.float32), last[s][:].astype(np.float32)
                    k = k_for(len(a))
                    by_epoch.append({"epoch": int(e), "spearman": spearmanr(a, b).statistic, "topk_overlap": len(topk(a, k) & topk(b, k)) / k})
    folds = sorted({p.stem.split("_")[1] for p in files})
    for fold in folds:
        seeds = sorted(exp_dir.glob(f"attention/seed*_{fold}.h5"))
        handles = [h5py.File(p, "r") for p in seeds]
        try:
            for f1, f2 in itertools.combinations(handles, 2):
                for s in f1["final/attn"]:
                    a, b = f1[f"final/attn/{s}"][:].astype(np.float32), f2[f"final/attn/{s}"][:].astype(np.float32)
                    k = k_for(len(a))
                    by_seed.append({"spearman": spearmanr(a, b).statistic, "topk_overlap": len(topk(a, k) & topk(b, k)) / k})
        finally:
            for h in handles:
                h.close()
    epoch_df = pd.DataFrame(by_epoch).groupby("epoch").mean().reset_index() if by_epoch else pd.DataFrame()
    seed_df = pd.DataFrame(by_seed)
    seed_stats = {"seed_spearman": seed_df.spearman.mean(), "seed_topk_overlap": seed_df.topk_overlap.mean()} if len(seed_df) else {}
    return epoch_df, seed_stats


def stability_figure(curves, encoder, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, df in curves.items():
        if len(df):
            axes[0].plot(df.epoch, df.spearman, "o-", label=name)
            axes[1].plot(df.epoch, df.topk_overlap, "o-", label=name)
    axes[0].set_title(f"{encoder}: Spearman(attention at epoch e, final epoch)")
    axes[1].set_title(f"{encoder}: top-1% overlap with final epoch")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / f"stability_{encoder}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def eda_slides(exp_dir, tag, eda_path, slide_dir, fig_dir, thr, top_k, device):
    modules = [load_module(p, device) for p in sorted(exp_dir.glob("checkpoints/*.pt"))]
    rows, figs = [], []
    with h5py.File(eda_path, "r") as f:
        names = sorted(f)
        fig, axes = plt.subplots(3, len(names), figsize=(4.2 * len(names), 12), squeeze=False)
        for j, name in enumerate(names):
            g = f[name]
            x, coords, tfrac, patch = torch.from_numpy(g["features"][:].astype(np.float32)), g["coords"][:], g["tumour_frac"][:], int(g.attrs["patch_size_level0"])
            store = type("S", (), {"feats": {name: x}})
            preds = [predict(m, store, [name])[0] for m in modules]
            attn = np.mean([p["attn"] for p in preds], 0)
            inst = np.mean([p["inst_prob"] for p in preds], 0) if "inst_prob" in preds[0] else None
            prob = float(np.mean([p["prob"] for p in preds]))
            row = {"slide": name, "label": int(g.attrs["label"]), "pred": prob, "n_patches": len(attn), "n_tumour_patches": int((tfrac >= thr).sum())}
            clean = (tfrac >= thr) | (tfrac == 0)
            y = (tfrac[clean] >= thr).astype(int)
            if y.sum():
                row["attn_auc"] = safe_auc(y, attn[clean])
                row[f"top{top_k}_precision"] = float(np.mean(tfrac[list(topk(attn, top_k))] >= thr))
                if inst is not None:
                    row["inst_prob_auc"] = safe_auc(y, inst[clean])
            rows.append(row)
            for i, (vals, title) in enumerate([(tfrac, "tumour fraction (annotation)"), (rank01(attn), "attention (rank)"), (None if inst is None else rank01(inst), "instance prob (rank)")]):
                ax = axes[i, j]
                ax.axis("off")
                if vals is None:
                    continue
                img, grid = to_grid(coords, patch, vals)
                ax.imshow(img, cmap="jet", vmin=0, vmax=1, interpolation="nearest")
                if i == 1:
                    top = np.array(sorted(topk(attn, top_k)))
                    ax.scatter(grid[top, 0], grid[top, 1], s=40, facecolors="none", edgecolors="white", linewidths=1.2)
                ax.set_title(f"{name} p={prob:.2f}\n{title}" if i == 0 else title, fontsize=9)
            patch_fig = top_patches(name, coords, patch, attn, tfrac, thr, top_k, slide_dir, tag, fig_dir)
            if patch_fig:
                figs.append(patch_fig)
        fig.suptitle(f"{tag}: attention as weak segmentation on EDA training slides (mean of {len(modules)} models; qualitative only)")
        fig.tight_layout()
        path = fig_dir / f"eda_slides_{tag}.png"
        fig.savefig(path, dpi=90)
        plt.close(fig)
    return pd.DataFrame(rows), [path] + figs


def top_patches(name, coords, patch, attn, tfrac, thr, top_k, slide_dir, tag, fig_dir):
    tif = Path(slide_dir) / f"{name}.tif"
    if not tif.exists():
        return None
    import openslide

    slide = openslide.OpenSlide(str(tif))
    idx = np.argsort(-attn)[:top_k]
    fig, axes = plt.subplots(1, top_k, figsize=(2.2 * top_k, 2.6))
    for ax, i in zip(np.atleast_1d(axes), idx):
        x, y = (int(v) for v in coords[i])
        ax.imshow(slide.read_region((x, y), 0, (patch, patch)).convert("RGB").resize((224, 224)))
        ax.set_title(f"t={tfrac[i]:.2f}", color="red" if tfrac[i] >= thr else "black", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{tag} {name}: top-{top_k} attended patches (red = annotated tumour)")
    fig.tight_layout()
    path = fig_dir / f"top_patches_{tag}_{name}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def cv_vs_public(public_csv, summaries, fig_dir):
    pub = pd.read_csv(public_csv)
    cv = pd.concat(summaries).drop_duplicates(["encoder", "method"], keep="last")
    cv["submission"] = np.where(cv.encoder == "none", cv.method, cv.encoder + "_" + cv.method)
    df = pub.merge(cv[["submission", "auc_mean", "auc_std_folds", "oof_auc"]], on="submission")
    stats = {}
    if len(df) >= 3:
        stats = {"pearson": float(pearsonr(df.auc_mean, df.public_auc).statistic), "spearman": float(spearmanr(df.auc_mean, df.public_auc).statistic)}
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.errorbar(df.auc_mean, df.public_auc, xerr=df.auc_std_folds, fmt="o", capsize=3)
    for _, r in df.iterrows():
        ax.annotate(r.submission, (r.auc_mean, r.public_auc), fontsize=7, xytext=(4, 4), textcoords="offset points")
    lim = [min(df.auc_mean.min(), df.public_auc.min()) - 0.05, 1.0]
    ax.plot(lim, lim, "--", color="gray")
    ax.set_xlabel("CV AUC (mean ± fold std)")
    ax.set_ylabel("public LB AUC (38 slides)")
    ax.set_title(f"CV vs public: Pearson {stats.get('pearson', float('nan')):.3f}, Spearman {stats.get('spearman', float('nan')):.3f}")
    fig.tight_layout()
    path = fig_dir / "cv_vs_public.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return df, stats, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mil.yaml")
    parser.add_argument("--data-root")
    parser.add_argument("--eda-features", default="eda/wsi_features")
    parser.add_argument("--slide-dir", default="/tmp/camelyon16")
    parser.add_argument("--public", default="outputs/public_scores.csv")
    parser.add_argument("--baselines", default="outputs/baselines/summary.csv")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tumour-threshold", type=float, default=0.5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    mil_dir = Path(cfg["output_dir"])
    out_dir = mil_dir / "analysis"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    md, figs, tables, res = ["# MIL analysis (auto-generated)\n"], [], {}, {}
    stab_rows, eda_frames = [], []
    for encoder_dir in sorted(p for p in mil_dir.iterdir() if p.is_dir() and p.name != "analysis"):
        encoder, curves = encoder_dir.name, {}
        eda_path = Path(args.eda_features) / f"features_{encoder}.h5"
        for exp_dir in sorted(p for p in encoder_dir.iterdir() if (p / "oof.csv").exists()):
            tag = f"{encoder}_{exp_dir.name}"
            print(f"analysing {tag}")
            oof = seed_avg_oof(exp_dir)
            has_attn = all((exp_dir / "attention" / f"seed0_fold{k}.h5").exists() for k in oof.fold.unique())
            figs.append(training_curves(exp_dir, tag, fig_dir))
            hm = None
            if has_attn:
                try:
                    hm = heatmaps(exp_dir, tag, oof, encoder, args.data_root, fig_dir, args.top_k)
                except FileNotFoundError as e:
                    print(f"{tag}: no heat-maps ({e})")
            else:
                print(f"{tag}: attention files missing (not in git), skipping heat-maps, stability and EDA slides")
            figs += [hm] if hm else []
            err_table, err_tests, err_fig = error_analysis(oof, tag, fig_dir)
            figs.append(err_fig)
            if has_attn:
                curves[exp_dir.name], seed_stats = attention_stability(exp_dir)
                final = curves[exp_dir.name].iloc[0].to_dict() if len(curves[exp_dir.name]) else {}
                stab_rows.append({"encoder": encoder, "method": exp_dir.name, "first_epoch_spearman_vs_final": final.get("spearman"), "first_epoch_topk_vs_final": final.get("topk_overlap"), **seed_stats})
            res[tag] = {"error_tests": err_tests, "outcomes": oof.outcome.value_counts().to_dict()}
            md.append(f"## {tag}\n\n![curves](figures/curves_{tag}.png)\n" + (f"![heatmaps](figures/heatmaps_{tag}.png)\n" if hm else "") + f"![errors](figures/errors_{tag}.png)\n\n"
                      + df_to_md(err_table) + "\nMann-Whitney p-values: " + ", ".join(f"{k}={v:.3g}" for k, v in err_tests.items()) + "\n")
            tables[f"errors_{tag}"] = err_table
            if eda_path.exists() and any(exp_dir.glob("checkpoints/*.pt")):
                eda_df, eda_figs = eda_slides(exp_dir, tag, eda_path, args.slide_dir, fig_dir, args.tumour_threshold, args.top_k, device)
                eda_frames.append(eda_df.assign(encoder=encoder, method=exp_dir.name))
                figs += eda_figs
                md.append(f"### Attention vs annotation on EDA slides\n\n![eda](figures/eda_slides_{tag}.png)\n\n" + df_to_md(eda_df) + "\n")
        if curves:
            figs.append(stability_figure(curves, encoder, fig_dir))
            md.append(f"## Attention stability, {encoder}\n\n![stability](figures/stability_{encoder}.png)\n")

    stab = pd.DataFrame(stab_rows)
    md.append("## Attention stability summary\n\nEpoch columns compare the first snapshot with the final one; seed columns compare final attention between seeds on the same fold (top-k = top 1%, at least 10 patches).\n\n" + df_to_md(stab))
    tables["attention_stability"] = stab
    if eda_frames:
        tables["eda_slides"] = pd.concat(eda_frames)

    summaries = [pd.read_csv(p) for p in (Path(args.baselines), mil_dir / "summary.csv") if p.exists()]
    if Path(args.public).exists() and summaries:
        cvp, stats, path = cv_vs_public(args.public, summaries, fig_dir)
        figs.append(path)
        tables["cv_vs_public"] = cvp
        res["cv_vs_public"] = stats
        md.append("## CV vs public leaderboard\n\n![cv vs public](figures/cv_vs_public.png)\n\n" + df_to_md(cvp) + f"\n{stats}\n")

    (out_dir / "analysis.md").write_text("\n".join(md))
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=2, default=float))
    print("\n".join(md))
    wandb_login()
    log_to_wandb(cfg["wandb"]["project"], "mil-analysis", figs, tables, job_type="analysis")


if __name__ == "__main__":
    main()
