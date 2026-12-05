import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_tables, pooled_features
from src.metrics import safe_auc
from src.paths import feature_path
from src.utils import df_to_md, log_to_wandb, wandb_login

CENTERS = {0: "Radboud", 1: "Utrecht"}
LABELS = {0: "normal", 1: "tumour"}
COLORS = {"Radboud": "tab:blue", "Utrecht": "tab:orange", "normal": "tab:green", "tumour": "tab:red", "test": "lightgray"}


def embed_2d(x, seed=0):
    try:
        import umap

        return umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=seed).fit_transform(x), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE

        return TSNE(init="pca", random_state=seed).fit_transform(x), "t-SNE"


def probe_scores(x, y, groups=None, seed=0):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    cv = GroupKFold(5) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(model, x, y, cv=cv, groups=groups, method="predict_proba")[:, 1]


def probe_auc(x, y, groups=None, seed=0):
    return safe_auc(y, probe_scores(x, y, groups, seed))


def label_balance(train, test, res):
    tab = pd.crosstab(train.center.map(CENTERS), train.label.map(LABELS))
    tab["total"] = tab.sum(1)
    tab["tumour_rate"] = tab.tumour / tab.total
    tab["test_slides"] = test.center.map(CENTERS).value_counts()
    tab = tab.reset_index().rename(columns={"center": "center"})
    res["label_balance"] = tab.to_dict(orient="records")
    return "## Label balance per center\n\n" + df_to_md(tab)


def bag_sizes(train, test, fig_dir, res):
    df = pd.concat([train.assign(split="train"), test.assign(split="test", label=-1)])
    df["group"] = np.where(df.split == "test", "test", df.label.map(LABELS))
    df["center_name"] = df.center.map(CENTERS)
    stats = df.groupby(["split", "group", "center_name"]).n_patches.describe()[["count", "mean", "50%", "min", "max"]]
    stats = stats.reset_index().rename(columns={"50%": "median"})

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    bins = np.logspace(np.log10(df.n_patches.min()), np.log10(df.n_patches.max()), 30)
    for g in ["normal", "tumour", "test"]:
        axes[0].hist(df[df.group == g].n_patches, bins=bins, alpha=0.5, label=g, color=COLORS[g])
    for c in CENTERS.values():
        axes[1].hist(df[df.center_name == c].n_patches, bins=bins, alpha=0.5, label=c, color=COLORS[c])
    for ax, title in zip(axes[:2], ["by label", "by center (train+test)"]):
        ax.set_xscale("log")
        ax.set_xlabel("patches per slide")
        ax.set_title(f"Bag size {title}")
        ax.legend()
    keys = [(g, c) for c in CENTERS.values() for g in ["normal", "tumour", "test"]]
    axes[2].boxplot([df[(df.group == g) & (df.center_name == c)].n_patches for g, c in keys], showfliers=True)
    axes[2].set_xticks(range(1, len(keys) + 1), [f"{g}\n{c}" for g, c in keys])
    axes[2].set_yscale("log")
    axes[2].set_title("Bag size by label x center")
    fig.tight_layout()
    fig.savefig(fig_dir / "bag_sizes.png", dpi=120)
    plt.close(fig)

    y, n = train.label.values, train.n_patches.values
    auc_rows = [{"subset": "all", "auc_n_patches": safe_auc(y, n), "mannwhitney_p": mannwhitneyu(n[y == 1], n[y == 0]).pvalue}]
    for c, name in CENTERS.items():
        m = train.center.values == c
        auc_rows.append({"subset": name, "auc_n_patches": safe_auc(y[m], n[m]), "mannwhitney_p": mannwhitneyu(n[m & (y == 1)], n[m & (y == 0)]).pvalue})
    auc_df = pd.DataFrame(auc_rows)
    res["bag_size_stats"] = stats.to_dict(orient="records")
    res["bag_size_auc"] = auc_df.to_dict(orient="records")
    return (
        "## Bag sizes\n\n![bag sizes](../figures/bag_sizes.png)\n\n" + df_to_md(stats)
        + "\n### Bag size as a predictor of the label\n\n" + df_to_md(auc_df)
    )


def sample_patches(encoder, slide_ids, per_slide, data_root, seed=0):
    rng = np.random.default_rng(seed)
    feats, owners = [], []
    with h5py.File(feature_path(encoder, data_root), "r") as f:
        for s in slide_ids:
            ds = f[s]["features"]
            idx = np.sort(rng.choice(ds.shape[0], min(per_slide, ds.shape[0]), replace=False))
            feats.append(ds[idx].astype(np.float32))
            owners += [s] * len(idx)
    return np.concatenate(feats), np.array(owners)


def feature_shift(encoder, train, test, cfg, fig_dir, res):
    all_df = pd.concat([train.assign(split="train"), test.assign(split="test", label=-1)]).reset_index(drop=True)
    x = pooled_features(encoder, list(all_df.slide_id), cfg.cache_dir, cfg.data_root)["mean"]
    center, split, label = all_df.center.values, all_df.split.values, all_df.label.values
    normal = (split == "train") & (label == 0)
    out = {
        "center_auc_slide_all": probe_auc(x, center),
        "center_auc_slide_normal_train": probe_auc(x[normal], center[normal]),
    }
    is_test = (split == "test").astype(int)
    p_test = probe_scores(x, is_test)
    out["train_vs_test_auc"] = safe_auc(is_test, p_test)
    for c, cname in CENTERS.items():
        out[f"train_vs_test_auc_{cname}"] = safe_auc(is_test[center == c], p_test[center == c])

    xs = StandardScaler().fit_transform(x)
    pca = PCA(2, random_state=0).fit_transform(xs)
    emb, emb_name = embed_2d(xs)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for row, (z, name) in enumerate([(pca, "PCA"), (emb, emb_name)]):
        for c, cname in CENTERS.items():
            for sp, mk in [("train", "o"), ("test", "x")]:
                m = (center == c) & (split == sp)
                axes[row, 0].scatter(z[m, 0], z[m, 1], s=14, marker=mk, c=COLORS[cname], label=f"{cname} {sp}", alpha=0.7)
        for g, gm in [("test", split == "test"), ("normal", label == 0), ("tumour", label == 1)]:
            axes[row, 1].scatter(z[gm, 0], z[gm, 1], s=14, c=COLORS[g], label=g, alpha=0.7)
        axes[row, 0].set_title(f"{encoder} slide mean features, {name}, by center")
        axes[row, 1].set_title(f"{encoder} slide mean features, {name}, by label")
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"slide_embedding_{encoder}.png", dpi=120)
    plt.close(fig)

    tr_normal = train[train.label == 0]
    patches, owners = sample_patches(encoder, list(tr_normal.slide_id), cfg.patches_per_slide, cfg.data_root)
    p_center = tr_normal.set_index("slide_id").center.loc[owners].values
    out["center_auc_patch_normal_train"] = probe_auc(patches, p_center, groups=owners)
    out["mean_patch_norm_radboud"] = float(np.linalg.norm(patches[p_center == 0], axis=1).mean())
    out["mean_patch_norm_utrecht"] = float(np.linalg.norm(patches[p_center == 1], axis=1).mean())

    xn, cn = x[normal], center[normal]
    pooled_sd = np.sqrt((xn[cn == 0].var(0) + xn[cn == 1].var(0)) / 2) + 1e-8
    d = (xn[cn == 1].mean(0) - xn[cn == 0].mean(0)) / pooled_sd
    out["frac_dims_abs_d_gt_0.8"] = float((np.abs(d) > 0.8).mean())
    out["median_abs_d"] = float(np.median(np.abs(d)))

    sub = np.random.default_rng(0).choice(len(patches), min(20000, len(patches)), replace=False)
    pemb, pname = embed_2d(StandardScaler().fit_transform(patches[sub]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for c, cname in CENTERS.items():
        m = p_center[sub] == c
        axes[0].scatter(pemb[m, 0], pemb[m, 1], s=2, c=COLORS[cname], label=cname, alpha=0.4)
    axes[0].set_title(f"{encoder} patches from normal train slides, {pname}, by center")
    axes[0].legend(markerscale=5)
    axes[1].hist(d, bins=60, color="gray")
    axes[1].set_title(f"{encoder}: per-dimension Cohen's d (Utrecht - Radboud), normal slides")
    axes[1].set_xlabel("Cohen's d")
    fig.tight_layout()
    fig.savefig(fig_dir / f"center_shift_{encoder}.png", dpi=120)
    plt.close(fig)

    res[f"shift_{encoder}"] = out
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir", default="outputs/cache")
    parser.add_argument("--out-dir", default="eda")
    parser.add_argument("--encoders", nargs="*", default=["resnet50", "uni"])
    parser.add_argument("--patches-per-slide", type=int, default=64)
    parser.add_argument("--wandb-project", default="camelyon16-mil")
    cfg = parser.parse_args()

    fig_dir, res_dir = Path(cfg.out_dir) / "figures", Path(cfg.out_dir) / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    train, test = load_tables(cfg.data_root)
    res = {"n_train": len(train), "n_test": len(test)}

    sections = ["# Competition data EDA (auto-generated)\n", label_balance(train, test, res), bag_sizes(train, test, fig_dir, res)]
    shift_rows = []
    for enc in cfg.encoders:
        shift_rows.append({"encoder": enc, **feature_shift(enc, train, test, cfg, fig_dir, res)})
    shift_df = pd.DataFrame(shift_rows)
    figs = "\n".join(f"![{e} slides](../figures/slide_embedding_{e}.png)\n![{e} shift](../figures/center_shift_{e}.png)" for e in cfg.encoders)
    sections.append("## Feature shift between centers\n\n" + df_to_md(shift_df) + "\n" + figs + "\n")

    (res_dir / "competition_eda.md").write_text("\n".join(sections))
    (res_dir / "competition_eda.json").write_text(json.dumps(res, indent=2, default=float))
    print("\n".join(sections))

    wandb_login()
    tables = {"label_balance": pd.DataFrame(res["label_balance"]), "bag_size_stats": pd.DataFrame(res["bag_size_stats"]), "feature_shift": shift_df}
    log_to_wandb(cfg.wandb_project, "competition-eda", sorted(p for p in fig_dir.glob("*.png") if not p.name.startswith("wsi_")), tables)


if __name__ == "__main__":
    main()
