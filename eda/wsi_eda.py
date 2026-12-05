import argparse
import json
from pathlib import Path

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from eda.competition_eda import embed_2d
from eda.encoders import build_encoders, encode
from eda.wsi import (
    TileDataset,
    download,
    read_annotations,
    read_window,
    slide_center,
    slide_mpp,
    thumbnail,
    tile_grid,
    tissue_mask,
    tumour_mask,
)
from src.metrics import safe_auc
from src.utils import df_to_md, load_config, log_to_wandb, wandb_login

CENTERS = {0: "Radboud", 1: "Utrecht"}


def crop_box(mask, margin=20):
    ys, xs = np.nonzero(mask)
    return slice(max(ys.min() - margin, 0), ys.max() + margin), slice(max(xs.min() - margin, 0), xs.max() + margin)


def overview_figure(name, thumb, tissue, tumour, coords, tfrac, patch0, scale, thr, path):
    grid = thumb.copy()
    p = max(1, int(round(patch0 / scale)))
    for (x, y), t in zip(coords, tfrac):
        x1, y1 = int(x / scale), int(y / scale)
        if t >= thr:
            cv2.rectangle(grid, (x1, y1), (x1 + p - 1, y1 + p - 1), (255, 0, 0), -1)
        else:
            cv2.rectangle(grid, (x1, y1), (x1 + p - 1, y1 + p - 1), (0, 0, 255), 1)
    grid = cv2.addWeighted(thumb, 0.4, grid, 0.6, 0)
    ann = thumb.copy()
    contours, _ = cv2.findContours(tumour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ann, contours, -1, (0, 200, 0), 3)
    box = crop_box(tissue)
    panels = [(thumb, "thumbnail"), (tissue * 255, "tissue mask"), (grid, f"patch grid ({len(coords)} tiles, red = tumour)"), (ann, "tumour annotation")]
    fig, axes = plt.subplots(1, 4, figsize=(24, 7))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img[box], cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{name} ({CENTERS[slide_center(name)]})")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def poly_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def zoom_figure(slide, name, polys, coords, patch0, mags, path):
    if polys["tumour"]:
        center = max(polys["tumour"], key=poly_area).mean(0)
    else:
        center = coords[len(coords) // 2] + patch0 / 2
    mpp0 = slide_mpp(slide)
    fig, axes = plt.subplots(1, len(mags), figsize=(5 * len(mags), 5.4))
    for ax, mag in zip(axes, mags):
        ds = (10 / mag) / mpp0
        img, top_left = read_window(slide, center, ds)
        for xy in polys["tumour"]:
            cv2.polylines(img, [np.round((xy - top_left) / ds).astype(np.int32)], True, (0, 200, 0), 2)
        ax.imshow(img)
        ax.set_title(f"{mag}x ({10 / mag:.2f} um/px)")
        ax.axis("off")
    fig.suptitle(f"{name}: magnification pyramid around {'largest tumour' if polys['tumour'] else 'tissue'}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def process_slide(name, cfg, encoders, device, fig_dir, feat_files):
    import openslide

    path, xml = download(name, cfg["slide_dir"])
    slide = openslide.OpenSlide(str(path))
    thumb, scale = thumbnail(slide, cfg["mask_downsample"])
    tissue = tissue_mask(thumb)
    polys = read_annotations(xml)
    tumour = tumour_mask(polys, tissue.shape, scale)
    coords, tfrac, patch0 = tile_grid(slide, tissue, tumour, scale, cfg["min_tissue"])
    print(f"{name}: {len(coords)} tiles, {(tfrac >= cfg['tumour_threshold']).sum()} tumour, patch_size_level0={patch0}")
    overview_figure(name, thumb, tissue, tumour, coords, tfrac, patch0, scale, cfg["tumour_threshold"], fig_dir / f"wsi_overview_{name}.png")
    zoom_figure(slide, name, polys, coords, patch0, cfg["magnifications"], fig_dir / f"wsi_zoom_{name}.png")

    loader = DataLoader(TileDataset(path, coords, patch0), batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    feats = encode(loader, encoders, device)
    for enc, x in feats.items():
        with h5py.File(feat_files[enc], "a") as f:
            if name in f:
                del f[name]
            g = f.create_group(name)
            g.create_dataset("features", data=x)
            g.create_dataset("coords", data=coords)
            g.create_dataset("tumour_frac", data=tfrac)
            g.attrs.update(patch_size_level0=patch0, center=slide_center(name), label=int(name.startswith("tumor")), mpp=slide_mpp(slide))
    if cfg.get("delete_slides"):
        path.unlink()


def load_patches(path, thr, max_tumour, max_normal, seed=0):
    rng = np.random.default_rng(seed)
    xs, rows, slide_rows = [], [], []
    with h5py.File(path, "r") as f:
        for name in sorted(f):
            g = f[name]
            t = g["tumour_frac"][:]
            tum, nor = np.flatnonzero(t >= thr), np.flatnonzero(t == 0)
            idx = np.sort(np.r_[rng.permutation(tum)[:max_tumour], rng.permutation(nor)[:max_normal]])
            xs.append(g["features"][idx].astype(np.float32))
            rows.append(pd.DataFrame({"slide": name, "center": g.attrs["center"], "tumour": (t[idx] >= thr).astype(int)}))
            slide_rows.append({
                "slide": name,
                "center": CENTERS[int(g.attrs["center"])],
                "label": "tumour" if g.attrs["label"] else "normal",
                "mpp": float(g.attrs["mpp"]),
                "patch_size_level0": int(g.attrs["patch_size_level0"]),
                "n_tiles": len(t),
                "n_tumour_tiles": len(tum),
                "tumour_tile_frac": len(tum) / len(t),
                "n_ambiguous_tiles": int(((t > 0) & (t < thr)).sum()),
            })
    return np.concatenate(xs), pd.concat(rows, ignore_index=True), pd.DataFrame(slide_rows)


def loso_auc(x, y, groups):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    by_slide = min(len(np.unique(groups[y == c])) for c in (0, 1)) >= 2
    cv = GroupKFold(len(np.unique(groups))) if by_slide else StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(model, x, y, cv=cv, groups=groups if by_slide else None, method="predict_proba")[:, 1]
    return safe_auc(y, p)


def analyse_encoder(enc, path, cfg, fig_dir):
    x, meta, slides = load_patches(path, cfg["tumour_threshold"], cfg["max_tumour_per_slide"], cfg["max_normal_per_slide"])
    y, center, slide = meta.tumour.values, meta.center.values, meta.slide.values
    tumour_slides = meta[meta.slide.str.startswith("tumor")]
    xt = x[meta.slide.str.startswith("tumor").values]
    xs = StandardScaler().fit_transform(x)
    sub = np.random.default_rng(0).choice(len(x), min(5000, len(x)), replace=False)
    normal = y == 0
    res = {
        "encoder": enc,
        "n_patches": len(x),
        "tumour_auc_all_slides": loso_auc(x, y, slide),
        "tumour_auc_within_tumour_slides": loso_auc(xt, tumour_slides.tumour.values, tumour_slides.slide.values),
        "tumour_silhouette": float(silhouette_score(xs[sub], y[sub], metric="cosine")) if len(np.unique(y[sub])) == 2 else float("nan"),
        "center_auc_normal_patches": loso_auc(x[normal], center[normal], slide[normal]),
        "center_silhouette": float(silhouette_score(xs[sub], center[sub], metric="cosine")),
    }

    emb, emb_name = embed_2d(xs)
    order = np.argsort(y)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    axes[0].scatter(emb[order, 0], emb[order, 1], c=np.where(y[order] == 1, "tab:red", "lightgray"), s=3)
    axes[0].set_title(f"{enc} {emb_name}: tumour (red) vs normal")
    for c, cname in CENTERS.items():
        m = center == c
        axes[1].scatter(emb[m, 0], emb[m, 1], s=3, alpha=0.5, label=cname)
    axes[1].set_title(f"{enc} {emb_name}: center")
    axes[1].legend(markerscale=5)
    for s in np.unique(slide):
        m = slide == s
        axes[2].scatter(emb[m, 0], emb[m, 1], s=3, alpha=0.5, label=s)
    axes[2].set_title(f"{enc} {emb_name}: slide")
    axes[2].legend(markerscale=5)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(fig_dir / f"wsi_patch_embedding_{enc}.png", dpi=110)
    plt.close(fig)
    return res, slides


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eda_wsi.yaml")
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)

    out_dir = Path(cfg["out_dir"])
    fig_dir, res_dir, feat_dir = out_dir / "figures", out_dir / "results", Path(cfg["features_dir"])
    for d in (fig_dir, res_dir, feat_dir):
        d.mkdir(parents=True, exist_ok=True)
    feat_files = {enc: feat_dir / f"features_{enc}.h5" for enc in cfg["encoders"]}

    if not args.analysis_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoders = build_encoders(cfg["encoders"], device)
        for name in cfg["slides"]:
            process_slide(name, cfg, encoders, device, fig_dir, {k: feat_files[k] for k in encoders})

    rows, slides = [], None
    for path in sorted(feat_dir.glob("features_*.h5")):
        res, slides = analyse_encoder(path.stem.removeprefix("features_"), path, cfg, fig_dir)
        rows.append(res)
    enc_df = pd.DataFrame(rows)
    md = "# WSI EDA on original CAMELYON-16 training slides (auto-generated)\n\n## Slides\n\n" + df_to_md(slides)
    md += "\n## Encoder comparison on patch features\n\n" + df_to_md(enc_df) + "\n"
    md += "\n".join(f"![{n}](../figures/wsi_overview_{n}.png)\n![{n} zoom](../figures/wsi_zoom_{n}.png)" for n in cfg["slides"])
    md += "\n" + "\n".join(f"![{e}](../figures/wsi_patch_embedding_{e}.png)" for e in enc_df.encoder)
    (res_dir / "wsi_eda.md").write_text(md + "\n")
    (res_dir / "wsi_eda.json").write_text(json.dumps({"slides": slides.to_dict(orient="records"), "encoders": rows}, indent=2, default=float))
    print(md)

    wandb_login()
    log_to_wandb(cfg["wandb_project"], "wsi-eda", sorted(fig_dir.glob("wsi_*.png")), {"slides": slides, "encoders": enc_df})


if __name__ == "__main__":
    main()
