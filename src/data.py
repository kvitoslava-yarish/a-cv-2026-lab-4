from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from .paths import feature_path, find


def load_tables(root=None):
    train = pd.read_csv(find("train.csv", root))
    test = pd.read_csv(find("test.csv", root))
    return train, test


def make_folds(train, n_folds, n_repeats, seed, path):
    """Fixed stratified (label x center) K-fold split, repeated n_repeats times.

    Repeat r shuffles with seed + r, so repeat 0 is the original single split.
    The split is written once to `path` and read back on every later run.
    """
    path = Path(path)
    cols = [f"fold_r{r}" for r in range(n_repeats)]
    if path.exists():
        folds = pd.read_csv(path)
        if (
            set(folds.slide_id) == set(train.slide_id)
            and set(cols) <= set(folds.columns)
            and all(folds[c].nunique() == n_folds for c in cols)
        ):
            return train.merge(folds[["slide_id", *cols]], on="slide_id")
    df = train.sort_values("slide_id").reset_index(drop=True)
    strata = df.label.astype(str) + "_" + df.center.astype(str)
    for r, col in enumerate(cols):
        df[col] = -1
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + r)
        for k, (_, idx) in enumerate(skf.split(df, strata)):
            df.loc[idx, col] = k
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["slide_id", "label", "center", *cols]].to_csv(path, index=False)
    return train.merge(df[["slide_id", *cols]], on="slide_id")


def make_splits(train, n_repeats, loco=False):
    """List of (scheme, repeat, fold, val_mask).

    - "cv": every repeat x fold of the fixed folds; test predictions come only from these.
    - "loco": leave one center out, train on one center and validate on the other
      (fold = the held-out center). A stress test for the scanner/stain shift that CV cannot see.
    """
    splits = []
    for r in range(n_repeats):
        col = train[f"fold_r{r}"].values
        splits += [("cv", r, int(k), col == k) for k in np.unique(col)]
    if loco:
        splits += [("loco", 0, int(c), train.center.values == c) for c in np.unique(train.center)]
    return splits


def read_bag(f, slide_id):
    g = f[slide_id]
    return g["features"][:].astype(np.float32), g["coords"][:], int(g.attrs["patch_size_level0"])


def pooled_features(encoder, slide_ids, cache_dir, root=None):
    cache = Path(cache_dir) / f"pooled_{encoder}.npz"
    if not cache.exists():
        ids = sorted(set(slide_ids))
        mean, mx = [], []
        with h5py.File(feature_path(encoder, root), "r") as f:
            for s in tqdm(ids, desc=f"pooling {encoder}"):
                x = f[s]["features"][:].astype(np.float32)
                mean.append(x.mean(0))
                mx.append(x.max(0))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, slide_id=np.array(ids), mean=np.stack(mean), max=np.stack(mx))
    z = np.load(cache)
    pos = {s: i for i, s in enumerate(z["slide_id"])}
    idx = [pos[s] for s in slide_ids]
    mean, mx = z["mean"][idx], z["max"][idx]
    return {"mean": mean, "max": mx, "meanmax": np.concatenate([mean, mx], 1)}


def load_bags(encoder, slide_ids, root=None, dtype=np.float16):
    """Patch features of every slide, in slide_ids order. float16 halves RAM: ~6 GB for all 399 slides."""
    with h5py.File(feature_path(encoder, root), "r") as f:
        return [f[s]["features"][:].astype(dtype) for s in tqdm(slide_ids, desc=f"loading {encoder} bags")]
