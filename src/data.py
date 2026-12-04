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


def make_folds(train, n_folds, seed, path):
    path = Path(path)
    if path.exists():
        folds = pd.read_csv(path)
        if set(folds.slide_id) == set(train.slide_id) and folds.fold.nunique() == n_folds:
            return train.merge(folds[["slide_id", "fold"]], on="slide_id")
    df = train.sort_values("slide_id").reset_index(drop=True)
    strata = df.label.astype(str) + "_" + df.center.astype(str)
    df["fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(skf.split(df, strata)):
        df.loc[idx, "fold"] = k
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["slide_id", "label", "center", "fold"]].to_csv(path, index=False)
    return df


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
