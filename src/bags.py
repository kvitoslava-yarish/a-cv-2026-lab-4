from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class BagStore:
    def __init__(self, path, slide_ids=None, device="cpu"):
        self.device = torch.device(device)
        self.feats, self.coords, self.patch_size = {}, {}, {}
        with h5py.File(path, "r") as f:
            ids = sorted(f) if slide_ids is None else list(slide_ids)
            for s in tqdm(ids, desc=f"loading {Path(path).name}"):
                g = f[s]
                self.feats[s] = torch.from_numpy(g["features"][:].astype(np.float16)).to(self.device)
                self.coords[s] = g["coords"][:]
                self.patch_size[s] = int(g.attrs["patch_size_level0"])
        self.dim = next(iter(self.feats.values())).shape[1]


class BagDataset(Dataset):
    def __init__(self, store, slide_ids, labels):
        self.store, self.ids = store, list(slide_ids)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.store.feats[self.ids[i]], self.labels[i], i


def bag_loader(store, df, shuffle):
    return DataLoader(BagDataset(store, df.slide_id, df.label), batch_size=None, shuffle=shuffle, pin_memory=store.device.type == "cpu" and torch.cuda.is_available())
