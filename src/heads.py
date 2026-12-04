import logging
import warnings

import lightning as L
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .models import LogisticRegression

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*GPU available but not used.*")
warnings.filterwarnings("ignore", ".*LeafSpec.*")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)


def _loader(x, y):
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(ds, batch_size=len(ds))


def fit_lr(x_tr, y_tr, x_va, y_va, x_te, cfg, seed, logger=None):
    scaler = StandardScaler().fit(x_tr)
    x_tr, x_va, x_te = (scaler.transform(a).astype(np.float32) for a in (x_tr, x_va, x_te))
    L.seed_everything(seed, workers=True, verbose=False)
    model = LogisticRegression(x_tr.shape[1], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    trainer = L.Trainer(
        max_epochs=cfg["epochs"],
        accelerator="cpu",
        logger=logger if logger is not None else False,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=True,
    )
    trainer.fit(model, _loader(x_tr, y_tr), _loader(x_va, y_va))
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(torch.from_numpy(x_va))).numpy()
        p_te = torch.sigmoid(model(torch.from_numpy(x_te))).numpy()
    return p_va, p_te


def fit_rf(x_tr, y_tr, x_va, y_va, x_te, cfg, seed, logger=None):
    model = RandomForestClassifier(**cfg, random_state=seed, n_jobs=-1).fit(x_tr, y_tr)
    return model.predict_proba(x_va)[:, 1], model.predict_proba(x_te)[:, 1]


def fit_random(x_tr, y_tr, x_va, y_va, x_te, cfg, seed, logger=None):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, len(x_va)).astype(float), rng.integers(0, 2, len(x_te)).astype(float)


HEADS = {"lr": fit_lr, "rf": fit_rf, "random": fit_random}
