"""Training one MIL model on one split: batch size 1, a fixed epoch budget, no early stopping.

The validation fold is only scored (per-epoch curves for W&B), never used to pick an epoch,
so the OOF predictions stay unbiased.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .models import MIL_MODELS


def pick_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def feature_stats(bags, idx, per_slide=256):
    """Per-dimension mean/std from a random subset of the training slides' patches."""
    xs = []
    for i in idx:
        b = bags[i]
        sel = torch.randperm(len(b), device=b.device)[:per_slide]
        xs.append(b[sel].float())
    x = torch.cat(xs)
    return x.mean(0), x.std(0).clamp_min(1e-6)


@torch.no_grad()
def predict_logits(model, bags, idx, mu, sd, device):
    model.eval()
    return torch.stack([model((bags[i].to(device).float() - mu) / sd)["logit"] for i in idx]).float().cpu()


def safe_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")


def fit_mil(bags, y, tr_idx, va_idx, te_idx, model_cfg, train_cfg, seed, device, log=None, save_path=None):
    """Train on tr_idx, return probabilities for va_idx and te_idx (te_idx may be empty).

    bags: list of (N_i, D) float16 tensors for train + test slides; y: labels for the train slides.
    log(epoch, metrics) is called once per epoch.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    epochs, max_patches = train_cfg["epochs"], train_cfg.get("max_patches")

    if train_cfg.get("standardize", True):
        mu, sd = (t.to(device) for t in feature_stats(bags, tr_idx))
    else:
        mu, sd = torch.zeros((), device=device), torch.ones((), device=device)
    params = {k: v for k, v in model_cfg.items() if k not in ("name", "model")}
    model = MIL_MODELS[model_cfg["model"]](in_dim=bags[0].shape[1], **params).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    y_va = y[va_idx]

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(tr_idx)
        losses, logits = [], []
        for i in order:
            x = bags[i]
            if max_patches and len(x) > max_patches:
                x = x[torch.randperm(len(x), device=x.device)[:max_patches]]
            x = (x.to(device, non_blocking=True).float() - mu) / sd
            out = model(x)
            loss = model.loss(out, yt[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            logits.append(out["logit"].detach())
        sched.step()
        if log is not None and (epoch + 1) % train_cfg.get("eval_every", 1) == 0:
            va_logits = predict_logits(model, bags, va_idx, mu, sd, device)
            log(epoch, {
                "train_loss": torch.stack(losses).mean().item(),
                "train_auc": safe_auc(y[order], torch.stack(logits).float().cpu().numpy()),
                "val_loss": F.binary_cross_entropy_with_logits(va_logits, torch.as_tensor(y_va, dtype=torch.float32)).item(),
                "val_auc": safe_auc(y_va, va_logits.numpy()),
                "lr": sched.get_last_lr()[0],
            })

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "model_cfg": model_cfg}, save_path)
    p_va = torch.sigmoid(predict_logits(model, bags, va_idx, mu, sd, device)).numpy()
    p_te = torch.sigmoid(predict_logits(model, bags, te_idx, mu, sd, device)).numpy() if len(te_idx) else None
    return p_va, p_te
