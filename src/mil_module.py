import logging
import warnings

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import binary_auroc

from .models import MIL_MODELS

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*does not have a deterministic implementation.*")
warnings.filterwarnings("ignore", ".*no `val_dataloader`.*")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)


def attn_entropy(a):
    a = np.clip(np.asarray(a, dtype=np.float64), 1e-12, None)
    return float(-(a * np.log(a)).sum() / np.log(len(a))) if len(a) > 1 else 0.0


class MILModule(L.LightningModule):
    def __init__(self, model, model_cfg, lr, weight_decay, epochs, attn_epochs=()):
        super().__init__()
        self.save_hyperparameters()
        self.model = MIL_MODELS[model](**model_cfg)
        self.train_out, self.val_out, self.val_attn, self.snapshots = [], [], {}, {}

    def forward(self, x):
        return self.model(x.float())

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        out = self(x)
        losses = self.model.loss(out, y)
        losses["slide_bce"] = F.binary_cross_entropy_with_logits(out["logit"].detach(), y)
        for k, v in losses.items():
            self.log(f"train_{k}", v, on_step=False, on_epoch=True, batch_size=1)
        self.train_out.append((out["logit"].detach(), y))
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        x, y, i = batch
        out = self(x)
        self.log("val_slide_bce", F.binary_cross_entropy_with_logits(out["logit"], y), on_step=False, on_epoch=True, batch_size=1)
        self.val_out.append((out["logit"], y))
        self.val_attn[i] = out["attn"].half().cpu()

    def log_auc(self, outs, stage):
        logits, ys = (torch.stack(t) for t in zip(*outs))
        outs.clear()
        if ys.unique().numel() == 2:
            self.log(f"{stage}_auc", binary_auroc(logits, ys.long()))

    def on_train_epoch_end(self):
        self.log_auc(self.train_out, "train")

    def on_validation_epoch_end(self):
        self.log_auc(self.val_out, "val")
        self.log("val_attn_entropy", float(np.mean([attn_entropy(a.float().numpy()) for a in self.val_attn.values()])))
        epoch = self.current_epoch + 1
        if epoch in self.hparams.attn_epochs:
            self.snapshots[epoch] = dict(self.val_attn)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        return [opt], [torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.epochs)]


@torch.no_grad()
def predict(module, store, slide_ids):
    module.eval()
    preds = []
    for s in slide_ids:
        out = module(store.feats[s].to(module.device))
        p = {k: v.float().cpu().numpy() for k, v in out.items() if k != "logit"}
        p["prob"] = float(torch.sigmoid(out["logit"]))
        preds.append(p)
    return preds


def load_module(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    module = MILModule(ckpt["model"], ckpt["model_cfg"], 0.0, 0.0, 1)
    module.model.load_state_dict(ckpt["state_dict"])
    return module.to(device).eval()
