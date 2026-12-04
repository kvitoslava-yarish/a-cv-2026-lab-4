import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.functional.classification import binary_auroc


class LogisticRegression(L.LightningModule):
    def __init__(self, in_dim, lr=1e-2, weight_decay=1e-2):
        super().__init__()
        self.save_hyperparameters()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)

    def _step(self, batch, stage):
        x, y = batch
        logits = self(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True)
        self.log(f"{stage}_auc", binary_auroc(logits, y.long()), on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
