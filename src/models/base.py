import torch.nn.functional as F
from torch import nn


class MILModel(nn.Module):
    """A bag classifier: forward(x) takes the (N, D) patch features of one slide.

    forward returns a dict with at least "logit" (a scalar tensor) and, for attention models,
    "attention" (N,), the weights used for heat-maps. Models with extra objectives (instance
    losses, several streams) override `loss`.
    """

    def loss(self, out, y):
        return F.binary_cross_entropy_with_logits(out["logit"], y)
