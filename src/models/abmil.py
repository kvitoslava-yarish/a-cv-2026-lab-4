import torch
from torch import nn

from .base import MILModel


class ABMIL(MILModel):
    """Attention-based MIL (Ilse et al., 2018), gated variant by default.

        h_k = ReLU(W_1 x_k)
        u_k = w^T (tanh(V h_k) * sigmoid(U h_k))      gated; plain: w^T tanh(V h_k)
        a_k = softmax_k(u_k),  z = sum_k a_k h_k,  logit = c^T z
    """

    def __init__(self, in_dim, hidden=256, attn_dim=128, dropout=0.25, gated=True):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_v = nn.Linear(hidden, attn_dim)
        self.attn_u = nn.Linear(hidden, attn_dim) if gated else None
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.fc(x)
        u = torch.tanh(self.attn_v(h))
        if self.attn_u is not None:
            u = u * torch.sigmoid(self.attn_u(h))
        u = self.attn_w(u).squeeze(-1)
        a = torch.softmax(u, dim=0)
        z = a @ h
        return {"logit": self.classifier(z).squeeze(-1), "attention": a, "attention_logits": u}
