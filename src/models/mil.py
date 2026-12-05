import torch
import torch.nn.functional as F
from torch import nn


def embedding(in_dim, hid_dim, dropout):
    return nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Dropout(dropout))


def two_class_logit(logits):
    return logits[..., 1] - logits[..., 0]


class AttentionPool(nn.Module):
    def __init__(self, dim, attn_dim=128, gated=True, dropout=0.0):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.u = nn.Sequential(nn.Linear(dim, attn_dim), nn.Sigmoid(), nn.Dropout(dropout)) if gated else None
        self.w = nn.Linear(attn_dim, 1)

    def forward(self, h):
        v = self.v(h)
        if self.u is not None:
            v = v * self.u(h)
        a = torch.softmax(self.w(v).squeeze(-1), 0)
        return a @ h, a


class MILModel(nn.Module):
    def loss(self, out, y):
        return {"loss": F.binary_cross_entropy_with_logits(out["logit"], y)}


class ABMIL(MILModel):
    def __init__(self, in_dim, hid_dim=512, attn_dim=128, dropout=0.25, gated=True):
        super().__init__()
        self.embed = embedding(in_dim, hid_dim, dropout)
        self.pool = AttentionPool(hid_dim, attn_dim, gated, dropout)
        self.head = nn.Linear(hid_dim, 1)

    def forward(self, x):
        z, a = self.pool(self.embed(x))
        return {"logit": self.head(z).squeeze(-1), "attn": a}


class DTFD(MILModel):
    def __init__(self, in_dim, hid_dim=512, attn_dim=128, dropout=0.25, n_groups=4, distill="maxmins", n_infer_splits=5):
        super().__init__()
        assert distill in ("maxmins", "maxs", "afs", "random")
        self.n_groups, self.distill, self.n_infer_splits = n_groups, distill, n_infer_splits
        self.embed = embedding(in_dim, hid_dim, dropout)
        self.pool1 = AttentionPool(hid_dim, attn_dim, True, dropout)
        self.head1 = nn.Linear(hid_dim, 2)
        self.pool2 = AttentionPool(hid_dim, attn_dim, True, dropout)
        self.head2 = nn.Linear(hid_dim, 2)

    def instance_probs(self, h, a):
        cam = (a[:, None] * h) @ self.head1.weight.T
        return torch.softmax(cam, 1)[:, 1]

    def select(self, h, z, p):
        if self.distill == "afs":
            return z[None]
        if self.distill == "random":
            return h[torch.randint(len(h), (1,), device=h.device)]
        order = torch.argsort(p, descending=True)
        return h[order[[0, -1]]] if self.distill == "maxmins" else h[order[:1]]

    def split_forward(self, h, perm):
        groups = [g for g in torch.tensor_split(perm, self.n_groups) if len(g)]
        t1_logits, pseudo = [], []
        attn, inst_prob = h.new_zeros(len(h)), h.new_zeros(len(h))
        for idx in groups:
            hk = h[idx]
            z, a = self.pool1(hk)
            p = self.instance_probs(hk, a)
            t1_logits.append(self.head1(z))
            pseudo.append(self.select(hk, z, p))
            attn[idx], inst_prob[idx] = a.detach() / len(groups), p.detach()
        z2, _ = self.pool2(torch.cat(pseudo))
        return {
            "logit": two_class_logit(self.head2(z2)),
            "t1_logit": two_class_logit(torch.stack(t1_logits)),
            "attn": attn,
            "inst_prob": inst_prob,
        }

    def forward(self, x):
        h = self.embed(x)
        if self.training:
            return self.split_forward(h, torch.randperm(len(h), device=h.device))
        gen = torch.Generator().manual_seed(0)
        outs = [self.split_forward(h, torch.randperm(len(h), generator=gen).to(h.device)) for _ in range(self.n_infer_splits)]
        return {k: torch.stack([o[k] for o in outs]).mean(0) for k in ("logit", "attn", "inst_prob")}

    def loss(self, out, y):
        t1 = F.binary_cross_entropy_with_logits(out["t1_logit"], y.expand_as(out["t1_logit"]))
        t2 = F.binary_cross_entropy_with_logits(out["logit"], y)
        return {"loss": t1 + t2, "loss_tier1": t1, "loss_tier2": t2}
