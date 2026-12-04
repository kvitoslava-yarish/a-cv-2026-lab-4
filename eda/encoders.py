import os

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ResNet50Trunc(nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.body(x)).flatten(1)


def hf_token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None
    return token


def load_uni():
    import timm
    from huggingface_hub import login

    token = hf_token()
    if token:
        login(token=token)
    return timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True)


def build_encoders(names, device):
    builders = {"resnet50": ResNet50Trunc, "uni": load_uni}
    encoders = {}
    for name in names:
        try:
            encoders[name] = builders[name]().eval().to(device)
        except Exception as e:
            print(f"skipping encoder {name}: {e}")
    return encoders


@torch.no_grad()
def encode(loader, encoders, device):
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = {k: [] for k in encoders}
    for x in tqdm(loader, desc="encoding"):
        x = (x.to(device, non_blocking=True).float() / 255 - mean) / std
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            for k, model in encoders.items():
                out[k].append(model(x).float().cpu().numpy().astype(np.float16))
    return {k: np.concatenate(v) for k, v in out.items()}
