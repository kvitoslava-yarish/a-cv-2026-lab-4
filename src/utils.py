import os
import random
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import wandb
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def df_to_md(df, digits=4):
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


@contextmanager
def track_resources():
    stats = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield stats
    stats["time_s"] = time.perf_counter() - t0
    stats["peak_rss_mb"] = peak_rss_mb()
    stats["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0


def wandb_login():
    key = os.environ.get("WANDB_API_KEY")
    if not key:
        try:
            from kaggle_secrets import UserSecretsClient

            key = UserSecretsClient().get_secret("WANDB_API_KEY")
        except Exception:
            key = None
    if key:
        wandb.login(key=key)
    elif os.environ.get("WANDB_MODE") not in ("offline", "disabled"):
        print("WANDB_API_KEY not found (attach the Kaggle secret to this notebook), logging offline; upload later with `wandb sync wandb/offline-run-*`")
        os.environ["WANDB_MODE"] = "offline"


def log_to_wandb(project, name, figures, tables, summary=None, job_type="eda"):
    run = wandb.init(project=project, name=name, job_type=job_type)
    run.log({Path(p).stem: wandb.Image(str(p)) for p in figures})
    run.log({k: wandb.Table(dataframe=v) for k, v in tables.items()})
    if summary:
        run.summary.update(summary)
    run.finish()
