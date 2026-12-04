import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def sens_at_spec(y, p, spec=0.95):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= 1 - spec].max())


def compute_metrics(y, p, center=None):
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 0, 1)
    pred = (p >= 0.5).astype(int)
    m = {
        "auc": safe_auc(y, p),
        "ap": float(average_precision_score(y, p)),
        "sens@spec95": sens_at_spec(y, p),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
    }
    if center is not None:
        center = np.asarray(center)
        for c in np.unique(center):
            m[f"auc_c{c}"] = safe_auc(y[center == c], p[center == c])
    return m
