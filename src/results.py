import pandas as pd

from .metrics import compute_metrics
from .utils import df_to_md

RUN_COLS = ("encoder", "method", "seed", "fold", "time_s", "peak_rss_mb", "peak_gpu_mb")


def save_outputs(exp_dir, sub_path, fold_rows, oof_frames, test_frames, test, agg="mean"):
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(exp_dir / "fold_metrics.csv", index=False)
    pd.concat(oof_frames).to_csv(exp_dir / "oof.csv", index=False)
    test_preds = pd.concat(test_frames)
    test_preds.to_csv(exp_dir / "test_preds.csv", index=False)
    sub = test_preds.groupby("slide_id", as_index=False).pred.agg(agg).rename(columns={"pred": "target"})
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    test[["slide_id"]].merge(sub, on="slide_id").to_csv(sub_path, index=False)


def summarize(out_dir):
    rows = []
    for path in sorted(out_dir.glob("*/*/fold_metrics.csv")):
        fm, oof = pd.read_csv(path), pd.read_csv(path.parent / "oof.csv")
        avg = oof.groupby(["slide_id", "label", "center"], as_index=False).pred.mean()
        metric_cols = [c for c in fm.columns if c not in RUN_COLS and c != "auc"]
        rows.append({
            "encoder": fm.encoder[0],
            "method": fm.method[0],
            "auc_mean": fm.auc.mean(),
            "auc_std_folds": fm.auc.std(),
            "auc_std_seeds": fm.groupby("seed").auc.mean().std(),
            **{c: fm[c].mean() for c in metric_cols},
            "oof_auc": compute_metrics(avg.label, avg.pred, avg.center)["auc"],
            "fit_time_s": fm.time_s.mean(),
            "peak_rss_mb": fm.peak_rss_mb.max(),
            "peak_gpu_mb": fm.peak_gpu_mb.max(),
        })
    summary = pd.DataFrame(rows).sort_values(["encoder", "auc_mean"], ascending=[True, False])
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(df_to_md(summary))
    return summary
