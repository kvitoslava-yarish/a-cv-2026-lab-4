from pathlib import Path

import pandas as pd
import wandb

from .evaluation import comparison_table, summarize_run
from .utils import df_to_md


def save_outputs(exp_dir, sub_path, fold_rows, oof_frames, test_frames, test, agg="mean"):
    exp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(exp_dir / "fold_metrics.csv", index=False)
    pd.concat(oof_frames).to_csv(exp_dir / "oof.csv", index=False)
    test_preds = pd.concat(test_frames)
    test_preds.to_csv(exp_dir / "test_preds.csv", index=False)
    sub = test_preds.groupby("slide_id", as_index=False).pred.agg(agg).rename(columns={"pred": "target"})
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    test[["slide_id"]].merge(sub, on="slide_id").to_csv(sub_path, index=False)


def summarize(result_dirs, out_dir, n_boot=2000, wandb_cfg=None, name="summary"):
    """Summary table and paired comparisons over every run under result_dirs, written to out_dir.

    summary.{csv,md}: one row per (encoder, method). comparison.{csv,md}: every run against the
    best one and UNI against ResNet-50 for each method (see src/evaluation.py).
    """
    runs = {}
    for d in result_dirs:
        for path in sorted(Path(d).glob("*/*/fold_metrics.csv")):
            runs[f"{path.parent.parent.name}/{path.parent.name}"] = (pd.read_csv(path), pd.read_csv(path.parent / "oof.csv"))
    summary = pd.DataFrame([summarize_run(fm, oof) for fm, oof in runs.values()])
    summary = summary.sort_values(["encoder", "auc_mean"], ascending=[True, False])
    comparison = comparison_table(runs, summary, n_boot)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for df, stem in [(summary, "summary"), (comparison, "comparison")]:
        df.to_csv(out_dir / f"{stem}.csv", index=False)
        (out_dir / f"{stem}.md").write_text(df_to_md(df))
    print(df_to_md(summary))
    print(df_to_md(comparison))
    if wandb_cfg:
        run = wandb.init(project=wandb_cfg["project"], name=name, job_type="summary")
        run.log({"summary": wandb.Table(dataframe=summary), "comparison": wandb.Table(dataframe=comparison)})
        run.finish()
    return summary, comparison
