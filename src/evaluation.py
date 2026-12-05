"""Summaries of per-fold results and paired comparisons between runs.

A run is one (encoder, method): its fold_metrics.csv and oof.csv.
All runs share the same fixed folds, so two runs can be compared split by split.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .metrics import compute_metrics

NON_METRIC = {"encoder", "method", "seed", "scheme", "repeat", "fold", "time_s", "peak_rss_mb", "peak_gpu_mb"}


def with_scheme(df):
    """Results written before repeated CV and LOCO had one CV split and no scheme column."""
    if "scheme" not in df:
        df = df.assign(scheme="cv", repeat=0)
    return df


def fold_aucs(fm, scheme="cv"):
    """Seed-averaged AUC per (repeat, fold)."""
    return fm[fm.scheme == scheme].groupby(["repeat", "fold"]).auc.mean()


def averaged_oof(oof, scheme="cv"):
    """One prediction per slide: the mean over seeds and CV repeats."""
    o = oof[oof.scheme == scheme]
    return o.groupby(["slide_id", "label", "center"], as_index=False).pred.mean().sort_values("slide_id", ignore_index=True)


def summarize_run(fm, oof):
    fm, oof = with_scheme(fm), with_scheme(oof)
    cv = fm[fm.scheme == "cv"]
    avg = averaged_oof(oof)
    oof_m = compute_metrics(avg.label, avg.pred, avg.center)
    metric_cols = [c for c in fm.columns if c not in NON_METRIC and c != "auc" and not c.startswith("auc_c")]
    row = {
        "encoder": fm.encoder.iloc[0],
        "method": fm.method.iloc[0],
        "n_splits": cv.groupby(["repeat", "fold"]).ngroups,
        "auc_mean": cv.auc.mean(),
        "auc_std_folds": fold_aucs(fm).std(),
        "auc_std_repeats": cv.groupby("repeat").auc.mean().std(),
        "auc_std_seeds": cv.groupby("seed").auc.mean().std(),
        **{c: cv[c].mean() for c in metric_cols},
        **{f"oof_{k}": v for k, v in oof_m.items() if k == "auc" or k.startswith("auc_c")},
    }
    loco = fm[fm.scheme == "loco"]
    if len(loco):
        per_center = loco.groupby("fold").auc.mean()
        row.update({f"loco_auc_val_c{c}": v for c, v in per_center.items()})
        row["loco_auc_mean"] = per_center.mean()
    row["fit_time_s"] = cv.time_s.mean()
    row["peak_rss_mb"] = fm.peak_rss_mb.max()
    if "peak_gpu_mb" in fm:
        row["peak_gpu_mb"] = fm.peak_gpu_mb.max()
    return row


def corrected_ttest(d, test_train_ratio):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-split differences.

    Training sets of different folds overlap, so the splits are not independent and the
    plain t-test is overconfident. The correction inflates the variance by n_val / n_train.
    """
    d = np.asarray(d, dtype=float)
    j = len(d)
    se = np.sqrt((1 / j + test_train_ratio) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    return se, t, 2 * stats.t.sf(abs(t), j - 1)


def paired_bootstrap(y, pa, pb, n_boot=2000, seed=0):
    """CI of AUC(pa) - AUC(pb) on the same slides, resampling positives and negatives separately."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs[b] = roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i])
    return np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), float((diffs > 0).mean())


def _oof_pair(a, b, scheme):
    oa, ob = averaged_oof(a, scheme), averaged_oof(b, scheme)
    if len(oa) == 0 or len(ob) == 0:
        return None
    assert (oa.slide_id.values == ob.slide_id.values).all(), "runs cover different slides"
    return oa.label.values, oa.pred.values, ob.pred.values


def compare(run_a, run_b, n_boot=2000):
    """Paired comparison of two runs, each a (fold_metrics, oof) pair: a - b.

    - delta_cv, se, t, p: per-split CV AUC differences with the corrected t-test.
    - delta_oof and its CI, p_a_better: paired bootstrap over slides on the averaged OOF predictions.
    - delta_loco and its CI: the same bootstrap on leave-one-center-out OOF predictions.
    """
    (fa, oa), (fb, ob) = [tuple(map(with_scheme, r)) for r in (run_a, run_b)]
    # A screening run may use fewer CV repeats than a full one: compare on the repeats both have.
    repeats = set(fa[fa.scheme == "cv"].repeat) & set(fb[fb.scheme == "cv"].repeat)
    assert repeats, "runs share no CV repeat"
    keep = lambda df: df[(df.scheme != "cv") | df.repeat.isin(repeats)]
    fa, oa, fb, ob = map(keep, (fa, oa, fb, ob))
    da, db = fold_aucs(fa), fold_aucs(fb)
    assert da.index.equals(db.index), "runs use different CV splits"
    d = da - db
    n_folds = d.index.get_level_values("fold").nunique()
    se, t, p = corrected_ttest(d.values, 1 / (n_folds - 1))
    out = {"n_splits": len(d), "delta_cv": d.mean(), "se": se, "t": t, "p": p, "splits_won": f"{int((d > 0).sum())}/{len(d)}"}

    y, pa, pb = _oof_pair(oa, ob, "cv")
    lo, hi, p_better = paired_bootstrap(y, pa, pb, n_boot)
    out.update({"delta_oof": roc_auc_score(y, pa) - roc_auc_score(y, pb), "ci_lo": lo, "ci_hi": hi, "p_a_better": p_better})
    loco = _oof_pair(oa, ob, "loco")
    if loco is not None:
        y, pa, pb = loco
        lo, hi, _ = paired_bootstrap(y, pa, pb, n_boot)
        out.update({"delta_loco": roc_auc_score(y, pa) - roc_auc_score(y, pb), "loco_ci_lo": lo, "loco_ci_hi": hi})
    return out


def comparison_table(runs, summary, n_boot=2000):
    """Every run against the best run by CV AUC, and UNI against ResNet-50 for each method.

    The best run is picked on the same folds it is compared on, so the "vs best" p-values
    are optimistic for the best run (winner's curse). Read them as a screen for ties,
    not as a test of the winner.
    """
    ranked = summary[summary.encoder != "none"].sort_values("auc_mean", ascending=False)
    best = f"{ranked.encoder.iloc[0]}/{ranked.method.iloc[0]}"
    pairs = [("vs best", best, k) for k in runs if k != best]
    methods = {k.split("/", 1)[1] for k in runs}
    pairs += [("encoder", f"uni/{m}", f"resnet50/{m}") for m in sorted(methods) if f"uni/{m}" in runs and f"resnet50/{m}" in runs]
    rows = [{"kind": kind, "a": a, "b": b, **compare(runs[a], runs[b], n_boot)} for kind, a, b in pairs]
    return pd.DataFrame(rows)
