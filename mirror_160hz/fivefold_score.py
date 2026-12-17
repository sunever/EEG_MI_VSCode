"""Reproduce the report's metrics from paired, per-subject confusion counts."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ["p_right", "fusion_side", "direct", "mirror", "mirror_side"]
KEYS = ["seed", "fold", "subject"]
PAIRS = [(0, 1), (0, 2), (2, 3), (0, 3), (3, 4), (1, 4), (0, 4)]


def confusion_counts(df):
    if df.duplicated(["seed", "sample_id"]).any() or not df.label.isin([0, 1]).all():
        raise ValueError("Duplicate test trial or invalid label")
    rows = []
    for method in METHODS:
        if not df[method].between(0, 1).all():
            raise ValueError(method)
        pred = (df[method] >= 0.5).astype(int)
        matrix = pd.crosstab([df[k] for k in KEYS], 2 * df.label + pred).reindex(
            columns=range(4), fill_value=0
        )
        matrix.columns = ["LL", "LR", "RL", "RR"]
        rows.append(matrix.reset_index().assign(method=method))
    return pd.concat(rows, ignore_index=True)


def summarize(df, out):
    out.mkdir(parents=True, exist_ok=True)
    if (
        set(df.method) != set(METHODS)
        or set(df.seed) != {2026, 2027, 2028}
        or set(df.fold) != set(range(1, 6))
        or df.duplicated(KEYS + ["method"]).any()
        or df.subject.nunique() != 106
        or len(df) != 106 * 3 * len(METHODS)
        or df.groupby("subject").fold.nunique().max() != 1
    ):
        raise ValueError("Expected paired five-fold counts, 106 subjects, three seeds")
    a, b, c, d = [df[k] for k in ["LL", "LR", "RL", "RR"]]
    n = a + b + c + d
    if (
        min((a + b).min(), (c + d).min()) <= 0
        or not n.groupby([df.seed, df.method]).sum().eq(4767).all()
    ):
        raise ValueError("Missing class or trial")
    counts = (
        df.assign(left=a + b, right=c + d)
        .groupby("subject")[["left", "right"]]
        .nunique()
    )
    if counts.max().max() != 1:
        raise ValueError("Inconsistent class counts across models or seeds")
    scores = df.assign(
        BA=(a / (a + b) + d / (c + d)) / 2,
        Macro_F1=a / (2 * a + b + c) + d / (2 * d + b + c),
        Accuracy=(a + d) / n,
        recall_L=a / (a + b),
        recall_R=d / (c + d),
    )
    metrics = ["BA", "Macro_F1", "Accuracy", "recall_L", "recall_R"]
    for group, name in [([], "summary"), (["seed"], "by_seed"), (["fold"], "by_fold")]:
        tab = scores.groupby(group + ["method"], sort=False)[metrics].mean() * 100
        tab.to_csv(out / (name + ".csv"), float_format="%.6f")
        if not group:
            print(tab.round(4))
    # Resample people, not trials or independent copies of the same person per seed.
    ba = scores.groupby(["subject", "method"]).BA.mean().unstack() * 100
    samples = np.random.default_rng(2026).integers(0, len(ba), size=(20000, len(ba)))
    rows = []
    for i, j in PAIRS:
        ref, method = METHODS[i], METHODS[j]
        delta = (ba[method] - ba[ref]).round(11).to_numpy()
        lo, hi = np.percentile(delta[samples].mean(1), [2.5, 97.5])
        rows.append(
            [
                ref,
                method,
                delta.mean(),
                lo,
                hi,
                (delta > 0).sum(),
                (delta == 0).sum(),
                (delta < 0).sum(),
            ]
        )
    pd.DataFrame(
        rows,
        columns=["reference", "method", "delta_pp", "lo", "hi", "win", "tie", "loss"],
    ).to_csv(out / "paired.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", type=Path, default=ROOT / "fivefold_results/counts.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/reference_check")
    args = ap.parse_args()
    summarize(pd.read_csv(args.counts), args.out)
