"""Compute subject-equal test metrics and paired bootstrap intervals for one run."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score


def summarize(root):
    dest = root / "results"
    meta = json.loads((dest / "config.json").read_text())
    validation = []
    scores = []
    histories = []
    selected = []
    preds = []
    for tag in meta["plan"]:
        folder = dest / tag
        if not (folder / "complete.json").exists():
            raise ValueError(f"Incomplete run: {tag}")
        detail = json.loads((folder / "complete.json").read_text())
        best = detail["best"]
        for row in detail["candidates"]:
            hist = pd.read_csv(folder / str(row["learning_rate"]) / "history.csv")
            assert len(hist) == row["stop"] and np.isclose(
                hist.validation_ba.max(), row["validation_ba"]
            )
            histories.append(hist.assign(model=tag, lr=row["learning_rate"]))
            selected.append(dict(model=tag, **row, selected=row == best))
        df = pd.read_csv(
            folder / "predictions.csv", float_precision="round_trip"
        ).sort_values("sample_id")
        reference = dest / meta["plan"][tag][0] / "predictions.csv"
        orig = pd.read_csv(reference).sort_values("sample_id")
        for col in ("sample_id", "subject", "label", "run", "event", "onset"):
            np.testing.assert_array_equal(df[col], orig[col])
        assert df.sample_id.is_unique and len(df) == meta["n_trials"][2]
        assert sorted(df.subject.unique()) == meta["subjects"][2]
        for variant in detail["test_ba"]:
            name = tag if variant == "direct" else tag + "_vote"
            group = df[["sample_id", "subject", "label"]].copy()
            group["p_right"] = df[variant]
            group["prediction"] = (df[variant] >= 0.5).astype(int)
            group["model"] = name
            assert group.p_right.between(0, 1).all()
            if variant == "vote":
                np.testing.assert_allclose(
                    df.vote, (df.direct + df.reflected_right) / 2, atol=1e-7
                )
            preds.append(group)
            for subj, g in group.groupby("subject"):
                y = g.label
                p = g.prediction
                scores.append(
                    dict(
                        model=name,
                        subject=subj,
                        ba=balanced_accuracy_score(y, p),
                        macro_f1=f1_score(y, p, average="macro", zero_division=0),
                        accuracy=accuracy_score(y, p),
                        recall_L=(p[y == 0] == 0).mean(),
                        recall_R=(p[y == 1] == 1).mean(),
                        n=len(g),
                    )
                )
            assert np.isclose(
                np.mean([s["ba"] for s in scores[-len(meta["subjects"][2]) :]]),
                detail["test_ba"][variant],
            )
        curve = pd.read_csv(folder / str(best["learning_rate"]) / "history.csv")
        if "validation_accuracy" in curve:
            curve = curve.assign(
                model=tag,
                lr=best["learning_rate"],
                selected_by_ba=(curve.epoch == best["epoch"]).astype(int),
            )
            validation.append(curve.rename(columns={"loss": "train_loss"}))
    if validation:
        pd.concat(validation).to_csv(root / "validation_accuracy.csv", index=False)
    if not scores:
        raise SystemExit("Awaiting first complete model")
    df = pd.DataFrame(scores)
    summary = df.groupby("model", sort=False)[
        ["ba", "macro_f1", "accuracy", "recall_L", "recall_R"]
    ].mean()
    pivot = df.pivot(index="subject", columns="model", values="ba")
    pairs = []
    for model in summary.index:
        base = "wide_matched" if model.startswith("wide_matched") else "fusion"
        if model == base:
            continue
        comparisons = [base]
        if model.endswith("_mirror_vote"):
            comparisons.extend([base + "_mirror", base + "_vote"])
            comparisons.extend(
                [
                    m
                    for m in ("wide", "weighted", "fusion")
                    if m in pivot and m not in comparisons
                ]
            )
        for other in comparisons:
            d = (pivot[model] - pivot[other]).to_numpy()
            rng = np.random.default_rng(2026)
            low, high = np.quantile(
                rng.choice(d, (10000, len(d)), replace=True).mean(1), [0.025, 0.975]
            )
            pairs.append(
                dict(
                    model=model,
                    reference=other,
                    delta_ba=d.mean(),
                    low=low,
                    high=high,
                    improved=sum(d > 1e-10),
                    tied=sum(abs(d) <= 1e-10),
                    worse=sum(d < -1e-10),
                )
            )
    print(summary.round(5).to_string())
    print(pd.DataFrame(pairs).round(5).to_string(index=False))

    print(
        pd.DataFrame(selected)
        .query("selected")[["model", "learning_rate", "epoch", "stop", "validation_ba"]]
        .to_string(index=False)
    )
    for filename, table in (
        ("subject_metrics", df),
        ("summary", summary.reset_index()),
        ("paired", pd.DataFrame(pairs)),
        ("candidates", pd.DataFrame(selected)),
        ("history", pd.concat(histories)),
        ("predictions", pd.concat(preds)),
    ):
        table.to_csv(root / (filename + ".csv"), index=False)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
