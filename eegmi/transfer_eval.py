"""Shared evaluation against the original, subject-independent wide EEGNet."""
import re

import numpy as np
import pandas as pd

from eegmi.report import METRICS, score_predictions


def mirror_order(names):
    def partner(name):
        match = re.fullmatch(r"([A-Za-z]+)(\d+)", name)
        if not match:
            return name
        prefix, number = match.groups()
        number = int(number)
        return prefix + str(number + (1 if number % 2 else -1))
    order = np.array([names.index(partner(name)) for name in names])
    assert np.array_equal(order[order], np.arange(len(names)))
    return order


def save_evaluation(predictions, fits, destination):
    keys = ["trial_id", "subject", "fold", "label"]
    reference = predictions.query("model == 'wide_matched'")[keys].sort_values("trial_id")
    assert reference.trial_id.is_unique
    for _, group in predictions.groupby("model"):
        rows = group[keys].sort_values("trial_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(rows, reference.reset_index(drop=True))
    scores = score_predictions(predictions)
    pivot = scores.pivot(index="subject", columns="model", values="balanced_accuracy")
    draws = np.random.default_rng(2026).integers(0, len(pivot), size=(10000, len(pivot)))
    summary = scores.groupby("model")[list(METRICS)].mean()
    for name in summary.index:
        delta = (pivot[name] - pivot.wide_matched).to_numpy()
        ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        summary.loc[name, ["delta", "ci_low", "ci_high"]] = delta.mean(), *ci
    predictions.to_csv(destination / "predictions.csv", index=False)
    scores.to_csv(destination / "subject_metrics.csv", index=False)
    summary.to_csv(destination / "summary.csv")
    pd.DataFrame(fits).to_csv(destination / "fits.csv", index=False)
    print(summary.round(4))
