"""Inspect seed sensitivity in the teammate's local full-results archive."""

import argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to EEGMI_Full_Results.zip")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        frame = pd.read_csv(archive.open("subject_seed_metrics.csv"))
    if frame.duplicated(["model", "subject", "seed"]).any():
        raise ValueError("Duplicate test subject for one model/seed")
    for model in ["wide", "wide_matched", "fusion", "weighted"]:
        scores = frame.loc[frame.model == model]
        pivot = scores.pivot(index=["fold", "subject"], columns="seed", values="ba")
        if pivot.empty or pivot.isna().any().any():
            raise ValueError(f"Missing paired subject/seed scores for {model}")
        by_fold = pivot.groupby(level="fold").mean()
        by_fold.loc["All subjects"] = pivot.mean()
        by_fold["Mean"] = by_fold.mean(axis=1)
        print(model, "BA (%)")
        print((by_fold * 100).round(2).to_string())


if __name__ == "__main__":
    main()
