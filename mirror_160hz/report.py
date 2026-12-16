"""Produce a two-page PDF and validation curves using only the current run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import pandas as pd

TEAL = "#007F78"
INK = "#183648"
ORANGE = "#C4531A"
NAMES = {
    "wide": "Wide",
    "wide_matched": "Wide Matched",
    "wide_matched_mirror": "Wide Matched + reflection",
    "weighted": "Weighted",
    "fusion": "Fusion",
    "fusion_mirror": "Fusion + reflection",
    "fusion_sma20": "Fusion + SMA from epoch 20",
    "fusion_d8": "Fusion + 8 subjects per batch",
}


def make_report(root):
    meta = json.loads((root / "results/config.json").read_text())
    scores = pd.read_csv(root / "summary.csv")
    history = pd.read_csv(root / "validation_accuracy.csv")
    settings = meta.get("config") or meta["original"]["configuration"]
    train, valid, test = map(len, meta["subjects"])
    subtitle = f"160 Hz   /   Fold {meta['fold']}   /   Seed {meta['seed']}   /   {train} train, {valid} validation, {test} test"
    if meta.get("smoke"):
        subtitle += "   /   SMOKE TEST ONLY"
    with PdfPages(root / "report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(
            0.06,
            0.94,
            "Channel reflection for motor imagery",
            size=19,
            weight="bold",
            color=INK,
        )
        fig.text(0.06, 0.904, subtitle, size=9, color=TEAL)
        lines = [
            "AdamW   /   Learning rates "
            + ", ".join(map(str, settings["learning_rates"]))
            + f"   /   Up to {settings['epochs']} epochs   /   Patience {settings['patience']}",
            "SMA starts at epoch 50 by default. SMA20 starts averaging after each update from epoch 20.",
            "The 8-subject variant halves trials per class per person, keeping 64 trials per batch.",
            "Reflection swaps electrodes and labels with probability 0.5. Voting reverses mirrored",
            "class probabilities and averages them with the original predictions.",
        ]
        for i, line in enumerate(lines):
            fig.text(0.06, 0.858 - i * 0.026, line, size=8.4, color=INK)
        ax = fig.add_axes([0.06, 0.206, 0.88, 0.48])
        ax.axis("off")
        rows = []
        for row in scores.itertuples():
            label = NAMES[row.model.removesuffix("_vote")]
            if row.model.endswith("_vote"):
                label += " + vote"
            rows.append(
                [label, f"{row.ba:.2%}", f"{row.macro_f1:.2%}", f"{row.accuracy:.2%}"]
            )
        table = ax.table(
            cellText=rows,
            colLabels=["Test method", "BA", "Macro-F1", "Accuracy"],
            colWidths=[0.52, 0.15, 0.17, 0.16],
            bbox=[0, 0, 1, 1],
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(
                INK
                if r == 0
                else (
                    "#E3F3F0"
                    if rows[r - 1][0].endswith("reflection + vote")
                    else ("#F2F6F7" if r % 2 else "#FFFFFF")
                )
            )
            cell.get_text().set_color("white" if r == 0 else INK)
            if c == 0:
                cell.get_text().set_ha("left")
        fig.text(
            0.06,
            0.145,
            "Each test subject has equal weight. BA averages left and right recall.",
            size=9,
            color=INK,
        )
        fig.text(
            0.06,
            0.117,
            "One fold and seed per report. Paired bootstrap intervals are available in paired.csv.",
            size=9,
            color=INK,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(4, 2, figsize=(8.27, 11.69), sharex=True, sharey=True)
        fig.subplots_adjust(
            left=0.09, right=0.96, top=0.86, bottom=0.085, hspace=0.72, wspace=0.25
        )
        fig.text(
            0.06,
            0.94,
            "Validation accuracy by epoch",
            size=19,
            weight="bold",
            color=INK,
        )
        fig.text(0.06, 0.905, subtitle, size=9, color=TEAL)
        fig.text(
            0.06,
            0.88,
            "Orange marks the checkpoint selected by validation BA. Dashed lines mark the start of SMA.",
            size=9,
            color=INK,
        )
        for ax, (tag, name) in zip(axes.flat, NAMES.items()):
            curve = history.loc[history.model == tag].sort_values("epoch")
            selected = curve.loc[curve.selected_by_ba == 1]
            if len(selected) != 1 or not curve.epoch.is_unique:
                raise ValueError(
                    f"Expected a single selected checkpoint and unique epochs for {tag}"
                )
            best = selected.iloc[0]
            ax.set_title(
                name
                + "\n"
                + f"lr {best.lr:g}    epoch {best.epoch}    {best.validation_accuracy:.2%}",
                fontsize=9,
                loc="left",
                color=INK,
            )
            ax.plot(curve.epoch, curve.validation_accuracy, lw=1.45, color=TEAL)
            ax.scatter(
                [best.epoch], [best.validation_accuracy], s=30, c=ORANGE, zorder=5
            )
            start = meta["plan"][tag][2].get(
                "sma_start_epoch", settings["sma_start_epoch"]
            )
            if curve.epoch.max() >= start:
                ax.axvline(start, color="#7492AC", ls="--", lw=0.8)
            ax.set_xlim(0.5, max(2, settings["epochs"]) + 0.5)
            ax.set_ylim(
                max(0, history.validation_accuracy.min() - 0.045),
                min(1, history.validation_accuracy.max() + 0.07),
            )
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.tick_params(labelsize=8, labelbottom=True)
            ax.grid(axis="y", color="#DCE7EB", lw=0.6)
            ax.spines[:].set_visible(False)
        fig.supxlabel("Epoch", size=10, y=0.04)
        pdf.savefig(fig)
        fig.savefig(root / "validation_accuracy.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    make_report(parser.parse_args().run)
