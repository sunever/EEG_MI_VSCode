"""Plot the pilot's held-out BA and training trajectories after scoring."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument(
    "--fonts", type=Path, default=Path("/usr/share/fonts/opentype/noto")
)
args = parser.parse_args()
root = args.run

meta = json.loads((root / "results/config.json").read_text())
if meta.get("smoke"):
    raise SystemExit("Use report.py to view smoke results.")

reg, bold = [
    FontProperties(fname=args.fonts / f"NotoSansCJK-{w}.ttc")
    for w in ("Regular", "Bold")
]
plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False})
navy, light, teal, amber, blue, gray = (
    "#142F47",
    "#DBE5EC",
    "#007A72",
    "#C45927",
    "#285AB2",
    "#516B80",
)


def label(x, y, t, size=10, c=navy, strong=False, ha="left"):
    fig.text(
        x,
        y,
        t,
        fontproperties=bold if strong else reg,
        fontsize=size,
        color=c,
        ha=ha,
        va="center",
    )


def save(name):
    fig.savefig(root / (name + ".png"), dpi=160)
    fig.savefig(root / (name + ".pdf"))
    plt.close(fig)


scores = pd.read_csv(root / "summary.csv").set_index("model")
pairs = pd.read_csv(root / "paired.csv")
hist = pd.read_csv(root / "history.csv")
sel = pd.read_csv(root / "candidates.csv").query("selected").set_index("model")
fig = plt.figure(figsize=(12, 7.5))
label(0.05, 0.94, "左右通道镜像对跨被试识别的影响", 20, strong=True)
label(
    0.05,
    0.885,
    f"第 {meta['fold']} 折    /    随机种子 {meta['seed']}    /    {len(meta['subjects'][2])} 名测试被试，共 {meta['n_trials'][2]} 条试次    /    每名被试等权",
    11,
    gray,
)
for x, title in [
    (0.05, "模型与处理方式"),
    (0.38, "测试 BA"),
    (0.71, "相对各自原模型的 BA 变化（百分点）"),
]:
    label(x, 0.803, title, 11, navy, True)
names = ["原模型", "仅镜像投票", "仅镜像训练", "镜像训练 + 投票"]
colors = [gray, blue, amber, teal]
for i, (key, name) in enumerate(
    [("fusion", "Fusion"), ("wide_matched", "Wide Matched")]
):
    top = 0.741 - i * 0.333
    label(0.05, top, name, 12, navy, True)
    for j, suf in enumerate(["", "_vote", "_mirror", "_mirror_vote"]):
        model = key + suf
        y = top - 0.059 * (j + 1)
        label(0.05, y, names[j], 11, colors[j], j == 3)
        label(0.38, y, f"{scores.loc[model, 'ba']:.2%}", 11, colors[j], True)
        if j:
            r = pairs[(pairs.model == model) & (pairs.reference == key)].iloc[0]
            label(
                0.965,
                y,
                f"{r.delta_ba * 100:+.2f}   [{r.low * 100:+.2f}, {r.high * 100:+.2f}]",
                10,
                colors[j],
                ha="right",
            )
        else:
            label(0.965, y, "参照", 10, gray, ha="right")
    ax = fig.add_axes([0.205, top - 0.2655, 0.15, 0.236])
    for j, suf in enumerate(["", "_vote", "_mirror", "_mirror_vote"]):
        val = scores.loc[key + suf, "ba"]
        ax.barh(3 - j, val, left=0, color=colors[j], height=0.42)
    ax.set(xlim=(0, 1), ylim=(-0.5, 3.5))
    ax.set_axis_off()
    limit = max(4.0, np.ceil(pairs[["low", "high"]].abs().values.max() * 100) + 0.5)
    ax = fig.add_axes([0.494, top - 0.2655, 0.198, 0.236])
    ax.axvline(0, color="#8FA6B6", ls="--", lw=1)
    for j, suf in enumerate(["", "_vote", "_mirror", "_mirror_vote"]):
        if j:
            r = pairs[(pairs.model == key + suf) & (pairs.reference == key)].iloc[0]
            ax.plot([100 * r.low, 100 * r.high], [3 - j] * 2, lw=2, c=colors[j])
            ax.scatter(
                100 * r.delta_ba, 3 - j, c=colors[j], s=48, edgecolor="white", zorder=3
            )
    ax.set(xlim=(-limit, limit), ylim=(-0.5, 3.5))
    ax.set_axis_off()
    fig.add_artist(
        Line2D([0.05, 0.965], [top - 0.286] * 2, transform=fig.transFigure, color=light)
    )
label(
    0.05,
    0.075,
    "左侧条形表示测试 BA。右侧圆点为平均变化，横线为按被试配对重采样 10,000 次得到的 95% 区间，虚线为零。",
    10,
    gray,
)
label(
    0.05,
    0.035,
    "每个模型按验证 BA 选择学习率和轮次。镜像投票与直接预测共用权重。区间只反映本折测试被试间的差异。",
    10,
    gray,
)
save("mirror_comparison")
fig = plt.figure(figsize=(12.5, 8))
label(0.055, 0.946, "各模型的损失与验证 BA", 20, strong=True)
label(
    0.055,
    0.89,
    "每格展示验证集选中的学习率，圆点标出选中轮次。横轴为训练轮次，左轴为交叉熵，右轴为验证 BA。",
    10.5,
    gray,
)
for x, t, c in [
    (0.615, "训练损失", teal),
    (0.745, "验证损失", amber),
    (0.875, "验证 BA", blue),
]:
    label(x, 0.946, t, 11, c, True)
names = {
    "fusion": "Fusion",
    "fusion_mirror": "Fusion + 镜像训练",
    "wide_matched": "Wide Matched",
    "wide_matched_mirror": "Wide Matched + 镜像训练",
    "wide": "Wide",
    "weighted": "Weighted",
    "fusion_sma20": "Fusion · 第 20 轮参数平均",
    "fusion_d8": "Fusion · 每批 8 名被试",
}
for i, (key, title) in enumerate(names.items()):
    left = 0.056 + (i % 2) * 0.492
    top = 0.823 - (i // 2) * 0.202
    r = sel.loc[key]
    t = hist[(hist.model == key) & (hist.lr == r.learning_rate)]
    label(left, top, title, 10.5, navy, True)
    label(
        left + 0.387,
        top,
        f"lr {r.learning_rate:g}   ·   第 {int(r.epoch)} 轮   {r.validation_ba:.2%}",
        9,
        gray,
        ha="right",
    )
    ax = fig.add_axes([left, top - 0.145, 0.387, 0.12])
    ax2 = ax.twinx()
    for a in (ax, ax2):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, colors=gray, labelsize=8, pad=3)
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlim(1, hist.epoch.max() + 1)
    ax.grid(axis="y", color=light, lw=0.8)
    ax2.set_ylim(0.40, 0.90)
    ax2.set_yticks([0.5, 0.7, 0.9])
    ax2.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.plot(t.epoch, t.loss, c=teal, lw=1.35)
    ax.plot(t.epoch, t.validation_loss, c=amber, lw=1.35)
    ax2.plot(t.epoch, t.validation_ba, c=blue, lw=1.45)
    ax2.scatter(r.epoch, r.validation_ba, s=36, color=blue, edgecolor="white", zorder=4)
save("learning_curves")
