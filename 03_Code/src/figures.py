"""Headless Phase 1 plots. All image panels use the same display scale."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from palette import fit_levels, recover

INK = "#19334c"
SERIES = ["#24538a", "#de762b", "#19847b"]
NAMES = ["Train", "Validation", "Test"]


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def tile(ax, image, title=""):
    ax.imshow(image, interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def render(out, data, frames, palette):
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "pdf.fonttype": 42})
    def rgb(s, i):
        return (data[s]["images"][i].numpy().transpose(1, 2, 0) + 1) / 2

    peaks = (data["train"]["images"].numpy().max((2, 3)) + 1) / 2
    _, cuts = fit_levels(peaks)
    counts, edges = np.histogram(peaks, bins=100, range=(0, 1))
    pd.DataFrame(dict(left=edges[:-1], right=edges[1:], count=counts)).to_csv(
        out / "peak_histogram.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    ax.bar(edges[:-1], counts, width=.009, align="edge", color=SERIES[0])
    ax.set_yscale("log")
    ax.set_ylim(.7, 2e5)
    for cut in cuts:
        ax.axvline(cut, linestyle="--", color=SERIES[1])
        ax.text(cut+.012, 25000, f"Cut at {cut:.3f}", color="#9c4509")
    ax.set(xlabel="Maximum channel value in one image, rescaled to [0, 1]",
           ylabel="Channel count (log scale)", xticks=np.linspace(0, 1, 11))
    ax.set_title("Three separated intensity bands across 180,000 training channel peaks", loc="left")
    save(fig, out, "peak_bands")

    val = frames["val"]
    chosen = []
    for s, name in zip(frames, NAMES):
        fig, axes = plt.subplots(3, 10, figsize=(10, 3.6), layout="constrained")
        for digit in range(10):
            indices = frames[s].query("digit == @digit").index[:3]
            for row, i in enumerate(indices):
                tile(axes[row, digit], rgb(s, i), str(digit) if row == 0 else "")
                chosen.append((s, digit, row, i))
        fig.suptitle(f"{name}   /   First three examples per digit", fontweight="bold")
        save(fig, out, f"grid_{s}")
    pd.DataFrame(chosen, columns=["split", "digit", "row", "index"]).to_csv(
        out / "grid_indices.csv", index=False)

    colors = list(range(len(palette))) + [-1]
    labels = [f"C{i}" for i in colors[:-1]] + ["Gray"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    for ax, key, ticks, title in zip(axes, ["digit", "color"], [range(10), colors],
                                      ["Digit identity", "Foreground palette and grayscale"]):
        for j, (s, frame) in enumerate(frames.items()):
            freq = frame[key].value_counts(normalize=True).reindex(ticks, fill_value=0)
            ax.bar(np.arange(len(ticks)) + (j-1)*.25, freq*100, width=.24,
                   color=SERIES[j], label=NAMES[j])
        ax.set_xticks(range(len(ticks)), labels if key == "color" else ticks)
        ax.set_ylabel("Share of split (%)")
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        if key == "color":
            ax.set_yscale("symlog", linthresh=12)
            ax.set_yticks([0, 5, 10, 20, 50, 100], ["0", "5", "10", "20", "50", "100"])
            ax.set_ylabel("Share (%) · log above 12%")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.73, 1), ncol=3, frameon=False)
    save(fig, out, "distributions")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for ax, (s, frame), name in zip(axes, frames.items(), NAMES):
        table = pd.crosstab(frame.digit, frame.color, normalize="index").reindex(
            columns=colors, fill_value=0)
        ax.imshow(table, cmap="Blues", vmin=0, vmax=1)
        for r, c in zip(*np.nonzero(table.values)):
            ax.text(c, r, f"{table.iloc[r,c]*100:.0f}", ha="center", va="center",
                    fontsize=8, color="white")
        ax.set_xticks(range(len(labels)), labels, rotation=45, fontsize=8)
        ax.set_yticks(range(10))
        ax.set_title(name)
        ax.set_xlabel("Foreground")
    axes[0].set_ylabel("Digit")
    fig.suptitle("Foreground given digit (%)   /   Blank cells indicate zero", fontweight="bold")
    save(fig, out, "association")

    fig, axes = plt.subplots(5, len(palette), figsize=(11, 5.7), layout="constrained")
    examples = []
    for c, color in enumerate(palette):
        i = val.index[val.color == c][0]
        x = rgb("val", i)
        stroke, _ = recover(x.transpose(2, 0, 1)[None], color[None])
        a = stroke[0, :, :, None] / 255
        other = (c + 1) % len(palette)
        examples.append((c, i, val.digit[i], other, *np.rint(color*255).astype(int)))
        panels = [np.broadcast_to(color, x.shape), x, rgb("test", i),
                  np.repeat(a, 3, axis=2), a * palette[other]]
        for row, panel in enumerate(panels):
            tile(axes[row, c], panel, f"C{c}" if row == 0 else "")
    for ax, title in zip(axes[:, 0], ["Palette", "Validation", "Paired test", "Stroke", "Synthetic conflict"]):
        ax.set_ylabel(title, rotation=0, ha="right", va="center", labelpad=10)
    fig.suptitle("One validation digit per color   /   Only the last row uses a different palette entry",
                 fontweight="bold")
    save(fig, out, "palette_pairs")
    pd.DataFrame(examples, columns=["color", "val_test_index", "digit", "synthetic_color",
                                    "R", "G", "B"]).to_csv(out / "palette.csv", index=False)
