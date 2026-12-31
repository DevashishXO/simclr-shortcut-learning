"""Create paper and slide assets from recorded predictions, without model inference."""
import argparse
import json
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from replicate import RESULTS, SEEDS, conditions

INK = "#142f46"
MUTED = "#466176"
ORANGE = "#b54814"
TEAL = "#046f70"
VIEWS = {"preserve": "Preserved", "invariant": "Randomized"}
METRICS = ["digit", "palette", "aligned", "conflict", "gray", "follows_color"]
LABELS = ["Digit", "Palette", "Aligned", "Conflict", "Gray", "Cue match"]
BASELINES = {"random": "Random", "supervised": "Supervised"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "pdf.fonttype": 42, "font.size": 10})


def save(fig, folder, stem):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, facecolor="white",
                    bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def load_scores(seeds, stage, out):
    """Use stroke-level files to check pairing and reproduce each reported fraction."""
    palette = pd.read_csv(RESULTS / "EDA/palette.csv").sort_values("color")
    linked_digit = palette.digit.to_numpy()
    reference = None
    records, matrices = [], []
    jobs = [(seed, *run) for seed in seeds for policy in VIEWS
            for run in conditions(seed) if run[1] == policy]
    jobs += [(42, f"e1_s42_{name}", name, None) for name in BASELINES]
    for seed, name, view, tau in jobs:
        path = RESULTS / "probes" / stage / name
        with np.load(path / "predictions.npz") as d:
            ids, y, c = d["index"], d["target"], d["original_color"]
            key = np.stack([ids, y, c])
            if reference is None:
                reference = key
                if len(np.unique(ids)) != (2000 if stage == "final" else 1000):
                    raise ValueError(f"Unexpected {stage} sample size")
            np.testing.assert_array_equal(reference, key)
            np.testing.assert_array_equal(linked_digit[c], y)
            colors = np.arange(10)
            conflict = colors != c[:, None]
            pred = d["aligned"]
            rates = dict(digit=(d["digit"] == y[:, None]).mean(),
                         palette=(d["palette"] == colors).mean(),
                         aligned=(pred[np.arange(len(y)), c] == y).mean(),
                         conflict=(pred == y[:, None])[conflict].mean(),
                         gray=(d["gray"] == y).mean(),
                         follows_color=(pred == linked_digit)[conflict].mean())
            stored = json.loads((path / "metrics.json").read_text())
            for k, v in rates.items():
                if not np.isclose(v, stored[k], atol=1e-6, rtol=0):
                    raise ValueError(f"Prediction/score mismatch in {name} {k}")
            records.append(dict(seed=seed, view=view, tau=tau, **rates))
            if stage == "final" and tau == .2:
                truth = np.broadcast_to(y[:, None], conflict.shape)[conflict]
                matrix = np.bincount(10*truth + pred[conflict], minlength=100).reshape(10, 10)
                matrices.append((seed, view, matrix))
    frame = pd.DataFrame(records)
    frame.to_csv(out / f"{stage}_runs.csv", index=False)
    return frame, matrices


def summarize(frame, out):
    # Baselines are fixed reference runs. Only SimCLR has repeated training seeds.
    groups = frame.groupby(["view", "tau"], dropna=False, sort=False)
    mean, sd = groups[METRICS].mean()*100, groups[METRICS].std(ddof=1)*100
    summary = pd.concat([groups.size().rename("runs"), mean.add_suffix("_pct"),
                         sd.add_suffix("_sd_pp")], axis=1)
    summary.to_csv(out / "scores.csv", index_label=["view", "tau"])
    rows = []
    for seed, block in frame.dropna(subset=["tau"]).groupby("seed"):
        index = block.set_index(["view", "tau"])[METRICS]
        for view in VIEWS:
            delta = index.loc[(view, 1.0)] - index.loc[(view, .05)]
            rows.append(dict(seed=seed, contrast=f"{view} 1.0 minus 0.05", **(100*delta)))
        for t in (.05, .2, 1.0):
            delta = index.loc[("invariant", t)] - index.loc[("preserve", t)]
            rows.append(dict(seed=seed, contrast=f"randomized minus preserved at {t}", **(100*delta)))
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(out / "paired_seed_effects_pp.csv", index=False)
    contrasts.groupby("contrast")[METRICS].agg(["mean", "std"]).to_csv(out / "effect_summary_pp.csv")
    return mean, sd


def row_name(view, tau):
    if view in BASELINES:
        return BASELINES[view]
    return f"{VIEWS[view]}   {tau}"


def make_table(mean, sd, out, n):
    """Generate an IEEE table* fragment using only core LaTeX commands."""
    def rounded(value, digits):
        # Resolve half-way cases consistently after converting fractions to percent.
        return Decimal(str(round(value, 10))).quantize(Decimal(digits), rounding=ROUND_HALF_UP)

    note = ("SimCLR entries give mean and sample SD over three training seeds."
            if n > 1 else "All results use seed 42.")
    lines = [r"\begin{table*}[t]", r"\centering\small",
             r"\caption{Held-out accuracy and cue matches (\%). " + note +
             r" Random and one-epoch supervised references use seed 42. "
             r"Digit and palette probes use decorrelated data. The aligned digit probe is scored on "
             r"original colors, conflicting colors and grayscale. Cue match measures how often "
             r"its prediction follows the substituted color on conflicts.}",
             r"\label{tab:heldout}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llrrrrrr}\hline",
             r"View policy & $\tau$ & " + " & ".join(LABELS) + r" \\ \hline"]
    for i, ((view, tau), row) in enumerate(mean.iterrows()):
        if i in (3, 6):
            lines.append(r"\hline")
        cells = [BASELINES[view] if view in BASELINES else VIEWS[view],
                 "--" if pd.isna(tau) else str(tau)]
        for j, value in enumerate(row):
            spread = sd.iloc[i, j]
            cells.append(str(rounded(value, "0.01")) if pd.isna(spread) else
                         rf"${rounded(value, '0.1')}\pm {rounded(spread, '0.1')}$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline\end{tabular}", r"\end{table*}"]
    (out / "heldout_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def confusion(matrices, out, n):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.5))
    fig.subplots_adjust(top=.80, bottom=.15, left=.07, right=.987, wspace=.18)
    cmap = LinearSegmentedColormap.from_list("rates", ["#f3f7fb", "#9cd4d3", "#007c80", "#12344c"])
    rows = []
    for ax, (view, title) in zip(axes, VIEWS.items()):
        counts = []
        for seed, policy, matrix in matrices:
            if view != policy:
                continue
            counts.append(matrix)
            for true, pred in np.ndindex(matrix.shape):
                rows.append([seed, view, true, pred, matrix[true, pred],
                             100*matrix[true, pred]/matrix[true].sum()])
        total = np.sum(counts, axis=0)
        rate = total / total.sum(1, keepdims=True)*100
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
        for i, j in np.ndindex(rate.shape):
            value = rate[i, j]
            if value >= .5 or i == j:
                label = "<1" if 0 < value < 1 else f"{value:.0f}"
                ax.text(j, i, label, ha="center", va="center", weight="bold" if i == j else "normal",
                        color="white" if value > 57 else INK, fontsize=9)
        ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit")
        ax.tick_params(length=0)
        ax.set_title(f"{title} color   ·   {100*np.trace(total)/total.sum():.2f}% correct",
                     fontsize=12, weight="bold", pad=9)
    axes[0].set_ylabel("True digit")
    fig.suptitle("Which digit does the classifier predict after recoloring?",
                 fontsize=15, weight="bold", y=.99)
    seed_label = "Seed 42" if n == 1 else "Mean over 3 seeds"
    fig.text(.5, .908, f"Aligned digit probe   /   τ = 0.2   /   2,000 strokes × 9 conflicting colors   /   {seed_label}",
             ha="center", color=MUTED)
    fig.text(.5, .015, "Cells show row percentages. Darker cells are more frequent. Off-diagonal values below 0.5% are blank.",
             ha="center", color=MUTED, fontsize=9)
    pd.DataFrame(rows, columns=["seed", "policy", "true_digit", "prediction", "count", "row_pct"]).to_csv(
        out / "confusion_tau02.csv", index=False)
    save(fig, out, "confusion_tau02")


def conflict_chart(mean, out, n):
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    fig.subplots_adjust(left=.21, right=.97, top=.75, bottom=.13)
    labels = ["True digit", "Digit associated with new color", "Other digit"]
    colors = [TEAL, ORANGE, "#d3dee6"]
    positions = np.array([0, 1, 2, 3.45, 4.45, 5.45, 6.9, 7.9])
    for y, (_, row) in zip(positions, mean.iterrows()):
        left = 0
        for width, color in zip([row.conflict, row.follows_color, max(0, 100-row.conflict-row.follows_color)], colors):
            ax.barh(y, width, left=left, height=.76, color=color)
            if width > 8:
                ax.text(left+width/2, y, f"{width:.2f}%", va="center", ha="center",
                        color=INK if color == colors[-1] else "white", weight="bold")
            left += width
    ax.set_yticks(positions, [row_name(*key) for key in mean.index])
    ax.set(xlim=(0, 100), ylim=(8.5, -.6), xlabel="Share of predictions on conflicting colors (%)")
    ax.tick_params(length=0, pad=6)
    fig.text(.02, .94, "When color and shape disagree, which one wins?", weight="bold", fontsize=16)
    fig.text(.02, .885, f"Aligned digit probe   /   18,000 recolorings per model   /   SimCLR {'mean over 3 seeds' if n > 1 else 'seed 42'}   /   Baselines use seed 42",
             color=MUTED)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               loc="upper left", bbox_to_anchor=(.012,.86), ncol=3, frameon=False)
    fig.text(.045,.766,"View policy and τ", weight="bold", fontsize=9)
    save(fig, out, "conflict_predictions")


def comparison(mean, sd, out, n):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.3), sharey=True)
    fig.subplots_adjust(left=.17, right=.97, bottom=.15, top=.72, wspace=.09)
    positions = np.array([0, 1, 2, 3.45, 4.45, 5.45, 6.9, 7.9])
    panels = [("Probes fitted on all colors", ("digit", "palette")),
              ("Digit probe fitted on aligned colors", ("aligned", "conflict", "gray"))]
    for ax, (title, metrics) in zip(axes, panels):
        for j, metric in enumerate(metrics):
            spread = sd[metric].fillna(0) if n > 1 else None
            ax.errorbar(mean[metric], positions + (j-(len(metrics)-1)/2)*.235, xerr=spread,
                        fmt=["o", "s", "^"][j], ms=6, color=[INK, ORANGE, TEAL][j],
                        label=LABELS[METRICS.index(metric)], capsize=2, lw=1)
        ax.set(xticks=range(0,101,20), xlim=(-3,103), ylim=(8.5,-.65), xlabel="Accuracy (%)")
        ax.set_yticks(positions, [row_name(*key) for key in mean.index])
        ax.tick_params(length=0)
        ax.grid(axis="x", alpha=.25)
        for y in (2.72,6.17):
            ax.axhline(y, color="#d6e0e6", lw=1)
        ax.set_title(title, y=1.12, fontsize=12, weight="bold")
        ax.legend(loc="lower center", bbox_to_anchor=(.5,.995), ncol=len(metrics), frameon=False,
                  handletextpad=.15, columnspacing=.9)
    fig.text(.02,.947,"Digit and color information across training conditions", fontsize=16, weight="bold")
    fig.text(.02,.892,"Rows give view policy and temperature. " +
             ("SimCLR shows mean ± sample SD over three seeds. Baselines use seed 42."
              if n > 1 else "All eight encoders use seed 42 and the same 2,000 held-out strokes."), color=MUTED)
    save(fig, out, "probe_comparison")


def temperature_plot(frame, out, n):
    """Thin lines join results from the same seed, preserving the paired design."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.79, bottom=.11, wspace=.12, hspace=.34)
    metrics = ["digit", "palette", "conflict", "gray"]
    titles = ["Digit decoding", "Palette decoding", "Conflicting colors", "Grayscale"]
    for ax, key, title in zip(axes.flat, metrics, titles):
        for view, color, marker in [("preserve", ORANGE, "o"), ("invariant", TEAL, "s")]:
            rates = frame[frame["view"] == view].pivot(index="seed", columns="tau", values=key)*100
            x = np.arange(3)
            if n > 1:
                ax.plot(x, rates.to_numpy().T, lw=.95, color=color, alpha=.38, marker=".", ms=5)
            ax.plot(x, rates.mean(), marker=marker, lw=2.4, color=color, ms=6,
                    label=f"Color {VIEWS[view].lower()}")
        ax.set_title(title, weight="bold", fontsize=12, loc="left")
        ax.set(ylim=(-4, 105), xlim=(-.14, 2.14), yticks=range(0, 101, 25))
        ax.set_xticks(x, ["0.05", "0.2", "1.0"])
        ax.tick_params(length=0)
        ax.grid(axis="y", alpha=.25)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    for ax in axes[1]:
        ax.set_xlabel("Temperature")
    fig.text(.032, .952, "SimCLR temperature and sensitivity to color", weight="bold", fontsize=16)
    fig.text(.032, .905, "Top row uses decorrelated probes. Bottom row uses the digit probe fitted on aligned colors.",
             color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.021, .899), ncol=2, frameon=False)
    fig.text(.975, .86, "Bold lines show means across 3 seeds" if n > 1 else "Seed 42",
             ha="right", fontsize=9, color=MUTED)
    save(fig, out, "temperature")


def slide_figures(mean, out, n):
    """Direct labels for slides. The full table reports precision and seed variation."""
    source = "Seed 42" if n == 1 else "Mean of three training seeds"
    fig, ax = plt.subplots(figsize=(10, 5.35))
    fig.subplots_adjust(left=.29, right=.89, top=.72, bottom=.22)
    fig.text(.02, .925, "Can the classifier still read the digit after recoloring?",
             weight="bold", fontsize=17)
    fig.text(.02, .844, "Both classifiers learned the original digit–color pairings. We changed the color of each test digit.",
             fontsize=11, color=MUTED)
    for j, (metric, label, color) in enumerate([("aligned", "Original color", INK),
                                               ("conflict", "Conflicting color", ORANGE)]):
        values = [mean.loc[(view, .2), metric] for view in VIEWS]
        bars = ax.barh(np.array([1, 0]) + (.17 if j == 0 else -.17), values,
                       height=.28, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f%%", padding=6, color=color, weight="bold", fontsize=12)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, frameon=False)
    ax.set_yticks([1, 0], ["Color preserved", "Color randomized"], fontsize=12, weight="bold")
    ax.set(xlim=(0, 100), xlabel="Correct digit predictions (%)")
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    fig.text(.02, .741, "SimCLR pretraining", color=MUTED, weight="bold")
    fig.text(.02, .032, f"Temperature 0.2   /   {source}   /   2,000 digits, each tested in its original color and nine other colors",
             color=MUTED)
    save(fig, out, "recoloring_accuracy")

    fig, ax = plt.subplots(figsize=(10, 5.35))
    fig.subplots_adjust(left=.1, right=.70, top=.72, bottom=.22)
    fig.text(.02, .925, "How much digit information can we read from the encoder?",
             fontsize=16, weight="bold")
    fig.text(.02, .84, "We trained and tested a linear classifier with each digit shown in all ten colors.",
             color=MUTED, fontsize=12)
    for policy, color, marker, offset in [("preserve", ORANGE, "o", -20), ("invariant", TEAL, "s", 10)]:
        values = [mean.loc[(policy, t), "digit"] for t in (.05, .2, 1.)]
        ax.plot(range(3), values, marker=marker, markersize=8, lw=2.7, color=color)
        for x, y in enumerate(values):
            ax.annotate(f"{y:.1f}%", (x, y), xytext=(0, offset), textcoords="offset points",
                        ha="center", fontsize=12, weight="bold", color=color)
        ax.annotate("Color " + VIEWS[policy].lower(), (2, values[-1]), xytext=(18, 0),
                    textcoords="offset points", va="center", color=color, fontsize=12, weight="bold")
    ax.set(xlim=(-.1, 2.05), ylim=(0, 100), ylabel="Correct digit predictions (%)",
           xlabel="SimCLR temperature")
    ax.set_xticks(range(3), ["0.05", "0.2", "1.0"])
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="y", alpha=.2)
    fig.text(.02, .032, f"{source}   /   Same 2,000 held-out digits across all temperatures and both pretraining strategies",
             color=MUTED)
    save(fig, out, "digit_temperature")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    seeds = SEEDS if args.all_seeds else SEEDS[:1]
    out = RESULTS / "figures" / ("three_seeds" if args.all_seeds else "seed42")
    out.mkdir(parents=True, exist_ok=True)
    load_scores(seeds, "dev", out)
    frame, matrices = load_scores(seeds, "final", out)
    mean, sd = summarize(frame, out)
    make_table(mean, sd, out, len(seeds))
    confusion(matrices, out, len(seeds))
    conflict_chart(mean, out, len(seeds))
    comparison(mean, sd, out, len(seeds))
    temperature_plot(frame, out, len(seeds))
    slide_figures(mean, out, len(seeds))
    print(f"Verified {len(frame)} models on matched strokes. Saved outputs to {out}")


if __name__ == "__main__":
    main()

