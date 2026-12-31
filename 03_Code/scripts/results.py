"""Summarize matched predictions and estimate uncertainty over held-out strokes."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / "04_Results"
summary = root / "summaries"
figures = root / "figures"
temps = ("0.05", "0.2", "1.0")
styles = {"preserve": ("Color preserved", "#b54b14", "o"),
          "invariant": ("Color randomized", "#006e88", "s")}
runs = [f"e3_s42_{view}_t{t}" for view in styles for t in temps]
runs += ["e1_s42_random", "e1_s42_supervised"]


def export(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def collect(stage, names):
    scores, per_stroke = {}, {}
    reference = None
    for name in names:
        folder = root / "probes" / stage / name
        scores[name] = json.loads((folder / "metrics.json").read_text())
        with np.load(folder / "predictions.npz") as d:
            key = np.stack([d[k] for k in ("index", "target", "original_color")])
            if reference is None:
                reference = key
                assert len(np.unique(key[0])) == (2000 if stage == "final" else 1000)
            np.testing.assert_array_equal(key, reference)
            _, y, c = key
            aligned = d["aligned"]
            mask = np.arange(10) != c[:, None]
            per_stroke[name] = dict(
                digit=(d["digit"] == y[:, None]).mean(1),
                palette=(d["palette"] == np.arange(10)).mean(1),
                aligned=(aligned[np.arange(len(y)), c] == y),
                conflict=((aligned == y[:, None]) & mask).sum(1)/9,
                gray=(d["gray"] == y))
            for metric, values in per_stroke[name].items():
                assert abs(values.mean()-scores[name][metric]) < 1e-6
                scores[name][metric] = values.mean()
    frame = pd.DataFrame(scores).T
    frame.to_csv(summary / f"{stage}_metrics.csv", index_label="run")
    return frame, per_stroke


def contrasts(per_stroke):
    # Resample the same source indices across models and their repeated views.
    rng = np.random.default_rng(2026)
    n = len(per_stroke[runs[0]]["digit"])
    draw = rng.integers(n, size=(3000, n), dtype=np.int32)
    rows = []
    pairs = [(runs[2], runs[0]), (runs[5], runs[3]), (runs[4], runs[3]),
             (runs[5], runs[4])] + list(zip(runs[3:6], runs[:3]))
    for a, b in pairs:
        for metric in ("digit", "palette", "conflict", "gray"):
            delta = 100*(per_stroke[a][metric].astype(float)-per_stroke[b][metric])
            lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
            rows.append((a, b, metric, delta.mean(), lo, hi))
    frame = pd.DataFrame(rows, columns=["A", "B", "metric", "A_minus_B_pp", "low95", "high95"])
    frame.to_csv(summary / "paired_differences.csv", index=False)
    print(frame.head(8).round(2).to_string(index=False))


def plot_scores(scores):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
    for ax, metric, label in zip(axes.flat, ("digit", "palette", "conflict", "gray"),
                                ("Digit probe", "Palette probe", "Conflicting colors", "Grayscale")):
        for view, (legend, color, marker) in styles.items():
            values = scores.loc[[f"e3_s42_{view}_t{t}" for t in temps], metric]
            ax.plot(temps, values*100, marker=marker, color=color, lw=2, label=legend)
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        ax.set(ylim=(-4, 105), xlim=(-.15, 2.15), yticks=range(0,101,25))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)")
    for ax in axes[1]:
        ax.set_xlabel("Temperature")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    export(fig, "temperature_results")


if __name__ == "__main__":
    collect("dev", runs + [name.replace("e3_", "e1_") for name in runs[:6]])
    scores, strokes = collect("final", runs)
    cols = ["digit", "palette", "aligned", "conflict", "gray", "follows_color"]
    print((scores[cols]*100).round(2).to_string())
    contrasts(strokes)
    plot_scores(scores)
