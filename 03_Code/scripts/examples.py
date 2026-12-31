"""Illustrate actual held-out predictions with the same strokes in three conditions."""
import sys
import numpy as np
import pandas as pd
import torch

from presentation import RESULTS, INK, MUTED, ORANGE, TEAL, plt, save

sys.path.insert(0, str(RESULTS.parent / "03_Code" / "src"))
from palette import recover


def single_example(original, red, predictions, row, original_id, red_id, out):
    """Show how the same two classifiers respond to a single recoloring."""
    fig = plt.figure(figsize=(10, 5.45))
    fig.text(.025, .92, "What happens when a 3 turns red?", fontsize=20, weight="bold")
    fig.text(.025, .845, "Both digit classifiers learned from examples where every 3 was purple and every 7 was red.",
             color=MUTED, fontsize=12)
    for x, label, image, color in [(.545, "Original 3", original, original_id),
                                   (.825, "Same 3 in red", red, red_id)]:
        fig.text(x, .73, label, ha="center", weight="bold", fontsize=13)
        ax = fig.add_axes([x-.071, .435, .142, .26])
        ax.imshow(image.transpose(1, 2, 0), interpolation="nearest")
        ax.set_axis_off()
        for y, pred in zip([.32, .18], predictions):
            guess = pred["aligned"][row, color]
            fig.text(x, y, f"Predicts {guess}", ha="center", va="center", fontsize=16,
                     weight="bold", color=TEAL if guess == 3 else ORANGE)
    fig.text(.025, .44, "During SimCLR pretraining", color=MUTED, fontsize=11)
    for height, label in [(.32, "Kept the original color"), (.18, "Randomized the color")]:
        fig.text(.025, height, label, va="center", weight="bold", fontsize=14)
    fig.text(.025, .04, "One held-out example   /   Temperature 0.2   /   Seed 42   /   Only the foreground color changes",
             fontsize=10, color=MUTED)
    save(fig, out, "red_three")


def main():
    out = RESULTS / "figures" / "seed42"
    out.mkdir(parents=True, exist_ok=True)
    archive = torch.load(RESULTS.parent / "colored_mnist_data.pt", map_location="cpu",
                         weights_only=True, mmap=True)
    palette = pd.read_csv(RESULTS / "EDA/palette.csv").sort_values("color")
    colors = palette[["R", "G", "B"]].to_numpy(dtype=np.float32)/255
    red = int(palette.loc[palette.digit == 7, "color"].item())
    predictions = []
    for policy in ("preserve", "invariant"):
        path = RESULTS / "probes/final" / f"e3_s42_{policy}_t0.2"
        with np.load(path / "predictions.npz") as data:
            predictions.append(dict(data))
    a, b = predictions
    for field in ("index", "target", "original_color"):
        np.testing.assert_array_equal(a[field], b[field])

    fig = plt.figure(figsize=(11, 5.25))
    fig.text(.025, .925, "Same handwriting, different colors", fontsize=18, weight="bold")
    fig.text(.025, .86, "Predictions from two aligned digit probes   /   SimCLR at τ = 0.2   /   Seed 42",
             color=MUTED, fontsize=11)
    records = []
    for group, digit in enumerate([0, 3, 8]):
        # First in the fixed evaluation order for each illustrated class.
        row = np.flatnonzero(a["target"] == digit)[0]
        index, original = a["index"][row], a["original_color"][row]
        x = (archive["val"]["images"][index].numpy()+1)/2
        gray = (archive["test"]["images"][index].numpy()+1)/2
        stroke, err = recover(x[None], colors[[original]])
        assert err.item() < 1e-6
        recolored = (stroke[0, None]/255)*colors[red, :, None, None]
        if digit == 3:
            single_example(x, recolored, predictions, row, original, red, out)
        center = .31+.274*group
        fig.text(center, .75, f"True digit  {digit}", ha="center", fontsize=13, weight="bold")
        for column, (label, image, code) in enumerate([
                ("Original", x, original), ("Red", recolored, red), ("Gray", gray, None)]):
            pos = center+.082*(column-1)
            ax = fig.add_axes([pos-.038, .475, .076, .16])
            ax.imshow(image.transpose(1, 2, 0), interpolation="nearest")
            ax.set_axis_off()
            fig.text(pos, .655, label, ha="center", fontsize=10)
            record = dict(held_index=index, digit=digit, condition=label, color=code)
            for key, pred, height in zip(["preserved", "randomized"], predictions, [.35, .22]):
                value = pred["gray"][row] if code is None else pred["aligned"][row, code]
                record[key] = value
                fig.text(pos, height, str(value), fontsize=18, weight="bold", ha="center",
                         va="center", color=TEAL if value == digit else ORANGE)
            records.append(record)
    fig.text(.025, .48, "Training views", fontsize=10, color=MUTED)
    for height, label in [(.35, "Color preserved"), (.22, "Color randomized")]:
        fig.text(.025, height, label, weight="bold", fontsize=11, va="center")
    fig.text(.025, .07, "Red was paired with 7 during training. Both classifiers misread the illustrated 8 in at least one view.",
             color=MUTED, fontsize=10)
    fig.text(.80, .07, "Correct", weight="bold", color=TEAL)
    fig.text(.89, .07, "Incorrect", weight="bold", color=ORANGE)
    pd.DataFrame(records).to_csv(out / "prediction_examples.csv", index=False)
    save(fig, out, "prediction_examples")


if __name__ == "__main__":
    main()
