"""Visualize matched recolorings at the middle temperature."""
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from results import plt, root, export, styles, summary

fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.5))
frames = []
for row, (view, (name, _, _)) in enumerate(styles.items()):
    folder = root / "probes/final" / f"e3_s42_{view}_t0.2"
    with np.load(folder / "features.npz") as data:
        x = data["features"].astype(np.float32)
        y = data["digit"]
    # First 20 strokes per digit from the seeded held-out sample, each in all ten colors.
    ids = np.concatenate([np.flatnonzero(y == i)[:20] for i in range(10)])
    with np.load(folder / "predictions.npz") as preds:
        original = preds["index"][ids]
    if row == 0:
        ref = original
    np.testing.assert_array_equal(original, ref)
    features = normalize(x[ids].reshape(-1, 512))
    with threadpool_limits(limits=2):
        xy = TSNE(perplexity=30, max_iter=1000, random_state=42,
                  init="pca", learning_rate="auto").fit_transform(features)
    labels = [np.repeat(y[ids], 10), np.tile(np.arange(10), len(ids))]
    frames.append(pd.DataFrame(dict(view=view, index=np.repeat(original, 10),
                                    digit=labels[0], palette=labels[1], x=xy[:,0], y=xy[:,1])))
    for col, lab in enumerate(labels):
        ax = axes[row, col]
        points = ax.scatter(*xy.T, c=lab, cmap="tab10", vmin=-.5, vmax=9.5, s=4, linewidth=0)
        ax.set(xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="datalim")
        for spine in ax.spines.values():
            spine.set_color("#cdd4db")
        if row == 0:
            ax.set_title(["Digit label", "Palette ID"][col], weight="bold")
        if col == 0:
            ax.set_ylabel(name, weight="bold")
fig.subplots_adjust(hspace=.05, wspace=.04, bottom=.13, top=.93, left=.07, right=.99)
fig.colorbar(points, cax=fig.add_axes([.18,.065,.7,.022]), orientation="horizontal",
             ticks=range(10))
export(fig, "tsne_tau02")
pd.concat(frames).to_csv(summary / "tsne_tau02.csv", index=False)
