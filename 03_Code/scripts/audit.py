"""Audit the supplied tensor archive without unrestricted pickle loading."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_Code" / "src"))
from palette import fit_levels, codes, recover

OUT = ROOT / "04_Results" / "EDA"


def hashes(batch):
    return [hashlib.sha256(a).hexdigest() for a in np.ascontiguousarray(batch)]


def inspect_split(name, item, model):
    x, y = (item[k].numpy() for k in ("images", "labels"))
    n = len(x)
    stats = dict(keys=list(item), samples=n, shape=x.shape, dtype=str(x.dtype),
                 label_shape=y.shape, label_dtype=str(y.dtype),
                 missing_labels=int(pd.isna(y).sum()), infinite_labels=int(np.isinf(y).sum()),
                 labels=np.unique(y).tolist(), nan=int(np.isnan(x).sum()),
                 infinite=int(np.isinf(x).sum()), minimum=float(x.min()), maximum=float(x.max()))
    if y.shape != (n,) or stats["nan"] or stats["infinite"] or not np.isfinite(y).all():
        raise ValueError(stats)
    peaks = (x.max((2, 3)) + 1) / 2
    if name == "train":
        bounds, cuts = fit_levels(peaks)
        palette = np.unique(codes(peaks, bounds, cuts), axis=0)
        model.update(bounds=bounds, cuts=cuts, palette=palette)
        stats["bands_by_gap"] = {str(g): fit_levels(peaks, g)[0].tolist()
                                 for g in (.05, .1, .2, .3)}
    bounds, cuts, palette = (model[k] for k in ("bounds", "cuts", "palette"))
    colors = codes(peaks, bounds, cuts)
    matches = (colors[:, None] == palette).all(2)
    ids = np.where(matches.any(1), matches.argmax(1), -1)
    if np.any(ids < 0):
        # Explicit achromatic out-of-palette diagnostic, never a fitted color class.
        if not np.all(x[:, 0] == x[:, 1]) or not np.all(x[:, 1] == x[:, 2]):
            raise ValueError("Unexpected RGB outside the training palette")
        colors[:] = peaks.max()
        stats["gray_scale_observed"] = float(peaks.max())
    stats["min_cut_distance"] = float(abs(peaks[:, :, None] - cuts).min())
    stats["distinct_peak_ratios_5dp"] = len(np.unique(
        (peaks / peaks.max(1, keepdims=True)).round(5), axis=0))
    stats["channel_mean"] = x.mean((0, 2, 3), dtype=np.float64).tolist()
    squares = sum(np.square(x[i:i+512], dtype=np.float64).sum((0, 2, 3))
                  for i in range(0, n, 512))
    stats["channel_std"] = np.sqrt(squares / (n * np.prod(x.shape[2:]))
                                   - np.square(stats["channel_mean"])).tolist()
    parts = []
    for start in range(0, n, 512):
        sl = slice(start, start + 512)
        rgb = (x[sl] + 1) / 2
        stroke, error = recover(rgb, colors[sl])
        parts.append(pd.DataFrame(dict(
            split=name, index=np.arange(start, start + len(rgb)), digit=y[sl],
            color=ids[sl], peak=peaks[sl].max(1), max_error=error,
            image_mean=x[sl].mean((1, 2, 3)), image_std=x[sl].std((1, 2, 3)),
            foreground_pixels=(stroke > 0).sum((1, 2)), levels=[
                np.count_nonzero(np.bincount(a.ravel())) for a in stroke],
            rgb_sha256=hashes(x[sl]), stroke_sha256=hashes(stroke),
            mask_sha256=hashes(np.packbits(stroke > 0, axis=2)))))
    frame = pd.concat(parts, ignore_index=True)
    stats["summary"] = frame[["peak", "max_error", "image_mean", "image_std",
                              "foreground_pixels", "levels"]].describe().to_dict()
    stats["black_fraction"] = 1 - frame.foreground_pixels.mean() / np.prod(x.shape[2:])
    print(name, frame.max_error.max(), frame.color.value_counts().to_dict(), flush=True)
    return frame, stats


def overlap(frames):
    rows = []
    for key in ("rgb_sha256", "stroke_sha256", "mask_sha256"):
        for s, a in frames.items():
            rows.append(dict(method=key, first=s, second=s,
                             shared_unique=int((a[key].value_counts() > 1).sum()),
                             matched_rows=int(a[key].duplicated(keep=False).sum())))
        for s, t in combinations(frames, 2):
            a, b = frames[s], frames[t]
            shared = set(a[key]) & set(b[key])
            row = dict(method=key, first=s, second=t, shared_unique=len(shared),
                       matched_rows=int(b[key].isin(shared).sum()))
            if len(a) == len(b):
                same = a[key] == b[key]
                row.update(same_index=int(same.sum()),
                           same_index_and_digit=int((same & (a.digit == b.digit)).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def mask_matches(data, frames, palette):
    pairs = frames["train"].merge(frames["val"], on="mask_sha256", suffixes=("_train", "_val"))
    def strokes(s):
        x = data[s]["images"].numpy()[pairs["index_" + s]]
        return recover((x + 1) / 2, palette[pairs["color_" + s]])[0].astype(int)
    diff = abs(strokes("train") - strokes("val"))
    result = pairs[["index_train", "index_val", "digit_train", "digit_val"]].copy()
    result["changed_pixels"] = (diff > 0).sum((1, 2))
    result["max_delta_8bit"] = diff.max((1, 2))
    result.to_csv(OUT / "mask_matches.csv", index=False)


def compare_pairs(data):
    """Compare continuous, peak-normalized strokes without a gray calibration."""
    normalized = []
    for s in ("val", "test"):
        intensity = data[s]["images"].numpy().max(axis=1) + 1
        normalized.append(intensity / intensity.max((1, 2), keepdims=True))
    errors = np.abs(normalized[0] - normalized[1]).max((1, 2))
    return dict(max_error=float(errors.max()), below_1e_6=int((errors < 1e-6).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "colored_mnist_data.pt")
    path = parser.parse_args().data
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as file:
        stats = dict(sha256=hashlib.file_digest(file, "sha256").hexdigest())
    data = torch.load(path, map_location="cpu", weights_only=True)
    stats["keys"] = list(data)
    model, frames = {}, {}
    for s in ["train"] + [k for k in data if k != "train"]:
        frames[s], stats[s] = inspect_split(s, data[s], model)
    stats["training_model"] = {k: v.tolist() for k, v in model.items()}
    stats["continuous_pairs"] = compare_pairs(data)
    (OUT / "audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    df = pd.concat(frames.values(), ignore_index=True)
    df.to_csv(OUT / "samples.csv", index=False)
    table = overlap(frames)
    table.to_csv(OUT / "overlap.csv", index=False)
    print(table.to_string(index=False))
    for keys in [["digit"], ["color"], ["digit", "color"]]:
        counts = df.groupby(["split"] + keys).size().rename("count").reset_index()
        counts["proportion"] = counts["count"] / counts.groupby("split")["count"].transform("sum")
        counts.to_csv(OUT / ("_".join(keys) + ".csv"), index=False)
    if df.max_error.max() > 1e-6:
        raise ValueError("Stroke reconstruction failed. Review diagnostics before interpreting hashes.")
    mask_matches(data, frames, model["palette"])
    from figures import render
    render(OUT, data, frames, model["palette"])


if __name__ == "__main__":
    main()
