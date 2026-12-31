"""Infer foreground colors from RGB peaks, independently of digit labels."""
import numpy as np


def fit_levels(peaks, gap=0.1):
    values = np.unique(peaks)
    bands = np.split(values, np.flatnonzero(np.diff(values) > gap) + 1)
    bounds = np.array([(b.min(), b.max()) for b in bands])
    cuts = (bounds[:-1, 1] + bounds[1:, 0]) / 2
    return bounds, cuts


def codes(peaks, bounds, cuts):
    return bounds[np.searchsorted(cuts, peaks), 1]


def recover(rgb, colors):
    """Estimate stroke opacity using the strongest channel and test the 8-bit grid."""
    scale = colors.max(axis=1)[:, None, None]
    if np.any(scale <= 0):
        raise ValueError("Cannot extract a stroke from a blank image")
    raw = rgb.max(axis=1) / scale
    stroke = np.rint(raw * 255).clip(0, 255).astype(np.uint8)
    restored = colors[:, :, None, None] * (stroke[:, None] / np.float32(255))
    error = np.abs(restored - rgb).max(axis=(1, 2, 3))
    return stroke, error
