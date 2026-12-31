"""Regression checks for the specific archive after running audit.py."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from palette import recover

OUT = CODE.parent / "04_Results" / "EDA"


class TestAudit(unittest.TestCase):
    def test_roundtrip(self):
        alpha = np.arange(256, dtype=np.uint8).reshape(1, 16, 16)
        colors = np.array([[0, 127, 127], [0, 255, 255]], dtype=np.float32) / 255
        x = alpha[:, None] / np.float32(255) * colors[:, :, None, None]
        stroke, error = recover(((2*x - 1) + 1)/2, colors)
        np.testing.assert_array_equal(stroke, np.repeat(alpha, 2, axis=0))
        self.assertLess(error.max(), 1e-6)

    def test_archive(self):
        info = json.loads((OUT / "audit.json").read_text())
        self.assertEqual(len(info["training_model"]["palette"]), 10)
        self.assertEqual(info["continuous_pairs"]["below_1e_6"], 10000)
        for s in info["keys"]:
            for field in ["missing_labels", "nan", "infinite", "infinite_labels"]:
                self.assertEqual(info[s][field], 0)
        df = pd.read_csv(OUT / "samples.csv")
        self.assertEqual(len(df), 80000)
        self.assertFalse(df.isna().any().any())
        self.assertLess(df.max_error.max(), 1e-6)
        self.assertTrue(df.rgb_sha256.is_unique)
        self.assertEqual(df.stroke_sha256.nunique(), 70000)
        train, val, test = [df[df.split == s] for s in ("train", "val", "test")]
        self.assertFalse(set(train.stroke_sha256) & set(val.stroke_sha256))
        for key in ["digit", "stroke_sha256"]:
            np.testing.assert_array_equal(val[key].values, test[key].values)
        self.assertTrue((test.color == -1).all())
        self.assertEqual(len(df[df.color >= 0].groupby(["digit", "color"])), 10)

    def test_exports(self):
        for stem in ["grid_train", "grid_val", "grid_test", "association",
                     "distributions", "palette_pairs", "peak_bands"]:
            with Image.open(OUT / (stem + ".png")) as image:
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
                image.verify()
            self.assertTrue((OUT / (stem + ".pdf")).read_bytes().startswith(b"%PDF"))
