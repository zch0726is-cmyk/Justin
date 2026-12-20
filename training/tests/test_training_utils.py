"""Tests that run without torch/coremltools (pure Python + NumPy)."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luma_train import losses, taxonomy  # noqa: E402
from luma_train.data import class_balance_weights, load_scene_manifest, resample_dist, split_of  # noqa: E402
from aesthetic.prepare_pairs import aggregate  # noqa: E402


class TaxonomyTests(unittest.TestCase):
    def test_classes_match_swift_scene_kind(self):
        swift = (ROOT.parent / "LumaCore/Sources/LumaCore/SceneTaxonomy.swift").read_text()
        body = swift.split("public enum SceneKind")[1].split("public var isLandscape")[0]
        cases = re.findall(r"^\s*case (\w+)", body, re.M)
        self.assertEqual(tuple(cases), taxonomy.SCENE_CLASSES)

    def test_places_mapping(self):
        self.assertEqual(taxonomy.map_places365("/s/skyscraper"), "architecture")
        self.assertEqual(taxonomy.map_places365("/l/lake/natural"), "lakeReflection")
        self.assertEqual(taxonomy.map_places365("/c/church/outdoor"), "architecture")
        self.assertEqual(taxonomy.map_places365("/m/mountain_snowy"), "snow")
        self.assertIsNone(taxonomy.map_places365("/a/airfield"))
        for scene in taxonomy.PLACES365_MAP.values():
            self.assertIn(scene, taxonomy.CLASS_INDEX)

    def test_soft_target(self):
        t = taxonomy.soft_target({"portrait": 0.7, "coast": 0.3}, smoothing=0.0)
        self.assertAlmostEqual(sum(t), 1.0)
        self.assertAlmostEqual(t[taxonomy.CLASS_INDEX["portrait"]], 0.7)
        with self.assertRaises(ValueError):
            taxonomy.soft_target({"beach": 1.0})


class LossTests(unittest.TestCase):
    def test_emd_zero_for_identical_and_grows_with_distance(self):
        p = np.zeros((1, 10)); p[0, 4] = 1
        q = np.zeros((1, 10)); q[0, 5] = 1
        r = np.zeros((1, 10)); r[0, 9] = 1
        self.assertAlmostEqual(losses.emd_np(p, p), 0.0)
        self.assertLess(losses.emd_np(p, q), losses.emd_np(p, r))

    def test_expected_score(self):
        d = np.full((1, 10), 0.1)
        self.assertAlmostEqual(float(losses.expected_score_np(d)[0]), 5.5)

    def test_bradley_terry(self):
        self.assertAlmostEqual(losses.bradley_terry_np(np.array([0.0]), np.array([0.0])), np.log(2))
        self.assertLess(losses.bradley_terry_np(np.array([3.0]), np.array([0.0])),
                        losses.bradley_terry_np(np.array([0.0]), np.array([3.0])))
        # weights: a zero-weight pair does not count
        v = losses.bradley_terry_np(np.array([5.0, -5.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0]))
        self.assertAlmostEqual(v, float(np.logaddexp(0, -5.0)))

    def test_agreement_weight(self):
        self.assertEqual(losses.agreement_weight(2, 4), 0.0)
        self.assertGreater(losses.agreement_weight(10, 10), losses.agreement_weight(3, 3))
        self.assertLess(losses.agreement_weight(10, 10), 1.0)

    def test_kendall(self):
        self.assertEqual(losses.kendall_tau([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertEqual(losses.kendall_tau([1, 2, 3], [30, 20, 10]), -1.0)

    def test_cosine_lr(self):
        self.assertAlmostEqual(losses.cosine_lr(0, 100, 1.0, 10), 0.1)
        self.assertAlmostEqual(losses.cosine_lr(100, 100, 1.0, 10), 0.0)


class DataTests(unittest.TestCase):
    def test_resample(self):
        five = resample_dist([0, 0, 1, 0, 0])
        self.assertEqual(len(five), 10)
        self.assertAlmostEqual(sum(five), 1.0)
        self.assertAlmostEqual(five[4] + five[5], 1.0)
        same = resample_dist([1] * 10)
        self.assertTrue(all(abs(v - 0.1) < 1e-12 for v in same))

    def test_split_is_stable_and_grouped(self):
        self.assertEqual(split_of("burst_1"), split_of("burst_1"))
        counts = {"train": 0, "val": 0, "test": 0}
        for i in range(5000):
            counts[split_of(f"k{i}")] += 1
        self.assertGreater(counts["train"], 4000)
        self.assertGreater(counts["val"], 300)

    def test_manifest_and_balance(self):
        rows = [{"path": f"{i}.jpg", "labels": {"food": 1.0}} for i in range(9)]
        rows.append({"path": "x.jpg", "labels": {"snow": 1.0}, "group": "g"})
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        items = load_scene_manifest(f.name)
        self.assertEqual(len(items), 10)
        w = class_balance_weights(items)
        self.assertGreater(w[taxonomy.CLASS_INDEX["snow"]], w[taxonomy.CLASS_INDEX["food"]])


class PairTests(unittest.TestCase):
    def test_aggregate_majority_and_ties(self):
        raw = [
            {"a": "x", "b": "y", "choice": "a", "annotator": "1"},
            {"a": "y", "b": "x", "choice": "b", "annotator": "2"},
            {"a": "x", "b": "y", "choice": "b", "annotator": "3"},
            {"a": "p", "b": "q", "choice": "a", "annotator": "1"},
            {"a": "p", "b": "q", "choice": "b", "annotator": "2"},
        ]
        pairs = aggregate(raw)
        self.assertEqual(len(pairs), 1)              # p/q is a tie and is dropped
        self.assertEqual(pairs[0]["winner"], "x")
        self.assertEqual(pairs[0]["votes_for"], 2)
        self.assertEqual(pairs[0]["votes"], 3)


if __name__ == "__main__":
    unittest.main()
