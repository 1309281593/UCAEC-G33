import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend import inference, store, versions


class FakeBackbone:
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)

    def __call__(self, batch):
        return np.tile(self.vector, (len(batch), 1))


class FakeHead:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=np.float32)

    def predict(self, vector, verbose=0):
        return self.probabilities


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        project = store.create_project({"name": "推理测试"}, root=self.root)
        self.pid = project["projectId"]

        directory = self.root / self.pid / "versions" / "ver_0001"
        directory.mkdir(parents=True)
        (directory / "head.keras").write_bytes(b"fake-head")
        (directory / "version.json").write_text(json.dumps({
            "versionId": "ver_0001",
            "classIds": ["cls_0001", "cls_0002"],
            "featureDim": 4,
            "backbone": {"digest": "abc", "preprocessVersion": "v1"},
            "weightsFile": "head.keras",
        }), encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def engine(self, probabilities=[[0.2, 0.8]]):
        return inference.InferenceEngine(
            self.pid, "ver_0001", root=self.root,
            backbone=FakeBackbone([1.0, 2.0, 3.0, 4.0]),
            head=FakeHead(probabilities),
        )

    def test_predict_returns_top1_and_margin(self):
        result = self.engine().predict(np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertEqual(result["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(result["top1Index"], 1)
        self.assertEqual(result["top1ClassId"], "cls_0002")
        self.assertAlmostEqual(result["score"], 0.8, places=6)
        self.assertAlmostEqual(result["margin"], 0.6, places=6)
        self.assertEqual(len(result["probabilities"]), 2)
        self.assertGreaterEqual(result["latencyMs"], 0.0)

    def test_rejects_class_count_mismatch(self):
        with self.assertRaises(store.ProjectError):
            self.engine([[0.2, 0.5, 0.3]]).predict(np.zeros((16, 16, 3), dtype=np.uint8))

    def test_rejects_non_finite_probabilities(self):
        with self.assertRaises(store.ProjectError):
            self.engine([[0.2, float("nan")]]).predict(np.zeros((16, 16, 3), dtype=np.uint8))

    def test_rejects_missing_weights(self):
        (self.root / self.pid / "versions" / "ver_0001" / "head.keras").unlink()
        with self.assertRaises(store.ProjectError):
            self.engine()

    def test_rejects_bad_version_id(self):
        with self.assertRaises(store.ProjectValidationError):
            versions.load_version(self.pid, "../ver_0001", root=self.root)
        with self.assertRaises(store.ProjectValidationError):
            versions.load_version(self.pid, "ver_9999", root=self.root)


if __name__ == "__main__":
    unittest.main()
