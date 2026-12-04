import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend import config, features, samples, store, training, versions


class DummyModel:
    def save(self, path):
        Path(path).write_bytes(b"fake-head")


class FakeTrainer:
    def __call__(self, x, y, val_x, val_y, class_count, epochs, seed=None, progress=None):
        return {
            "model": DummyModel(),
            "valLoss": 0.4,
            "valAccuracy": 0.85,
            "bestEpoch": 2,
            "epochsRun": epochs,
        }


class FakeExtractor:
    def __init__(self, dim=4):
        self.dim = dim

    def __call__(self, batch):
        return np.stack([
            np.full(self.dim, float(batch[index].mean()), dtype=np.float32)
            for index in range(len(batch))
        ])


class VersionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.model_dir = base / "models" / "mobilenetv3-small"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v1")

        project = store.create_project({"name": "版本测试"}, root=self.root)
        self.pid = project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)
        self._import_clips()

    def tearDown(self):
        self._tmp.cleanup()

    def _import_clips(self):
        for clip, split, labels in (
            ("clip-a", "train", ["cls_0001", "cls_0002"]),
            ("clip-b", "val", ["cls_0001", "cls_0002"]),
        ):
            paths, manifest = [], []
            for frame, label in enumerate(labels):
                name = f"{clip}-{frame}.jpg"
                path = self.images_dir / name
                ok, buffer = cv2.imencode(".jpg", np.full((32, 32, 3), 10 + frame, np.uint8))
                self.assertTrue(ok)
                path.write_bytes(buffer.tobytes())
                paths.append(path)
                manifest.append({
                    "fileName": name, "clipId": clip, "frameId": frame,
                    "tMs": frame * 100, "label": label, "split": split,
                })
            samples.import_clip(self.pid, paths, manifest, root=self.root)
            features.extract_clip(
                self.pid, clip, root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
            )

    def train_once(self):
        return training.train_head(
            self.pid, root=self.root, model_dir=self.model_dir, trainer=FakeTrainer(),
        )

    def checker(self, feature_dim=4, classes=2):
        def run(metadata, weights, model_dir):
            return {"featureDim": feature_dim, "classes": classes}
        return run

    def activate(self, version_id, **kwargs):
        return versions.activate_version(
            self.pid, version_id, root=self.root, model_dir=self.model_dir, **kwargs,
        )

    def project(self):
        return store.load_project(self.pid, root=self.root)

    def test_activate_success_switches_active_version(self):
        result = self.train_once()
        summary = self.activate(result["versionId"], selfcheck=self.checker())
        self.assertEqual(summary["versionId"], "ver_0001")
        self.assertEqual(summary["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(summary["featureDim"], 4)
        self.assertEqual(self.project()["activeVersion"], "ver_0001")

    def test_rejects_bad_or_missing_version(self):
        for version_id in ("ver_9999", "../evil", "", None):
            with self.subTest(version_id=version_id):
                with self.assertRaises(store.ProjectValidationError):
                    self.activate(version_id, selfcheck=self.checker())

    def test_rejects_class_mismatch(self):
        result = self.train_once()
        config.add_class(self.pid, "数字1", root=self.root)
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.activate(result["versionId"], selfcheck=self.checker())
        self.assertIn("类别", str(ctx.exception))
        self.assertIsNone(self.project()["activeVersion"])

    def test_rejects_backbone_digest_change(self):
        result = self.train_once()
        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v2")
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.activate(result["versionId"], selfcheck=self.checker())
        self.assertIn("摘要", str(ctx.exception))

    def test_rejects_selfcheck_dimension_mismatch(self):
        result = self.train_once()
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.activate(result["versionId"], selfcheck=self.checker(feature_dim=3))
        self.assertIn("维度", str(ctx.exception))

    def test_wraps_selfcheck_exception(self):
        result = self.train_once()

        def boom(*_args):
            raise RuntimeError("模型加载失败")

        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.activate(result["versionId"], selfcheck=boom)
        self.assertIn("加载自检失败", str(ctx.exception))

    def test_rejects_missing_weights(self):
        result = self.train_once()
        (self.root / self.pid / "versions" / "ver_0001" / "head.keras").unlink()
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.activate(result["versionId"], selfcheck=self.checker())
        self.assertIn("分类头文件缺失", str(ctx.exception))

    def test_corrupt_metadata_rejected_and_skipped_by_list(self):
        self.train_once()
        path = self.root / self.pid / "versions" / "ver_0001" / "version.json"
        path.write_text("{broken", encoding="utf-8")

        with self.assertRaises(store.ProjectValidationError):
            self.activate("ver_0001", selfcheck=self.checker())
        self.assertEqual(versions.list_versions(self.pid, root=self.root), [])

    def test_list_versions_marks_active_and_skips_broken(self):
        self.train_once()
        self.train_once()
        broken = self.root / self.pid / "versions" / "ver_0009"
        broken.mkdir()

        items = versions.list_versions(self.pid, root=self.root)
        self.assertEqual([item["versionId"] for item in items], ["ver_0001", "ver_0002"])
        self.assertTrue(all(not item["active"] for item in items))

        self.activate("ver_0002", selfcheck=self.checker())
        items = versions.list_versions(self.pid, root=self.root)
        active = {item["versionId"]: item["active"] for item in items}
        self.assertEqual(active, {"ver_0001": False, "ver_0002": True})

    def test_rollback_to_previous_version(self):
        self.train_once()
        self.train_once()
        self.activate("ver_0002", selfcheck=self.checker())
        self.assertEqual(self.project()["activeVersion"], "ver_0002")

        self.activate("ver_0001", selfcheck=self.checker())
        self.assertEqual(self.project()["activeVersion"], "ver_0001")
        metadata = json.loads(
            (self.root / self.pid / "versions" / "ver_0001" / "version.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["versionId"], "ver_0001")

    def test_status_reports_active_version_details(self):
        result = self.train_once()
        self.activate(result["versionId"], selfcheck=self.checker())

        status = config.get_status(self.pid, root=self.root)
        self.assertTrue(status["model"]["ready"])
        self.assertEqual(status["model"]["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(status["model"]["featureDim"], 4)

    def test_status_flags_missing_weights(self):
        result = self.train_once()
        self.activate(result["versionId"], selfcheck=self.checker())
        (self.root / self.pid / "versions" / "ver_0001" / "head.keras").unlink()

        status = config.get_status(self.pid, root=self.root)
        self.assertFalse(status["model"]["ready"])
        self.assertIn("分类头文件缺失", status["model"]["reason"])


if __name__ == "__main__":
    unittest.main()
