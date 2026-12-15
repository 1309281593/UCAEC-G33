import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend import config, features, samples, store, training


class DummyModel:
    def save(self, path):
        Path(path).write_bytes(b"fake-head")


class FakeTrainer:
    def __init__(self):
        self.calls = 0
        self.last = None

    def __call__(self, x, y, val_x, val_y, class_count, epochs, seed=None):
        self.calls += 1
        self.last = {
            "x": x.shape, "y": y.shape, "val_x": val_x.shape, "val_y": val_y.shape,
            "class_count": class_count, "epochs": epochs, "seed": seed,
        }
        return {
            "model": DummyModel(),
            "valLoss": 0.2,
            "valAccuracy": 0.9,
            "bestEpoch": 2,
            "epochsRun": 3,
        }


class FakeExtractor:
    def __init__(self, dim=4):
        self.dim = dim

    def __call__(self, batch):
        return np.stack([
            np.full(self.dim, float(batch[index].mean()), dtype=np.float32)
            for index in range(len(batch))
        ])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.model_dir = base / "models" / "mobilenetv3-small"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v1")

        project = store.create_project({"name": "训练测试"}, root=self.root)
        self.pid = project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def jpeg(self, name, value):
        path = self.images_dir / name
        image = np.full((32, 32, 3), value, dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        path.write_bytes(buffer.tobytes())
        return path

    def import_frames(self, clip, split, labels):
        paths, manifest = [], []
        for frame, label in enumerate(labels):
            name = f"{clip}-{frame}.jpg"
            paths.append(self.jpeg(name, 10 + frame))
            manifest.append({
                "fileName": name,
                "clipId": clip,
                "frameId": frame,
                "tMs": frame * 100,
                "label": label,
                "split": split,
            })
        samples.import_clip(self.pid, paths, manifest, root=self.root)

    def extract(self, clip):
        features.extract_clip(
            self.pid, clip, root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )

    def train(self, trainer, **kwargs):
        return training.train_head(
            self.pid, root=self.root, model_dir=self.model_dir, trainer=trainer, **kwargs,
        )

    def project(self):
        return store.load_project(self.pid, root=self.root)

    def test_trains_and_saves_candidate(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        self.extract("clip-b")

        trainer = FakeTrainer()
        result = self.train(trainer, epochs=3, seed=7)

        self.assertEqual(result["versionId"], "ver_0001")
        self.assertEqual(result["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(trainer.calls, 1)
        self.assertEqual(
            trainer.last,
            {"x": (3, 4), "y": (3,), "val_x": (2, 4), "val_y": (2,),
             "class_count": 2, "epochs": 3, "seed": 7},
        )

        version_dir = self.root / self.pid / "versions" / "ver_0001"
        self.assertEqual((version_dir / "head.keras").read_bytes(), b"fake-head")
        metadata = json.loads((version_dir / "version.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(metadata["featureDim"], 4)
        self.assertEqual(metadata["weightsFile"], "head.keras")
        self.assertEqual(metadata["backbone"]["digest"], features.backbone_digest(self.model_dir / "saved_model.pb"))
        self.assertEqual(metadata["backbone"]["preprocessVersion"], features.PREPROCESS_VERSION)
        self.assertEqual(
            metadata["metrics"],
            {"valLoss": 0.2, "valAccuracy": 0.9, "bestEpoch": 2, "epochsRun": 3,
             "trainSamples": 3, "valSamples": 2, "trainSeconds": metadata["metrics"]["trainSeconds"]},
        )
        self.assertEqual(result["metrics"], metadata["metrics"])

        project = self.project()
        self.assertIsNone(project["activeVersion"])
        self.assertEqual(project["counters"]["version"], 2)

    def test_second_training_allocates_next_version(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        self.extract("clip-b")

        first = self.train(FakeTrainer())
        second = self.train(FakeTrainer())
        self.assertEqual((first["versionId"], second["versionId"]), ("ver_0001", "ver_0002"))

    def test_requires_validation_split(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.train(FakeTrainer())
        self.assertIn("验证集为空", str(ctx.exception))
        self.assertEqual(self.project()["counters"]["version"], 1)

    def test_quick_training_does_not_claim_validation_metrics(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        metrics = self.train(FakeTrainer(), allow_unvalidated=True)["metrics"]
        self.assertEqual(metrics["valSamples"], 0)
        self.assertIsNone(metrics["valAccuracy"])
        self.assertIsNone(metrics["valLoss"])

    def test_requires_features(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.train(FakeTrainer())
        self.assertIn("特征", str(ctx.exception))

    def test_rejects_class_without_training_samples(self):
        self.import_frames("clip-a", "train", ["cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        self.extract("clip-b")
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.train(FakeTrainer())
        self.assertIn("缺少训练样本", str(ctx.exception))

    def test_trainer_failure_leaves_no_version_directory(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        self.extract("clip-b")

        def boom(*args, **kwargs):
            raise RuntimeError("训练失败")

        with self.assertRaises(RuntimeError):
            self.train(boom)
        self.assertFalse((self.root / self.pid / "versions" / "ver_0001").exists())

    def test_class_order_in_metadata_follows_project(self):
        config.add_class(self.pid, "数字1", root=self.root)
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002", "cls_0003"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002", "cls_0003"])
        self.extract("clip-a")
        self.extract("clip-b")

        trainer = FakeTrainer()
        self.train(trainer)
        self.assertEqual(trainer.last["class_count"], 3)
        metadata = json.loads(
            (self.root / self.pid / "versions" / "ver_0001" / "version.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["classIds"], ["cls_0001", "cls_0002", "cls_0003"])


if __name__ == "__main__":
    unittest.main()
