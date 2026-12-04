import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend import config, dataset, features, samples, store


class FakeExtractor:
    def __init__(self, dim=4):
        self.dim = dim

    def __call__(self, batch):
        return np.stack([
            np.full(self.dim, float(batch[index].mean()), dtype=np.float32)
            for index in range(len(batch))
        ])


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.model_dir = base / "models" / "mobilenetv3-small"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v1")

        project = store.create_project({"name": "数据集测试"}, root=self.root)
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

    def import_frames(self, clip, split, labels, start=0):
        paths, manifest = [], []
        for offset, label in enumerate(labels):
            frame = start + offset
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
        return samples.import_clip(self.pid, paths, manifest, root=self.root)

    def extract(self, clip):
        return features.extract_clip(
            self.pid, clip, root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )

    def build(self):
        return dataset.build_dataset(self.pid, root=self.root, model_dir=self.model_dir)

    def manifest_path(self, clip):
        return self.root / self.pid / "samples" / clip / "manifest.json"

    def edit_manifest(self, clip, mutate):
        path = self.manifest_path(clip)
        data = json.loads(path.read_text(encoding="utf-8"))
        mutate(data["frames"])
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_builds_aligned_split_without_leakage(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        self.extract("clip-a")
        self.extract("clip-b")

        data = self.build()
        self.assertEqual(data["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(data["labelIndex"], {"cls_0001": 0, "cls_0002": 1})
        self.assertEqual(data["featureDim"], 4)
        self.assertEqual(data["train"]["x"].shape, (3, 4))
        self.assertEqual(data["val"]["x"].shape, (2, 4))
        self.assertEqual(sorted(data["train"]["y"].tolist()), [0, 1, 1])
        self.assertEqual(sorted(data["val"]["y"].tolist()), [0, 1])
        self.assertTrue(all(item.startswith("clip-a#") for item in data["train"]["imageIds"]))
        self.assertTrue(all(item.startswith("clip-b#") for item in data["val"]["imageIds"]))
        self.assertEqual(data["counts"]["cls_0001"], {"train": 1, "val": 1})
        self.assertEqual(data["counts"]["cls_0002"], {"train": 2, "val": 1})
        self.assertEqual(data["missingFeatures"], [])
        self.assertEqual(data["emptyClasses"], [])
        self.assertEqual(
            data["clips"],
            [{"clipId": "clip-a", "split": "train", "frameCount": 3},
             {"clipId": "clip-b", "split": "val", "frameCount": 2}],
        )

    def test_missing_features_are_reported(self):
        self.import_frames("clip-a", "train", ["cls_0002", "cls_0002"])
        self.extract("clip-a")
        cache = features.cache_path(self.pid, root=self.root, model_dir=self.model_dir)
        (cache / "clip-a#1.npy").unlink()

        data = self.build()
        self.assertEqual(data["train"]["x"].shape, (1, 4))
        self.assertEqual(len(data["missingFeatures"]), 1)
        self.assertEqual(data["missingFeatures"][0]["imageId"], "clip-a#1")
        self.assertEqual(data["counts"]["cls_0002"]["train"], 1)

    def test_mixed_split_in_clip_raises(self):
        self.import_frames("clip-a", "train", ["cls_0002", "cls_0002"])
        self.edit_manifest("clip-a", lambda frames: frames[1].update(split="val"))
        with self.assertRaises(store.ProjectValidationError):
            self.build()

    def test_unknown_label_raises(self):
        self.import_frames("clip-a", "train", ["cls_0002"])
        self.edit_manifest("clip-a", lambda frames: frames[0].update(label="cls_9999"))
        with self.assertRaises(store.ProjectValidationError):
            self.build()

    def test_dimension_mismatch_raises(self):
        self.import_frames("clip-a", "train", ["cls_0002", "cls_0002"])
        self.extract("clip-a")
        cache = features.cache_path(self.pid, root=self.root, model_dir=self.model_dir)
        np.save(cache / "clip-a#1.npy", np.zeros(3, dtype=np.float32))
        with self.assertRaises(store.ProjectError):
            self.build()

    def test_empty_project_reports_empty_classes(self):
        data = self.build()
        self.assertEqual(data["train"]["x"].shape, (0, 0))
        self.assertEqual(data["val"]["y"].shape, (0,))
        self.assertIsNone(data["featureDim"])
        self.assertEqual(data["clips"], [])
        self.assertEqual(data["emptyClasses"], ["cls_0001", "cls_0002"])

    def test_class_without_samples_is_flagged(self):
        self.import_frames("clip-a", "train", ["cls_0002"])
        self.extract("clip-a")
        data = self.build()
        self.assertEqual(data["emptyClasses"], ["cls_0001"])
        self.assertEqual(data["counts"]["cls_0001"], {"train": 0, "val": 0})


if __name__ == "__main__":
    unittest.main()
