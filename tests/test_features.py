import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend import config, features, samples, store


class FakeExtractor:
    def __init__(self, dim=4):
        self.dim = dim
        self.calls = 0
        self.batch_sizes = []

    def __call__(self, batch):
        self.calls += 1
        self.batch_sizes.append(len(batch))
        assert batch.dtype == np.float32
        assert batch.shape[1:] == (224, 224, 3)
        return np.stack([
            np.full(self.dim, float(batch[index].mean()), dtype=np.float32)
            for index in range(len(batch))
        ])


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.model_dir = base / "models" / "mobilenetv3-small"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v1")

        project = store.create_project({"name": "特征测试"}, root=self.root)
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

    def import_frames(self, count=3, start=0, clip="clip-1", split="train"):
        paths, manifest = [], []
        for offset in range(count):
            frame = start + offset
            paths.append(self.jpeg(f"f{frame}.jpg", 10 + frame))
            manifest.append({
                "fileName": f"f{frame}.jpg",
                "clipId": clip,
                "frameId": frame,
                "tMs": frame * 100,
                "label": "cls_0002",
                "split": split,
            })
        return samples.import_clip(self.pid, paths, manifest, root=self.root)

    def cache_dir(self, digest):
        return self.root / self.pid / "features" / features.PREPROCESS_VERSION / digest

    def test_extract_then_cache_hit(self):
        self.import_frames(3)
        run = FakeExtractor()
        first = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=run,
        )
        self.assertEqual((first["total"], first["computed"], first["cached"]), (3, 3, 0))
        self.assertEqual(first["featureDim"], 4)
        self.assertEqual(first["failed"], [])
        self.assertEqual(run.calls, 1)
        self.assertEqual(run.batch_sizes, [3])

        digest = features.backbone_digest(self.model_dir / "saved_model.pb")
        cache = self.cache_dir(digest)
        for frame in range(3):
            self.assertTrue((cache / f"clip-1#{frame}.npy").is_file())

        second = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=run,
        )
        self.assertEqual((second["computed"], second["cached"]), (0, 3))
        self.assertEqual(run.calls, 1)

    def test_batches_are_split(self):
        self.import_frames(features.BATCH_SIZE + 1)
        run = FakeExtractor()
        result = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=run,
        )
        self.assertEqual(result["computed"], features.BATCH_SIZE + 1)
        self.assertEqual(run.batch_sizes, [features.BATCH_SIZE, 1])

    def test_corrupt_cache_is_recomputed(self):
        self.import_frames(3)
        features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )
        digest = features.backbone_digest(self.model_dir / "saved_model.pb")
        (self.cache_dir(digest) / "clip-1#1.npy").write_bytes(b"junk")

        result = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )
        self.assertEqual((result["computed"], result["cached"]), (1, 2))

    def test_missing_image_reported(self):
        self.import_frames(3)
        (self.root / self.pid / "samples" / "clip-1" / "f1.jpg").unlink()

        result = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )
        self.assertEqual((result["computed"], result["cached"]), (2, 0))
        self.assertEqual(len(result["failed"]), 1)
        self.assertEqual(result["failed"][0]["imageId"], "clip-1#1")

    def test_backbone_digest_change_invalidates_cache(self):
        self.import_frames(3)
        first = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )
        self.assertEqual(first["computed"], 3)

        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v2")
        second = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )
        self.assertEqual((second["computed"], second["cached"]), (3, 0))
        versions = list((self.root / self.pid / "features" / features.PREPROCESS_VERSION).iterdir())
        self.assertEqual(len(versions), 2)

    def test_all_images_missing(self):
        self.import_frames(2)
        for name in ("f0.jpg", "f1.jpg"):
            (self.root / self.pid / "samples" / "clip-1" / name).unlink()

        result = features.extract_clip(
            self.pid, "clip-1", root=self.root, model_dir=self.model_dir, extractor=FakeExtractor(),
        )
        self.assertEqual((result["computed"], result["cached"], len(result["failed"])), (0, 0, 2))
        digest = features.backbone_digest(self.model_dir / "saved_model.pb")
        self.assertFalse(self.cache_dir(digest).exists())

    def test_preprocess_converts_bgr_to_rgb_unit_range(self):
        image = np.zeros((10, 12, 3), dtype=np.uint8)
        image[..., 0] = 255  # BGR 的蓝色通道

        output = features.preprocess(image)
        self.assertEqual(output.shape, (features.IMAGE_SIZE, features.IMAGE_SIZE, 3))
        self.assertEqual(output.dtype, np.float32)
        self.assertAlmostEqual(float(output[..., 2].mean()), 1.0, places=5)
        self.assertAlmostEqual(float(output[..., 0].mean()), 0.0, places=5)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_unknown_clip_raises(self):
        with self.assertRaises(store.ProjectError):
            features.extract_clip(
                self.pid, "clip-404", root=self.root, model_dir=self.model_dir,
                extractor=FakeExtractor(),
            )

    def test_missing_backbone_file_raises(self):
        self.import_frames(1)
        with self.assertRaises(store.ProjectError):
            features.extract_clip(
                self.pid, "clip-1", root=self.root,
                model_dir=self.model_dir / "missing", extractor=FakeExtractor(),
            )


if __name__ == "__main__":
    unittest.main()
