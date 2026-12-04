import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from backend import config, samples, store


class ImportClipTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.project = store.create_project({"name": "落盘测试"}, root=self.root)
        self.pid = self.project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)
        self.clip_dir = self.root / self.pid / "samples" / "clip-1"

    def tearDown(self):
        self._tmp.cleanup()

    def jpeg(self, name, directory=None, value=120):
        directory = directory or self.images_dir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        image = np.full((32, 32, 3), value, dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        path.write_bytes(buffer.tobytes())
        return path

    def rec(self, name, frame=0, split="train", clip="clip-1"):
        return {
            "fileName": name,
            "clipId": clip,
            "frameId": frame,
            "tMs": frame * 100,
            "label": "cls_0002",
            "split": split,
        }

    def test_import_writes_images_and_manifest(self):
        paths = [self.jpeg("f0.jpg"), self.jpeg("f1.jpg")]
        report = samples.import_clip(
            self.pid, paths, [self.rec("f0.jpg", 0), self.rec("f1.jpg", 1)], root=self.root,
        )
        self.assertEqual((report["acceptedCount"], report["existingCount"]), (2, 0))
        self.assertEqual(report["invalid"], [])
        self.assertTrue((self.clip_dir / "f0.jpg").is_file())
        self.assertTrue((self.clip_dir / "f1.jpg").is_file())

        data = json.loads((self.clip_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(data["clipId"], "clip-1")
        self.assertEqual(data["split"], "train")
        self.assertEqual(len(data["frames"]), 2)
        self.assertEqual(data["frames"][0]["storedName"], "f0.jpg")
        self.assertEqual(data["frames"][0]["imageId"], "clip-1#0")

    def test_reimport_returns_existing_without_duplicates(self):
        paths = [self.jpeg("f0.jpg"), self.jpeg("f1.jpg")]
        manifest = [self.rec("f0.jpg", 0), self.rec("f1.jpg", 1)]
        samples.import_clip(self.pid, paths, manifest, root=self.root)

        report = samples.import_clip(self.pid, paths, manifest, root=self.root)
        self.assertEqual((report["acceptedCount"], report["existingCount"]), (0, 2))
        self.assertEqual(report["existing"][0]["imageId"], "clip-1#0")
        files = sorted(path.name for path in self.clip_dir.glob("*.jpg"))
        self.assertEqual(files, ["f0.jpg", "f1.jpg"])
        data = json.loads((self.clip_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["frames"]), 2)

    def test_partial_failure_keeps_valid_records(self):
        self.jpeg("ok.jpg")
        (self.images_dir / "broken.jpg").write_bytes(b"not an image")
        manifest = [self.rec("ok.jpg", 0), self.rec("broken.jpg", 1), self.rec("missing.jpg", 2)]
        report = samples.import_clip(self.pid, list(self.images_dir.iterdir()), manifest, root=self.root)
        self.assertEqual(report["acceptedCount"], 1)
        self.assertEqual(len(report["invalid"]), 2)
        data = json.loads((self.clip_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([frame["fileName"] for frame in data["frames"]], ["ok.jpg"])

    def test_copy_failure_is_reported_and_manifest_skipped(self):
        path = self.jpeg("f0.jpg")
        with mock.patch("backend.samples.shutil.copy2", side_effect=OSError("boom")):
            report = samples.import_clip(self.pid, [path], [self.rec("f0.jpg", 0)], root=self.root)
        self.assertEqual(report["acceptedCount"], 0)
        self.assertTrue(any("复制失败" in item["reason"] for item in report["invalid"]))
        self.assertFalse((self.clip_dir / "manifest.json").exists())

    def test_split_mismatch_with_existing_clip_raises(self):
        first = self.jpeg("f0.jpg")
        samples.import_clip(self.pid, [first], [self.rec("f0.jpg", 0, split="train")], root=self.root)

        second = self.jpeg("f2.jpg")
        with self.assertRaises(store.ProjectValidationError):
            samples.import_clip(self.pid, [second], [self.rec("f2.jpg", 2, split="val")], root=self.root)
        self.assertFalse((self.clip_dir / "f2.jpg").exists())

    def test_name_collision_across_imports_uses_suffix(self):
        first = self.jpeg("f0.jpg")
        samples.import_clip(self.pid, [first], [self.rec("f0.jpg", 0)], root=self.root)

        other = self.images_dir / "other"
        second = self.jpeg("f0.jpg", directory=other, value=200)
        report = samples.import_clip(self.pid, [second], [self.rec("f0.jpg", 1)], root=self.root)

        self.assertEqual(report["acceptedCount"], 1)
        self.assertEqual(report["accepted"][0]["storedName"], "f0__1.jpg")
        self.assertTrue((self.clip_dir / "f0.jpg").is_file())
        self.assertTrue((self.clip_dir / "f0__1.jpg").is_file())
        data = json.loads((self.clip_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["frames"]), 2)

    def test_bad_clip_id_is_rejected(self):
        path = self.jpeg("f0.jpg")
        for clip in ("../evil", "a/b", "has space", ""):
            with self.subTest(clip=clip):
                with self.assertRaises(store.ProjectValidationError):
                    samples.import_clip(
                        self.pid, [path], [self.rec("f0.jpg", 0, clip=clip)], root=self.root,
                    )

    def test_corrupt_existing_manifest_raises(self):
        self.clip_dir.mkdir(parents=True)
        (self.clip_dir / "manifest.json").write_text("{broken", encoding="utf-8")
        path = self.jpeg("f0.jpg")
        with self.assertRaises(store.ProjectValidationError):
            samples.import_clip(self.pid, [path], [self.rec("f0.jpg", 0)], root=self.root)

    def test_all_invalid_creates_no_clip_directory(self):
        report = samples.import_clip(
            self.pid, [], [self.rec("missing.jpg", 0)], root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 0)
        self.assertFalse(self.clip_dir.exists())


if __name__ == "__main__":
    unittest.main()
