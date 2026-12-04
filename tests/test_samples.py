import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend import config, samples, store


class SamplesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.project = store.create_project({"name": "导入测试"}, root=self.root)
        self.pid = self.project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def jpeg(self, name, shape=(32, 32, 3), value=120):
        path = self.images_dir / name
        image = np.full(shape, value, dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        path.write_bytes(buffer.tobytes())
        return path

    def rec(self, name, frame=0, label="cls_0002", split="train", clip="clip-1"):
        return {
            "fileName": name,
            "clipId": clip,
            "frameId": frame,
            "tMs": frame * 100,
            "label": label,
            "split": split,
        }

    def test_accepts_valid_clip(self):
        paths = [self.jpeg("f0.jpg"), self.jpeg("f1.jpg")]
        report = samples.validate_clip(
            self.pid, paths, [self.rec("f0.jpg", 0), self.rec("f1.jpg", 1)], root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 2)
        self.assertEqual(report["invalid"], [])
        self.assertEqual(report["clipId"], "clip-1")
        self.assertEqual(report["split"], "train")
        first = report["accepted"][0]
        self.assertEqual(first["imageId"], "clip-1#0")
        self.assertEqual((first["width"], first["height"]), (32, 32))
        self.assertTrue(first["path"].endswith("f0.jpg"))

    def test_accepts_single_path_and_dict_manifest(self):
        path = self.jpeg("f0.jpg")
        report = samples.validate_clip(
            self.pid, str(path),
            {"clipId": "clip-9", "frames": [self.rec("f0.jpg", clip="clip-9")]},
            root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 1)
        self.assertEqual(report["clipId"], "clip-9")

    def test_invalid_images_are_reported_and_others_kept(self):
        self.jpeg("ok.jpg")
        (self.images_dir / "broken.jpg").write_bytes(b"not an image")
        manifest = [
            self.rec("ok.jpg", 0),
            self.rec("broken.jpg", 1),
            self.rec("missing.jpg", 2),
        ]
        report = samples.validate_clip(self.pid, list(self.images_dir.iterdir()), manifest, root=self.root)
        self.assertEqual(report["acceptedCount"], 1)
        reasons = {item["fileName"]: item["reason"] for item in report["invalid"]}
        self.assertIn("无法解码", reasons["broken.jpg"])
        self.assertIn("找不到", reasons["missing.jpg"])

    def test_duplicate_frame_id_rejected(self):
        self.jpeg("f0.jpg")
        report = samples.validate_clip(
            self.pid, [self.images_dir / "f0.jpg"],
            [self.rec("f0.jpg", 0), self.rec("f0.jpg", 0)],
            root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 1)
        self.assertEqual(report["invalid"][0]["reason"], "帧 ID 重复")

    def test_clip_mismatch_rejected(self):
        self.jpeg("f0.jpg")
        report = samples.validate_clip(
            self.pid, [self.images_dir / "f0.jpg"],
            [self.rec("f0.jpg", 0), self.rec("f0.jpg", 1, clip="clip-2")],
            root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 1)
        self.assertIn("clipId", report["invalid"][0]["reason"])

    def test_mixed_split_rejects_whole_clip(self):
        self.jpeg("f0.jpg")
        self.jpeg("f1.jpg")
        with self.assertRaises(store.ProjectValidationError):
            samples.validate_clip(
                self.pid, [self.images_dir / "f0.jpg", self.images_dir / "f1.jpg"],
                [self.rec("f0.jpg", 0, split="train"), self.rec("f1.jpg", 1, split="val")],
                root=self.root,
            )

    def test_field_errors_reported(self):
        self.jpeg("f0.jpg")
        cases = [
            self.rec("f0.jpg", 0, label="cls_9999"),
            {"fileName": "f0.jpg", "clipId": "clip-1", "frameId": 0, "tMs": 0, "label": "cls_0002"},
            self.rec("../f0.jpg", 1),
            {**self.rec("f0.jpg", 2), "frameId": -1},
            {**self.rec("f0.jpg", 3), "frameId": "3"},
            {**self.rec("f0.jpg", 4), "tMs": -1},
            self.rec("f0.jpg", 5, split="test"),
        ]
        for index, record in enumerate(cases):
            with self.subTest(index=index):
                report = samples.validate_clip(
                    self.pid, [self.images_dir / "f0.jpg"], [record], root=self.root,
                )
                self.assertEqual(report["acceptedCount"], 0)
                self.assertEqual(len(report["invalid"]), 1)

    def test_ambiguous_basenames_rejected(self):
        another = self.images_dir / "other"
        another.mkdir()
        self.jpeg("f0.jpg")
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        (another / "f0.jpg").write_bytes(buffer.tobytes())

        report = samples.validate_clip(
            self.pid, [self.images_dir / "f0.jpg", another / "f0.jpg"],
            [self.rec("f0.jpg", 0)],
            root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 0)
        self.assertIn("文件名重复", report["invalid"][0]["reason"])

    def test_duplicate_file_name_rejected(self):
        self.jpeg("f0.jpg")
        report = samples.validate_clip(
            self.pid, [self.images_dir / "f0.jpg"],
            [self.rec("f0.jpg", 0), self.rec("f0.jpg", 1)],
            root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 1)
        self.assertIn("文件名重复", report["invalid"][0]["reason"])

    def test_grayscale_image_is_converted(self):
        self.jpeg("gray.jpg", shape=(24, 24))
        report = samples.validate_clip(
            self.pid, [self.images_dir / "gray.jpg"], [self.rec("gray.jpg", 0)], root=self.root,
        )
        self.assertEqual(report["acceptedCount"], 1)

    def test_empty_or_bad_manifest_raises(self):
        for manifest in ([], {}, {"frames": []}, "nope", 3):
            with self.subTest(manifest=manifest):
                with self.assertRaises(store.ProjectValidationError):
                    samples.validate_clip(self.pid, [], manifest, root=self.root)

    def test_unknown_project_raises(self):
        with self.assertRaises(store.ProjectNotFound):
            samples.validate_clip(
                "prj_000000000000", [], [self.rec("f0.jpg")], root=self.root,
            )


if __name__ == "__main__":
    unittest.main()
