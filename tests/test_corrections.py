import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend import config, corrections, samples, store
from backend.events import EventStore


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "projects"
        project = store.create_project({"name": "纠正测试"}, root=self.root)
        self.pid = project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)

        self.events = EventStore()
        self.events.record(self.pid, {
            "eventId": "evt_0001", "sessionId": "ses_0001", "frameId": 3,
            "source": "camera", "tMs": 200.0, "classId": "cls_0002",
            "ruleId": "rul_0001", "type": "pose", "versionId": "ver_0001",
            "actionId": "act_0001", "launch": {"result": "PREVIEW"},
        }, root=self.root)
        crop = np.full((8, 8, 3), 100, dtype=np.uint8)
        self.events.save_frames(self.pid, "evt_0001", [
            {"stage": "before", "frameId": 2, "tMs": 100, "bgr": crop},
            {"stage": "trigger", "frameId": 3, "tMs": 200, "bgr": crop},
            {"stage": "after", "frameId": 4, "tMs": 300, "bgr": crop},
        ], root=self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def correct(self, labels):
        return corrections.correct_frames(self.pid, "evt_0001", labels, root=self.root)

    def manifest(self):
        path = self.root / self.pid / "samples" / "fix-evt_0001" / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_adds_samples_and_is_discoverable(self):
        summary = self.correct({3: "cls_0002", 2: "cls_0001"})
        self.assertEqual(summary["added"], 2)
        self.assertEqual(summary["total"], 2)
        manifest = self.manifest()
        self.assertEqual(manifest["split"], "train")
        self.assertEqual(manifest["clipId"], "fix-evt_0001")
        labels = {item["frameId"]: item["label"] for item in manifest["frames"]}
        self.assertEqual(labels, {2: "cls_0001", 3: "cls_0002"})
        self.assertTrue((self.root / self.pid / "samples" / "fix-evt_0001" / "trigger_3.jpg").is_file())

        clips = samples.list_clips(self.pid, root=self.root)
        self.assertEqual([item["clipId"] for item in clips], ["fix-evt_0001"])
        self.assertEqual(len(clips[0]["frames"]), 2)

    def test_duplicate_frames_are_deduplicated(self):
        self.correct({3: "cls_0002"})
        summary = self.correct({3: "cls_0002"})
        self.assertEqual(summary["added"], 0)
        self.assertEqual(summary["unchanged"], 1)
        self.assertEqual(summary["total"], 1)

    def test_relabel_updates_existing_frame(self):
        self.correct({3: "cls_0002"})
        summary = self.correct({3: "cls_0001"})
        self.assertEqual(summary["updated"], 1)
        self.assertEqual(self.manifest()["frames"][0]["label"], "cls_0001")

    def test_discard_removes_frame(self):
        self.correct({3: "cls_0002", 2: "cls_0002"})
        summary = self.correct({2: None})
        self.assertEqual(summary["discarded"], 1)
        self.assertEqual(summary["total"], 1)
        self.assertFalse((self.root / self.pid / "samples" / "fix-evt_0001" / "before_2.jpg").exists())

    def test_discard_last_frame_removes_clip(self):
        self.correct({3: "cls_0002"})
        summary = self.correct({3: None})
        self.assertEqual(summary["total"], 0)
        self.assertFalse((self.root / self.pid / "samples" / "fix-evt_0001").exists())

    def test_rejects_unknown_label_without_writing(self):
        with self.assertRaises(store.ProjectValidationError):
            self.correct({3: "cls_9999"})
        self.assertFalse((self.root / self.pid / "samples" / "fix-evt_0001").exists())

    def test_rejects_unknown_frame(self):
        with self.assertRaises(store.ProjectValidationError) as ctx:
            self.correct({99: "cls_0002"})
        self.assertIn("99", str(ctx.exception))

    def test_rejects_expired_keyframes(self):
        events = EventStore()
        events.record(self.pid, {
            "eventId": "evt_0002", "sessionId": "ses_0002", "frameId": 1,
            "source": "camera", "tMs": 0.0, "classId": "cls_0002",
            "ruleId": "rul_0001", "type": "pose", "versionId": "ver_0001",
            "actionId": "act_0001", "launch": {"result": "PREVIEW"},
        }, root=self.root)
        with self.assertRaises(store.ProjectValidationError) as ctx:
            corrections.correct_frames(self.pid, "evt_0002", {1: "cls_0002"}, root=self.root)
        self.assertIn("过期", str(ctx.exception))

    def test_unknown_event(self):
        with self.assertRaises(store.ProjectError):
            corrections.correct_frames(self.pid, "evt_9999", {1: "cls_0002"}, root=self.root)

    def test_rejects_bad_event_id(self):
        with self.assertRaises(store.ProjectValidationError):
            corrections.correct_frames(self.pid, "../evt", {1: "cls_0002"}, root=self.root)


if __name__ == "__main__":
    unittest.main()
