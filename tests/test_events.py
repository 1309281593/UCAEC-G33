import csv
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from backend import store
from backend.events import EventStore


class EventStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "projects"
        project = store.create_project({"name": "事件测试"}, root=self.root)
        self.pid = project["projectId"]
        self.store = EventStore()
        self.event = {
            "eventId": "evt_0001",
            "sessionId": "ses_0001",
            "frameId": 7,
            "source": "camera",
            "tMs": 1200.0,
            "classId": "cls_0002",
            "ruleId": "rul_0001",
            "type": "pose",
            "versionId": "ver_0001",
            "actionId": "act_0001",
            "launch": {"result": "STARTED"},
        }
        self.crop = np.full((8, 8, 3), 120, dtype=np.uint8)

    def tearDown(self):
        self._tmp.cleanup()

    def test_record_and_get_without_keyframes(self):
        self.store.record(self.pid, self.event, root=self.root)
        got = self.store.get_event(self.pid, "evt_0001", root=self.root)
        self.assertEqual(got["classId"], "cls_0002")
        self.assertEqual(got["launchResult"], "STARTED")
        self.assertEqual(got["ruleType"], "pose")
        self.assertFalse(got["available"])
        self.assertIn("过期", got["message"])

    def test_unknown_event_raises(self):
        with self.assertRaises(store.ProjectError):
            self.store.get_event(self.pid, "evt_9999", root=self.root)

    def test_save_frames_and_list_as_jpeg(self):
        saved = self.store.save_frames(self.pid, "evt_0001", [
            {"stage": "before", "frameId": 5, "tMs": 0, "bgr": self.crop},
            {"stage": "trigger", "frameId": 7, "tMs": 100, "bgr": self.crop},
            {"stage": "step0", "frameId": 6, "tMs": 50, "bgr": self.crop},
        ], root=self.root)
        self.assertEqual(sorted(saved), ["before_5.jpg", "step0_6.jpg", "trigger_7.jpg"])

        directory = self.root / self.pid / "events" / "keyframes" / "evt_0001"
        image = cv2.imdecode(np.fromfile(directory / "trigger_7.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        self.assertEqual(image.shape, (8, 8, 3))

        self.store.record(self.pid, self.event, root=self.root)
        got = self.store.get_event(self.pid, "evt_0001", root=self.root)
        self.assertTrue(got["available"])
        self.assertEqual(sorted(item["stage"] for item in got["keyframes"]), ["before", "step0", "trigger"])
        ids = {item["name"]: item["frameId"] for item in got["keyframes"]}
        self.assertEqual(ids["trigger_7.jpg"], 7)

    def test_appends_multiple_rows(self):
        self.store.record(self.pid, self.event, root=self.root)
        self.store.record(self.pid, {**self.event, "eventId": "evt_0002"}, root=self.root)
        path = self.root / self.pid / "events" / "events.csv"
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["eventId"] for row in rows], ["evt_0001", "evt_0002"])

    def test_cleanup_removes_expired_keyframes(self):
        self.store.save_frames(self.pid, "evt_0001", [
            {"stage": "trigger", "frameId": 1, "tMs": 0, "bgr": self.crop},
        ], root=self.root)
        directory = self.root / self.pid / "events" / "keyframes" / "evt_0001"
        old = (datetime.now() - timedelta(days=30)).timestamp()
        os.utime(directory, (old, old))

        removed = self.store.cleanup(self.pid, root=self.root)
        self.assertEqual(removed, 1)
        self.assertFalse(directory.exists())

    def test_cleanup_keeps_recent_keyframes(self):
        self.store.save_frames(self.pid, "evt_0001", [
            {"stage": "trigger", "frameId": 1, "tMs": 0, "bgr": self.crop},
        ], root=self.root)
        self.assertEqual(self.store.cleanup(self.pid, root=self.root), 0)
        self.assertTrue((self.root / self.pid / "events" / "keyframes" / "evt_0001").is_dir())


if __name__ == "__main__":
    unittest.main()
