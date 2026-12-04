import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend import config, store
from backend.sessions import SessionService


class FakeEngine:
    def __init__(self):
        self.result = {
            "classIds": ["cls_0001", "cls_0002"],
            "probabilities": [0.2, 0.8],
            "top1Index": 1,
            "top1ClassId": "cls_0002",
            "score": 0.8,
            "margin": 0.6,
            "latencyMs": 3.0,
        }
        self.calls = 0
        self.closed = False
        self.version = None
        self.class_id = "cls_0002"

    def predict(self, crop):
        self.calls += 1
        result = dict(self.result)
        result["top1ClassId"] = self.class_id
        return result

    def close(self):
        self.closed = True


class FakeLauncher:
    def __init__(self):
        self.calls = []

    def launch(self, action, *, preview=False):
        self.calls.append((action["actionId"], preview))
        return {
            "actionId": action["actionId"],
            "name": action.get("name"),
            "result": "PREVIEW" if preview else "STARTED",
            "durationMs": 1.5,
        }


class SessionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "projects"
        project = store.create_project({"name": "会话测试"}, root=self.root)
        self.pid = project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)
        self.exe = Path(self._tmp.name) / "示例1.exe"
        self.exe.write_bytes(b"MZ")
        config.save_action(
            self.pid, {"name": "示例1", "exePath": str(self.exe)}, root=self.root,
        )
        config.save_rule(
            self.pid, {"type": "pose", "classId": "cls_0002", "actionId": "act_0001"},
            root=self.root,
        )
        self.set_active("ver_0001")
        self.crop = np.zeros((16, 16, 3), dtype=np.uint8)

    def tearDown(self):
        self._tmp.cleanup()

    def set_active(self, version_id):
        project = store.load_project(self.pid, root=self.root)
        project["activeVersion"] = version_id
        store.save_project(project, root=self.root)

    def service(self):
        engines = []
        launcher = FakeLauncher()

        def factory(project_id, version_id, *, root=None, model_dir=None):
            engine = FakeEngine()
            engine.version = version_id
            engines.append(engine)
            return engine

        return SessionService(root=self.root, engine_factory=factory, launcher=launcher), engines, launcher

    def test_start_and_submit(self):
        service, engines, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "control")
        self.assertEqual(session_id, "ses_0001")

        result = service.submit_frame(session_id, 3, 120.5, self.crop)
        self.assertEqual(result["sessionId"], session_id)
        self.assertEqual(result["frameId"], 3)
        self.assertEqual(result["tMs"], 120.5)
        self.assertEqual(result["versionId"], "ver_0001")
        self.assertEqual(result["top1ClassId"], "cls_0002")
        self.assertEqual(engines[0].calls, 1)
        self.assertEqual(engines[0].version, "ver_0001")

        info = service.get_session(session_id)
        self.assertEqual(info["frames"], 1)
        self.assertEqual(info["status"], "active")
        self.assertEqual(info["mode"], "control")

    def test_replay_supports_preview_only(self):
        service, _, _ = self.service()
        with self.assertRaises(store.ProjectValidationError):
            service.start_session(self.pid, "replay", "control")
        session_id = service.start_session(self.pid, "replay", "preview")
        self.assertTrue(session_id.startswith("ses_"))

    def test_rejects_unknown_source_or_mode(self):
        service, _, _ = self.service()
        for source, mode in (("file", "preview"), ("camera", "auto")):
            with self.subTest(source=source, mode=mode):
                with self.assertRaises(store.ProjectValidationError):
                    service.start_session(self.pid, source, mode)

    def test_requires_active_version(self):
        project = store.create_project({"name": "空项目"}, root=self.root)
        service, _, _ = self.service()
        with self.assertRaises(store.ProjectValidationError) as ctx:
            service.start_session(project["projectId"], "camera", "preview")
        self.assertIn("尚未启用模型", str(ctx.exception))

    def test_new_session_invalidates_previous(self):
        service, engines, launcher = self.service()
        first = service.start_session(self.pid, "camera", "control")
        second = service.start_session(self.pid, "camera", "control")

        with self.assertRaises(store.ProjectError):
            service.submit_frame(first, 1, 0, self.crop)
        self.assertTrue(engines[0].closed)
        self.assertEqual(service.get_session(first)["status"], "closed")
        service.submit_frame(second, 1, 0, self.crop)

    def test_stop_is_idempotent_and_blocks_frames(self):
        service, engines, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "preview")
        self.assertEqual(service.stop_session(session_id)["status"], "closed")
        self.assertEqual(service.stop_session(session_id)["status"], "closed")
        self.assertTrue(engines[0].closed)

        with self.assertRaises(store.ProjectError):
            service.submit_frame(session_id, 1, 0, self.crop)

    def test_version_switch_invalidates_session(self):
        service, engines, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "control")
        self.set_active("ver_0002")

        with self.assertRaises(store.ProjectError) as ctx:
            service.submit_frame(session_id, 1, 0, self.crop)
        self.assertIn("模型版本已切换", str(ctx.exception))
        self.assertEqual(service.get_session(session_id)["status"], "closed")
        self.assertTrue(engines[0].closed)

    def test_invalidate_project_closes_sessions(self):
        service, engines, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "preview")
        service.invalidate_project(self.pid, "切换输入来源")
        info = service.get_session(session_id)
        self.assertEqual(info["status"], "closed")
        self.assertEqual(info["closeReason"], "切换输入来源")
        self.assertTrue(engines[0].closed)

    def test_stable_state_confirms_after_three_frames(self):
        service, _, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "control")

        first = service.submit_frame(session_id, 1, 0, self.crop)
        self.assertIsNone(first["stableClassId"])
        self.assertEqual(first["candidateFrames"], 1)
        self.assertEqual(first["events"], [])

        service.submit_frame(session_id, 2, 100, self.crop)
        third = service.submit_frame(session_id, 3, 200, self.crop)
        self.assertEqual(third["stableClassId"], "cls_0002")
        self.assertTrue(third["stableChanged"])
        self.assertEqual(len(third["events"]), 1)
        event = third["events"][0]
        self.assertEqual(event["classId"], "cls_0002")
        self.assertEqual(event["sessionId"], session_id)
        self.assertEqual(event["frameId"], 3)
        self.assertEqual(event["versionId"], "ver_0001")
        self.assertEqual(event["launch"]["result"], "STARTED")
        self.assertEqual(launcher.calls, [("act_0001", False)])

        fourth = service.submit_frame(session_id, 4, 300, self.crop)
        self.assertEqual(fourth["stableClassId"], "cls_0002")
        self.assertFalse(fourth["stableChanged"])
        self.assertEqual(fourth["events"], [])
        self.assertEqual(len(launcher.calls), 1)
        self.assertEqual(launcher.calls[0], ("act_0001", False))

        event_dir = self.root / self.pid / "events" / "keyframes" / event["eventId"]
        names = sorted(path.name for path in event_dir.glob("*.jpg"))
        self.assertTrue(any(name.startswith("trigger_3") for name in names))
        self.assertTrue(any(name.startswith("before_") for name in names))
        self.assertTrue(any(name.startswith("after_4") for name in names))
        self.assertTrue((self.root / self.pid / "events" / "events.csv").is_file())

        performance = service.get_performance(session_id)
        self.assertEqual(performance["count"], 4)
        self.assertEqual(performance["p50Ms"], 3.0)
        self.assertGreaterEqual(performance["firstLoadMs"], 0.0)
        overall = service.get_performance()
        self.assertEqual(overall["count"], 4)
        self.assertEqual(overall["launch"]["count"], 1)

    def test_launch_duration_recorded_in_control(self):
        service, _, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "control")
        for index in range(1, 4):
            service.submit_frame(session_id, index, (index - 1) * 100, self.crop)

        overall = service.get_performance()
        self.assertEqual(overall["launch"]["count"], len(launcher.calls))
        self.assertEqual(overall["launch"]["p50Ms"], 1.5)

    def test_sequence_event_caches_step_keyframes(self):
        config.add_class(self.pid, "数字2", root=self.root)
        config.add_class(self.pid, "数字1", root=self.root)
        config.save_rule(self.pid, {
            "type": "sequence",
            "classIds": ["cls_0002", "cls_0003", "cls_0004"],
            "stepTimeoutMs": 2000,
            "actionId": "act_0001",
        }, root=self.root)

        service, engines, _ = self.service()
        session_id = service.start_session(self.pid, "camera", "preview")
        engine = engines[0]

        events = []
        frame_id = 1
        for class_id in ("cls_0002", "cls_0003", "cls_0004"):
            engine.class_id = class_id
            for _ in range(3):
                result = service.submit_frame(session_id, frame_id, (frame_id - 1) * 100, self.crop)
                events.extend(result["events"])
                frame_id += 1

        sequence_events = [item for item in events if item["type"] == "sequence"]
        self.assertEqual(len(sequence_events), 1)
        directory = self.root / self.pid / "events" / "keyframes" / sequence_events[0]["eventId"]
        names = [path.name for path in directory.glob("*.jpg")]
        for prefix in ("step0_", "step1_", "step2_", "trigger_"):
            self.assertTrue(any(name.startswith(prefix) for name in names), prefix)

    def test_preview_mode_returns_preview_events(self):
        service, _, launcher = self.service()
        session_id = service.start_session(self.pid, "camera", "preview")
        for index in range(1, 4):
            result = service.submit_frame(session_id, index, (index - 1) * 100, self.crop)
        self.assertEqual(len(result["events"]), 1)
        self.assertEqual(result["events"][0]["launch"]["result"], "PREVIEW")
        self.assertEqual(launcher.calls, [("act_0001", True)])

    def test_rejects_invalid_frame_payload(self):
        service, _, _ = self.service()
        session_id = service.start_session(self.pid, "camera", "preview")
        bad_cases = [
            (-1, 0, self.crop),
            ("1", 0, self.crop),
            (True, 0, self.crop),
            (1, -0.1, self.crop),
            (1, 0, np.zeros((16, 16), dtype=np.uint8)),
            (1, 0, np.zeros((16, 16, 3), dtype=np.float32)),
            (1, 0, "image"),
        ]
        for frame_id, t_ms, crop in bad_cases:
            with self.subTest(frame_id=frame_id, t_ms=t_ms):
                with self.assertRaises(store.ProjectValidationError):
                    service.submit_frame(session_id, frame_id, t_ms, crop)

    def test_unknown_session_rejected(self):
        service, _, _ = self.service()
        with self.assertRaises(store.ProjectError):
            service.submit_frame("ses_9999", 1, 0, self.crop)
        with self.assertRaises(store.ProjectError):
            service.get_session("ses_9999")
        with self.assertRaises(store.ProjectError):
            service.stop_session("ses_9999")


if __name__ == "__main__":
    unittest.main()
