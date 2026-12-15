"""丙的客户端测试：几何换算、提交节流、步骤提示、选段导出、后端桥与界面冒烟。

只覆盖客户端自己的逻辑与模块交界；训练、推理与触发状态机由乙的 ``tests/`` 负责，
真实模型链路由 ``scripts/ui_e2e_check.py`` 单独验证。
运行方式：``python -m unittest discover -s tests -v``（在仓库根目录）。
"""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from backend.rules import RuleEngine
from frontend.bridge import BackendBridge, BackendError
from frontend.clip import ClipLibrary, ClipReader, probe_clip, sanitize_clip_id
from frontend.dataset import describe_import, export_segment, frame_index
from frontend.frame_source import SourceFinished, VideoSource
from frontend.geometry import (FULL_FRAME, clamp_roi, fit_view, roi_from_drag,
                               to_normalized, to_widget_rect)
from frontend.project import (describe_launch, event_row, prediction_text, rule_problem,
                              rule_summary, sample_summary)
from frontend.sequence_hint import SequenceHint
from frontend.throttle import InferenceGate, RateMeter

try:
    from PySide6.QtWidgets import QApplication
    HAS_QT = True
except Exception:  # 未安装 PySide6 时跳过界面用例
    HAS_QT = False


def synthetic_video(path: Path, frames: int = 12, fps: int = 10, size=(64, 48)) -> Path:
    """生成一段可解码的测试录像，画面亮度随时间递增，便于检查选段是否生效。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), size)
    if not writer.isOpened():
        raise OSError("测试录像创建失败")
    try:
        for index in range(frames):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            image[:, :, 0] = min(255, 12 * index)
            image[:, size[0] // 2:, 2] = 200
            writer.write(image)
    finally:
        writer.release()
    return path


def make_project_dict():
    """与 backend.store.create_project 一致的最小项目结构。"""
    return {
        "projectId": "prj_000000000001",
        "name": "测试",
        "roi": [0.0, 0.0, 1.0, 1.0],
        "categories": [
            {"classId": "cls_0001", "name": "空闲", "isIdle": True},
            {"classId": "cls_0002", "name": "OK"},
            {"classId": "cls_0003", "name": "杯子打开"},
            {"classId": "cls_0004", "name": "杯子合上"},
        ],
        "actions": [{"actionId": "act_0001", "name": "启动示例 1", "exePath": "C:/demo/1.exe"}],
        "rules": [
            {"ruleId": "rul_0001", "type": "sequence", "actionId": "act_0001",
             "classIds": ["cls_0002", "cls_0003", "cls_0004"], "stepTimeoutMs": 2000,
             "enabled": True},
        ],
        "activeVersion": None,
    }


class GeometryTests(unittest.TestCase):
    def test_letterbox_and_scaling(self):
        view = fit_view((640, 480), (800, 480))
        self.assertEqual((view.width, view.height), (640, 480))
        self.assertEqual(view.left, 80)
        self.assertEqual(view.top, 0)
        tall = fit_view((640, 480), (640, 960))
        self.assertAlmostEqual(tall.width, 640)
        self.assertAlmostEqual(tall.height, 480)
        self.assertAlmostEqual(tall.top, 240)

    def test_point_mapping_clamps_outside_image(self):
        size = ((640, 480), (800, 480))
        self.assertEqual(to_normalized(400, 240, *size), (0.5, 0.5))
        self.assertEqual(to_normalized(0, 0, *size), (0.0, 0.0))  # 左侧留白贴边
        self.assertAlmostEqual(to_normalized(799, 479, *size)[1], 479 / 480)
        self.assertEqual(to_normalized(1000, 1000, *size), (1.0, 1.0))

    def test_display_flip_inverts_horizontal(self):
        size = ((640, 480), (640, 480))
        self.assertAlmostEqual(to_normalized(0, 240, *size)[0], 0.0)
        self.assertAlmostEqual(to_normalized(0, 240, *size, flip=True)[0], 1.0)

    def test_drag_becomes_ordered_roi(self):
        size = ((640, 480), (640, 480))
        self.assertEqual(roi_from_drag((320, 240), (160, 120), *size), (0.25, 0.25, 0.5, 0.5))
        self.assertIsNone(roi_from_drag((10, 10), (11, 11), *size))

    def test_roi_roundtrip_to_widget(self):
        size = ((640, 480), (800, 480))
        roi = roi_from_drag((240, 120), (560, 360), *size)
        x, y, w, h = to_widget_rect(roi, *size)
        self.assertAlmostEqual(x, 240, places=4)
        self.assertAlmostEqual(y, 120, places=4)
        self.assertAlmostEqual(w, 320, places=4)
        self.assertAlmostEqual(h, 240, places=4)

    def test_clamp_roi_sorts_and_rejects_degenerate(self):
        self.assertEqual(clamp_roi((0.8, 0.9, 0.2, 0.1)), (0.2, 0.1, 0.8, 0.9))
        with self.assertRaises(ValueError):
            clamp_roi((0.5, 0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            clamp_roi((0.0, 0.0, float("nan"), 0.5))


class ThrottleTests(unittest.TestCase):
    def test_first_frame_then_every_100ms(self):
        gate = InferenceGate(100)
        self.assertTrue(gate.allow(0))
        self.assertFalse(gate.allow(40))
        self.assertFalse(gate.allow(99))
        self.assertTrue(gate.allow(100))
        self.assertTrue(gate.allow(260))

    def test_busy_skips_without_consuming_window(self):
        gate = InferenceGate(100)
        self.assertTrue(gate.allow(0))
        self.assertFalse(gate.allow(200, busy=True))
        self.assertTrue(gate.allow(200))

    def test_backwards_media_time_restarts(self):
        gate = InferenceGate(100)
        gate.allow(5000)
        self.assertTrue(gate.allow(10))

    def test_rate_meter(self):
        meter = RateMeter(window=10)
        for index in range(10):
            meter.tick(index * 100)
        self.assertAlmostEqual(meter.rate_hz(), 10.0, places=3)
        meter.reset()
        self.assertEqual(meter.rate_hz(), 0.0)


class SequenceHintTests(unittest.TestCase):
    """提示文本必须与乙的规则引擎同步推进（只用于显示，不参与触发）。"""

    def setUp(self):
        self.project = make_project_dict()
        self.rules = self.project["rules"]

    def _run(self, frames):
        hint = SequenceHint(self.project)
        engine = RuleEngine(self.rules, idle_class_id="cls_0001")
        texts = []
        events = []
        for t_ms, stable, changed in frames:
            texts.append(hint.update(t_ms, stable, changed))
            events.extend(engine.update(t_ms, stable, stable_changed=changed))
        return hint, texts, events

    def test_completed_sequence_matches_engine_event(self):
        frames = [(0, "cls_0001", True), (100, "cls_0002", True), (200, "cls_0003", True),
                  (300, "cls_0004", True)]
        hint, texts, events = self._run(frames)
        self.assertEqual(len(events), 1)
        self.assertIn("OK", texts[1])
        self.assertIn("杯子打开", texts[1])  # 已被提示为下一步
        self.assertIn("杯子合上", texts[2])
        self.assertIn("已完成", texts[3])
        self.assertIn("回到空闲", texts[3])

    def test_timeout_resets_like_engine(self):
        frames = [(0, "cls_0001", True), (100, "cls_0002", True),
                  (3000, "cls_0003", True), (3100, "cls_0004", True)]
        hint, texts, events = self._run(frames)
        self.assertEqual(events, [])
        self.assertIn("等待「OK」", texts[-1])

    def test_other_class_resets_progress(self):
        frames = [(0, "cls_0002", True), (100, "cls_0003", True),
                  (200, "cls_0001", True), (300, "cls_0002", True)]
        hint, texts, events = self._run(frames)
        self.assertEqual(events, [])
        self.assertIn("等待「杯子打开」", texts[-1])

    def test_hint_after_completion_needs_idle(self):
        frames = [(0, "cls_0002", True), (100, "cls_0003", True), (200, "cls_0004", True)]
        hint, texts, events = self._run(frames)
        self.assertEqual(len(events), 1)
        hint.update(300, "cls_0001", True)
        self.assertIn("已完成 OK", hint.update(400, "cls_0002", True))

    def test_no_sequence_rules_gives_empty_text(self):
        project = make_project_dict()
        project["rules"] = []
        self.assertEqual(SequenceHint(project).update(0, "cls_0002", True), "")


class ProjectViewTests(unittest.TestCase):
    def setUp(self):
        self.project = make_project_dict()

    def test_rule_summary_and_problem(self):
        rule = self.project["rules"][0]
        self.assertIn("OK → 杯子打开 → 杯子合上", rule_summary(self.project, rule))
        self.assertIsNone(rule_problem(rule, self.project))
        bad = dict(rule, classIds=["cls_0002"])
        self.assertIn("2~8", rule_problem(bad, self.project))
        same = dict(rule, type="state_change", fromClassId="cls_0002", toClassId="cls_0002")
        self.assertIn("不能相同", rule_problem(same, self.project))
        idle_pose = {"type": "pose", "classId": "cls_0001", "actionId": "act_0001"}
        self.assertIn("空闲", rule_problem(idle_pose, self.project))

    def test_prediction_text_and_event_row(self):
        stable = {"stableClassId": "cls_0002", "top1ClassId": "cls_0002", "score": 0.93,
                  "margin": 0.4}
        text, uncertain, detail = prediction_text(self.project, stable)
        self.assertEqual(text, "OK")
        self.assertFalse(uncertain)
        self.assertIn("稳定", detail)
        waiting = {"stableClassId": None, "candidateClassId": "cls_0002",
                   "candidateFrames": 2, "score": 0.85, "margin": 0.2}
        self.assertTrue(prediction_text(self.project, waiting)[1])

        row = event_row(self.project, {
            "eventId": "evt_0001", "tMs": 860, "classId": "cls_0002", "type": "pose",
            "actionId": "act_0001",
            "launch": {"actionId": "act_0001", "name": "启动示例 1",
                       "exePath": "C:/demo/1.exe", "result": "PREVIEW"},
        })
        self.assertEqual(row["className"], "OK")
        self.assertEqual(row["ruleType"], "单姿态")
        self.assertIn("预览", describe_launch(row))

    def test_sample_summary(self):
        clips = [{"clipId": "a", "frames": [
            {"label": "cls_0002", "split": "train"}, {"label": "cls_0001", "split": "train"}]},
            {"clipId": "b", "frames": [{"label": "cls_0002", "split": "val"}]}]
        summary = sample_summary(clips)
        self.assertEqual((summary["clips"], summary["frames"]), (2, 3))
        self.assertEqual(summary["perClass"]["cls_0002"], {"train": 1, "val": 1})


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = synthetic_video(self.root / "take.avi")

    def test_segment_records_match_backend_contract(self):
        workdir = self.root / "work"
        images, records = export_segment(
            self.video, clip_id="take", class_id="cls_0002", split="val",
            roi=(0.25, 0.25, 0.75, 0.75), start_ms=200, end_ms=800, sample_hz=10,
            workdir=workdir)
        self.assertTrue(records)
        self.assertEqual(len(images), len(records))
        self.assertTrue(all(path.is_file() for path in images))
        self.assertTrue(all(isinstance(row["frameId"], int) for row in records))
        self.assertTrue(all(row["label"] == "cls_0002" for row in records))
        self.assertTrue(all(row["split"] == "val" for row in records))
        self.assertTrue(all(200 <= row["tMs"] < 800 for row in records))
        self.assertEqual([row["frameId"] for row in records],
                         sorted(row["frameId"] for row in records))
        image = cv2.imdecode(np.fromfile(str(images[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (24, 32))

    def test_frame_index_accepts_both_forms(self):
        self.assertEqual(frame_index("take:12"), 12)
        self.assertEqual(frame_index(7), 7)
        with self.assertRaises(ValueError):
            frame_index("take:x")
        with self.assertRaises(ValueError):
            frame_index(-3)

    def test_invalid_split_and_range_rejected(self):
        with self.assertRaises(ValueError):
            export_segment(self.video, clip_id="take", class_id="cls_0002", split="test")
        with self.assertRaises(ValueError):
            export_segment(self.video, clip_id="take", class_id="cls_0002", split="train",
                           start_ms=800, end_ms=200)
        with self.assertRaises(ValueError):
            export_segment(self.video, clip_id="中文片段", class_id="cls_0002", split="train")

    def test_describe_import(self):
        text = describe_import({"acceptedCount": 5, "existingCount": 2,
                                "invalid": [{"reason": "帧 ID 重复"}]})
        self.assertIn("已接收 5 帧", text)
        self.assertIn("此前已导入", text)
        self.assertIn("帧 ID 重复", text)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "projects"
        self.bridge = BackendBridge(self.root, model_dir=self.root / "models")
        self.project = self.bridge.create_project("课堂演示", (0.1, 0.1, 0.9, 0.9))
        self.pid = self.project["projectId"]

    def test_blank_project_has_idle_class(self):
        categories = self.project["categories"]
        self.assertEqual(len(categories), 1)
        self.assertTrue(categories[0]["isIdle"])
        self.assertEqual(self.project["roi"], [0.1, 0.1, 0.9, 0.9])

    def test_config_roundtrip_and_status(self):
        ok = self.bridge.add_class(self.pid, "OK")
        exe = self.root / "示例1.exe"
        exe.write_bytes(b"MZ")
        action = self.bridge.save_action(self.pid, {"name": "示例1", "exePath": str(exe)})
        rule = self.bridge.save_rule(self.pid, {"type": "pose", "classId": ok["classId"],
                                                "actionId": action["actionId"]})
        self.assertEqual(rule["type"], "pose")
        reloaded = self.bridge.load_project(self.pid)
        self.assertEqual(len(reloaded["categories"]), 2)
        self.assertEqual(Path(reloaded["actions"][0]["exePath"]), exe.resolve())

        status = self.bridge.get_status(self.pid)
        self.assertFalse(status["model"]["ready"])
        self.assertEqual(status["missingActionIds"], [])
        exe.unlink()
        self.assertEqual(self.bridge.get_status(self.pid)["missingActionIds"],
                         [action["actionId"]])

    def test_rule_validation_rejects_idle_and_unknown(self):
        idle = self.bridge.load_project(self.pid)["categories"][0]["classId"]
        action = self.bridge.save_action(self.pid, {"name": "示例1", "exePath": "C:/x/1.exe"})
        with self.assertRaises(BackendError):
            self.bridge.save_rule(self.pid, {"type": "pose", "classId": idle,
                                             "actionId": action["actionId"]})
        with self.assertRaises(BackendError):
            self.bridge.save_rule(self.pid, {"type": "pose", "classId": "cls_9999",
                                             "actionId": action["actionId"]})

    def test_rule_can_be_disabled_without_deleting(self):
        ok = self.bridge.add_class(self.pid, "OK")
        action = self.bridge.save_action(self.pid, {"name": "示例1", "exePath": "C:/x/1.exe"})
        rule = self.bridge.save_rule(self.pid, {"type": "pose", "classId": ok["classId"],
                                                "actionId": action["actionId"]})
        self.assertTrue(rule["enabled"])
        updated = self.bridge.set_rule_enabled(self.pid, rule["ruleId"], False)
        self.assertFalse(updated["enabled"])
        self.assertEqual(len(self.bridge.load_project(self.pid)["rules"]), 1)

    def test_create_project_rejects_empty_name(self):
        with self.assertRaises(BackendError):
            self.bridge.create_project("   ", FULL_FRAME)

    def test_import_segment_and_list(self):
        video = synthetic_video(self.root / "take.avi")
        images, records = export_segment(video, clip_id="take", class_id="cls_0001",
                                         split="train", end_ms=600, sample_hz=10,
                                         workdir=self.root / "work")
        result = self.bridge.import_clip(self.pid, images, records)
        self.assertGreater(result["acceptedCount"], 0)
        self.assertEqual(result["invalid"], [])
        again = self.bridge.import_clip(self.pid, images, records)
        self.assertEqual(again["existingCount"], result["acceptedCount"])
        clips = self.bridge.list_clips(self.pid)
        self.assertEqual([clip["clipId"] for clip in clips], ["take"])
        self.assertEqual(len(clips[0]["frames"]), result["acceptedCount"])


class ClipTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = synthetic_video(self.root / "clip.avi", frames=12, fps=10)

    def test_sanitize_clip_id(self):
        self.assertEqual(sanitize_clip_id("thumb-up-label"), "thumb-up-label")
        self.assertRegex(sanitize_clip_id("竖拇指 测试"), r"^clip-[0-9a-f]{4}$")
        self.assertEqual(len(sanitize_clip_id("a" * 100)), 64)

    def test_probe_and_reader(self):
        info = probe_clip(self.video)
        self.assertEqual((info["width"], info["height"]), (64, 48))
        self.assertGreater(info["durationMs"], 500)
        with ClipReader(self.video) as reader:
            first = reader.frame_at(0)
            second = reader.frame_at(600)
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertGreater(float(second.mean()), float(first.mean()))

    def test_library_register_and_get(self):
        library = ClipLibrary(self.root)
        clip = library.register(self.video, clip_id="clip", source="file")
        self.assertEqual(clip.clip_id, "clip")
        self.assertEqual(library.get("clip").file, "clip.avi")
        self.assertEqual(len(library.list()), 1)


class VideoSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_replay_reports_media_time_then_finishes(self):
        video = synthetic_video(self.root / "play.avi", frames=8, fps=10)
        source = VideoSource(video, speed=8).start()
        try:
            self.assertFalse(source.live)
            frames = []
            after = 0
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    frame = source.wait_for_frame(after, timeout=2)
                except SourceFinished:
                    break
                frames.append(frame)
                after = frame.frame_id
            self.assertGreaterEqual(len(frames), 4)
            ids = [frame.frame_id for frame in frames]
            self.assertEqual(ids, sorted(ids))
            times = [frame.t_ms for frame in frames]
            self.assertEqual(times, sorted(times))
            self.assertFalse(frames[0].bgr.flags.writeable)
            self.assertEqual(frames[0].bgr.shape[:2], (48, 64))
        finally:
            source.close()


@unittest.skipUnless(HAS_QT, "需要 PySide6")
class WindowSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        from frontend.app import build_window
        from PySide6.QtCore import QSettings

        self.tmp = Path(temporary.name)
        prefs = QSettings(str(self.tmp / "window.ini"), QSettings.IniFormat)
        settings = patch("frontend.window.QSettings", return_value=prefs)
        settings.start()
        self.addCleanup(settings.stop)
        self.window, self.service = build_window(root=self.tmp / "projects",
                                                 model_dir=self.tmp / "models",
                                                 autoconnect=False)
        self.addCleanup(self.window.close)

    def pump(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(condition())

    def submit(self, callback, setup=lambda dialog: None):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialogButtonBox
        errors = []

        def click():
            dialog = self.app.activeModalWidget()
            try:
                setup(dialog)
                dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()
            except Exception as exc:
                errors.append(exc)
                dialog.reject()

        QTimer.singleShot(0, click)
        callback()
        self.assertFalse(errors, errors)

    def test_welcome_project_choices_and_default_name(self):
        w = self.window
        w.show()
        self.app.processEvents()
        self.assertEqual(w.pages.currentWidget(), w.welcome)
        self.assertFalse(w.project_box.isVisible())
        self.submit(w.welcome.blank.click)
        self.assertEqual([c["name"] for c in self.service.project["categories"]], ["空闲"])
        self.assertEqual(w.pages.currentWidget(), w.workspace)
        self.assertTrue(w.teach.import_button.isEnabled())
        self.assertFalse(w.teach.record_button.isEnabled())
        self.assertFalse(w.training.train.isEnabled())
        self.submit(w.new_button.click)
        self.assertEqual(w.teach.targets.rowCount(), 4)
        first = self.service.project["name"]
        self.submit(w.new_button.click)
        self.assertNotEqual(self.service.project["name"], first)

    def test_action_dialog_places_overlay_without_program(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        w = self.window
        self.service.create_project("AR 演示", FULL_FRAME)
        w.preview.set_frame(np.zeros((240, 320, 3), np.uint8))

        def choose(dialog):
            dialog.overlay.setCurrentIndex(dialog.overlay.findData("lamp"))
            self.app.processEvents()
            rect = dialog.stage._bounds()
            point = QPoint(round(rect.x() + rect.width() / 4), round(rect.center().y()))
            QTest.mouseClick(dialog.stage, Qt.LeftButton, Qt.NoModifier, point)

        self.submit(w.rules.add_action.click, choose)
        action, = self.service.project["actions"]
        self.assertEqual(action["name"], "阅读台灯")
        self.assertEqual(action["exePath"], "")
        self.assertAlmostEqual(action["overlayPosition"][0], .25, delta=.01)
        self.assertAlmostEqual(action["overlayPosition"][1], .50, delta=.01)
        self.assertEqual(w.rules.actions.item(0, 2).text(), "就绪")
        self.submit(w.rules.edit_action.click)
        self.assertEqual(self.service.project["actions"], [action])

    def test_lamp_uses_the_event_and_confirmed_state_not_a_single_frame(self):
        from backend.launcher import Launcher
        w = self.window
        self.service.create_project("演示", FULL_FRAME, preset=True)
        project = self.service.project
        w.preview.reset_effects(project)
        lamp = w.preview.effects.items["act_0002"]
        w.preview.effects.observe({"stableClassId": "cls_0004", "confirmed": True})
        self.assertIsNone(lamp.started)
        launch = Launcher().launch(project["actions"][1], preview=True)
        row = event_row(project, {"classId": "cls_0004", "actionId": "act_0002", "launch": launch})
        row["projectId"] = project["projectId"]
        w._on_event(row)
        self.assertIn("阅读台灯", w.events.item(0, 5).text())
        self.assertIn("未启动程序", w.events.item(0, 6).text())
        lamp = w.preview.effects.items["act_0002"]
        self.assertIsNotNone(lamp.started)
        w.preview.effects.observe({"stableClassId": "cls_0003", "confirmed": False})
        self.assertIsNotNone(lamp.started)
        w.preview.effects.observe({"stableClassId": "cls_0003", "confirmed": True})
        self.assertIsNone(lamp.started)
        w._on_session_changed("")
        self.assertFalse(w.preview.effects.items)

    def test_all_ar_effects_only_paint_over_video(self):
        from backend.overlays import EFFECTS
        from frontend.preview import PreviewWidget
        view = PreviewWidget()
        raw = np.full((160, 160, 3), 125, dtype=np.uint8)
        view.resize(640, 320)
        view.set_frame(raw)
        original = view.snapshot()
        blank = view.grab().toImage()
        margin = round(view._display_rect().left() * blank.devicePixelRatio())
        self.assertGreater(margin, 0)
        for kind in EFFECTS:
            with self.subTest(kind=kind):
                view.reset_effects()
                view.effects.trigger({"overlay": kind, "actionId": "one", "classId": "test",
                                      "overlayPosition": [.25, .5], "result": "OVERLAY"})
                view.effects.items["one"].started -= 1.5
                rendered = view.grab().toImage()
                self.assertNotEqual(rendered, blank)
                self.assertEqual(rendered.copy(0, 0, margin, blank.height()),
                                 blank.copy(0, 0, margin, blank.height()))
                self.assertEqual(view.snapshot(), original)
                self.assertTrue((raw == 125).all())
                if kind == "car":
                    view.effects.items["one"].started -= 4
                    self.assertEqual(view.grab().toImage(), blank)
        view.clear_frame()
        self.assertFalse(view.effects.items)

    def test_no_stale_feedback_after_project_change_or_failed_launch(self):
        w = self.window
        self.service.create_project("原项目", FULL_FRAME, preset=True)
        w.preview.reset_effects(self.service.project)
        self.assertTrue(w.preview.effects.items)
        self.service.create_project("新项目", FULL_FRAME)
        self.assertFalse(w.preview.effects.items)
        w.preview.effects.trigger({"overlay": "like", "result": "FAILED"})
        self.assertFalse(w.preview.effects.items)

    def test_import_selects_label_and_advances_to_missing_class(self):
        w = self.window
        self.service.create_project("用户示范", FULL_FRAME)
        self.service.add_class("手掌")
        teach = w.teach
        teach.targets.setCurrentCell(1, 0)
        video = synthetic_video(self.tmp / "demo.avi", frames=30)

        def first(dialog):
            self.assertEqual(dialog.label.currentData(), "cls_0002")
            self.assertTrue(dialog.options.isHidden())
            dialog.end.setValue(1)

        with patch("frontend.window.QFileDialog.getOpenFileName", return_value=(str(video), "")):
            self.submit(teach.import_button.click, first)
        self.pump(lambda: not w._importing)
        self.assertEqual(teach.target, "cls_0001")
        self.assertFalse(teach.ready)
        self.assertIn("空闲", w.training.samples_label.text())

        def second(dialog):
            self.assertEqual(dialog.label.currentData(), "cls_0001")
            self.assertFalse(dialog.split.isEnabled())
            self.assertEqual(dialog.split.currentData(), "train")
            dialog.start.setValue(1.4)

        self.submit(teach.segment.click, second)
        self.pump(lambda: not w._importing)
        self.assertTrue(teach.ready)
        self.assertTrue(w.training.train.isEnabled())
        teach.next_step.click()
        self.assertEqual(w.tabs.currentWidget(), w.training)
        self.assertIsNone(self.service.project.get("activeVersion"))

    def test_recording_shortcut_opens_confirmation_for_selected_label(self):
        from PySide6.QtCore import QTimer
        w = self.window
        self.service.create_project("录制后标注", FULL_FRAME, preset=True)
        self.service.source = VideoSource(synthetic_video(self.tmp / "demo.avi", frames=70)).start()
        w._refresh_start_button()
        w.teach.targets.setCurrentCell(2, 0)
        w.teach.record_button.click()
        self.assertTrue(self.service.is_recording)
        self.assertFalse(w.teach.import_button.isEnabled())
        self.assertFalse(w.project_box.isEnabled())
        w.tabs.setCurrentWidget(w.rules)
        self.assertFalse(w.quick_stop.isHidden())
        seen = []

        def close_segment():
            dialog = self.app.activeModalWidget()
            if dialog:
                seen.append(dialog.label.currentData())
                dialog.reject()

        timer = QTimer(w)
        timer.timeout.connect(close_segment)
        timer.start(30)
        self.addCleanup(timer.stop)
        QTimer.singleShot(450, w.quick_stop.click)
        self.pump(lambda: bool(seen))
        self.assertEqual(seen, ["cls_0003"])
        self.assertFalse(w._recording)
        self.assertEqual(w.teach.clips.count(), 1)
        self.assertEqual(self.service.sample_summary()["frames"], 0)
        self.assertTrue(w.project_box.isEnabled())

    def test_missing_sample_and_version_selection_across_retraining(self):
        w = self.window
        self.service.create_project("训练导航", FULL_FRAME, preset=True)
        w.tabs.setCurrentWidget(w.training)
        self.assertFalse(w.training.train.isEnabled())
        w.training.back.click()
        self.assertEqual(w.tabs.currentWidget(), w.teach)
        baseline = {"versionId": "ver_0001", "active": True}
        candidate = {"versionId": "ver_0002", "active": False}
        w._on_versions([baseline])
        w._on_training_event({"type": "finished", "result": {"versionId": "ver_0002"}})
        self.service.busyChanged.emit()
        w._on_versions([baseline, candidate])
        self.assertEqual(w.training.selected, candidate)
        self.assertFalse(w.training.preview_version.isEnabled())
        self.assertTrue(w.training.activate.isEnabled())
        w.training.versions.setCurrentCell(1, 0)
        w._on_versions([baseline, candidate])
        self.assertEqual(w.training.selected, baseline)
        self.assertFalse(w.training.activate.isEnabled())

    def test_candidate_requires_explicit_activation_after_preview(self):
        w = self.window
        self.service.create_project("试用模型", FULL_FRAME, preset=True)
        self.service.source = Mock(live=True)
        w._on_versions([{"versionId": "ver_0002", "active": False}])
        w.tabs.setCurrentWidget(w.training)
        with patch.object(self.service.bridge, "start_session", return_value="preview"), \
                patch.object(self.service.bridge, "session_info", return_value={"versionId": "ver_0002"}), \
                patch.object(self.service.bridge, "stop_session"), \
                patch.object(self.service, "_start_inference"), \
                patch.object(self.service, "activate_version") as activate:
            w.training.preview_version.click()
            self.pump(lambda: self.service.session_id == "preview")
            self.assertEqual(w.tabs.currentWidget(), w.control)
            self.assertTrue(w.quick_stop.isHidden())
            w.tabs.setCurrentWidget(w.teach)
            self.assertFalse(w.quick_stop.isHidden())
            w.quick_stop.click()
            activate.assert_not_called()
            self.assertFalse(w.control.enable_trial.isHidden())
            w.control.enable_trial.click()
            activate.assert_called_once_with("ver_0002")

    def test_narrow_window_history_and_reset(self):
        from PySide6.QtCore import QPoint
        w = self.window
        self.service.create_project("小屏", FULL_FRAME, preset=True)
        w.resize(900, 560)
        w.show()
        self.app.processEvents()
        self.assertTrue(w.events.isHidden())
        w._append_event({"eventId": "evt_0001", "className": "竖拇指", "result": "PREVIEW"})
        self.assertEqual(w.events.currentRow(), 0)
        w.history.click()
        self.app.processEvents()
        self.assertTrue(w.events.isVisible())
        bottom = w.preview.mapTo(w, QPoint(0, w.preview.height())).y()
        self.assertLessEqual(bottom, w.roi_label.mapTo(w, QPoint(0, 0)).y())
        self.service.create_project("另一个项目", FULL_FRAME)
        self.assertTrue(w.events.isHidden())
        self.assertTrue(w.correct_button.isHidden())
        self.assertEqual(w.events.rowCount(), 0)

    def test_submit_all_dialogs_and_scroll_corrections(self):
        from PySide6.QtWidgets import QScrollArea
        self.submit(self.window._new_project, lambda d: d.name.setText("教室"))
        project = self.service.project
        self.assertEqual([c["name"] for c in project["categories"]],
                         ["空闲", "竖拇指", "书合上", "书摊开"])
        self.assertEqual([r["type"] for r in project["rules"]], ["pose", "state_change"])
        self.assertTrue(all(Path(a["exePath"]).is_absolute() for a in project["actions"]))
        self.submit(lambda: self.window._edit_action(project["actions"][0]),
                    lambda d: d.name.setText("新的反馈"))
        self.assertEqual(self.service.project["actions"][0]["name"], "新的反馈")
        self.submit(lambda: self.window._edit_rule(project["rules"][0]),
                    lambda d: d.enabled.setChecked(False))
        self.assertFalse(self.service.project["rules"][0]["enabled"])
        clip = self.service.register_clip(synthetic_video(self.tmp / "input.avi"))
        self.submit(lambda: self.window._open_segment(clip))
        self.pump(lambda: self.service.sample_summary()["frames"] > 0)
        self.window._append_event({"eventId": "evt_0001"})
        self.window.events.selectRow(0)
        event = {"eventId": "evt_0001", "classId": "cls_0002", "keyframes": [
            {"frameId": i, "stage": "trigger" if i == 15 else "before"} for i in range(25)]}

        def correct(dialog):
            self.assertIsNotNone(dialog.findChild(QScrollArea))
            self.assertLess(dialog.minimumSizeHint().height(), 900)
            trigger = next(row for row in dialog._rows if row["frameId"] == 15)
            combo = trigger["combo"]
            combo.setCurrentIndex(combo.findData("cls_0001"))

        with patch.object(self.service, "get_event", return_value=event), \
                patch.object(self.service, "correct_frames") as save:
            self.submit(self.window._correct_event, correct)
            save.assert_called_once_with("evt_0001", {15: "cls_0001"})

    def test_default_showcase_is_ready_on_first_launch_and_preserves_edits(self):
        from frontend.app import build_window
        from frontend.startup import SHOWCASE_ID

        root = self.tmp / "fresh"
        with patch.dict(os.environ, UCAEC_DATA_ROOT=str(root)), \
                patch("frontend.service.DesktopService.preload_model") as preload:
            window, service = build_window(autoconnect=False)
            self.addCleanup(window.close)
            self.assertEqual(service.project["projectId"], SHOWCASE_ID)
            self.assertEqual(service.project["activeVersion"], "ver_0002")
            self.assertEqual([a["overlay"] for a in service.project["actions"]], ["like", "lamp", "car"])
            self.assertTrue(window._status["ready"])
            self.assertEqual(window.tabs.currentWidget(), window.control)
            self.assertIn("3 个 AR 绑定", window.control.model_label.text())
            self.assertIsNone(service.session_id)
            preload.assert_called_once()
            service.set_rule_enabled("rul_0002", False)
            other = service.create_project("另一个项目", FULL_FRAME)
            window.close()
            reopened, restored = build_window(autoconnect=False)
            self.addCleanup(reopened.close)
            self.assertEqual(restored.project["projectId"], SHOWCASE_ID)
            self.assertFalse(restored.project["rules"][1]["enabled"])
            self.assertGreaterEqual(reopened.project_box.findData(other["projectId"]), 0)
            self.assertEqual(reopened.default_action.text(), "取消默认项目")

    def test_pin_and_unpin_project_in_file_menu(self):
        from frontend.app import build_window

        first = self.service.create_project("固定", FULL_FRAME)["projectId"]
        self.window.default_action.trigger()
        second = self.service.create_project("临时", FULL_FRAME)["projectId"]
        self.assertEqual(self.window.default_action.text(), "设为默认项目")
        window, service = build_window(root=self.service.root, autoconnect=False)
        self.addCleanup(window.close)
        self.assertEqual(service.project["projectId"], first)
        window.default_action.trigger()
        window.project_box.setCurrentIndex(window.project_box.findData(second))
        reopened, restored = build_window(root=self.service.root, autoconnect=False)
        self.addCleanup(reopened.close)
        self.assertEqual(restored.project["projectId"], second)

    def test_missing_pinned_project_falls_back_to_last_project(self):
        from frontend.app import build_window

        first = self.service.create_project("已移走", FULL_FRAME)["projectId"]
        self.window.default_action.trigger()
        self.service.create_project("备用", FULL_FRAME)
        last = self.service.create_project("上次使用", FULL_FRAME)["projectId"]
        (self.service.root / first).rename(self.tmp / "moved")
        window, service = build_window(root=self.service.root, autoconnect=False)
        self.addCleanup(window.close)
        self.assertEqual(service.project["projectId"], last)

    def test_single_project_reopens_and_switching_clears_rows(self):
        from frontend.app import build_window
        project = self.service.create_project("重开", FULL_FRAME)
        window, service = build_window(root=self.service.root, autoconnect=False)
        self.addCleanup(window.close)
        self.assertEqual(service.project["projectId"], project["projectId"])
        window._append_event({"eventId": "evt_0001"})
        second = service.create_project("另一个", FULL_FRAME)
        self.assertEqual(window.events.rowCount(), 0)
        self.assertEqual(window.project_box.currentData(), second["projectId"])
        window.project_box.setCurrentIndex(window.project_box.findData(project["projectId"]))
        self.assertEqual(service.project["projectId"], project["projectId"])

    def test_cancel_camera_start_during_video_switch(self):
        self.service.create_project("切换", FULL_FRAME)
        ready, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def start(*args, **kwargs):
            ready.set()
            release.wait(3)
            return "cancelled"

        self.service.source = Mock(live=True)
        with patch.object(self.service.bridge, "start_session", side_effect=start), \
                patch.object(self.service.bridge, "stop_session") as stop, \
                patch.object(self.service, "_start_inference") as infer:
            self.assertTrue(self.service.start_control())
            self.assertTrue(ready.wait(2))
            self.service.connect_source("video", path=synthetic_video(self.tmp / "new.avi"))
            self.pump(lambda: isinstance(self.service.source, VideoSource))
            release.set()
            self.pump(lambda: stop.called)
            stop.assert_called_once_with("cancelled")
            infer.assert_not_called()
            self.assertIsNone(self.service.session_id)

    def test_camera_preview_and_mutual_exclusion(self):
        self.service.create_project("预览", FULL_FRAME)
        self.service.source = Mock(live=True)
        self.service._record_stop = threading.Event()
        self.assertFalse(self.service.start_control())
        self.service._record_stop = None
        self.service._training_task = "training"
        self.assertFalse(self.service.start_control())
        self.service._training_task = None
        with patch.object(self.service.bridge, "start_session", return_value="preview") as start, \
                patch.object(self.service.bridge, "session_info", return_value={"versionId": "ver_0002"}), \
                patch.object(self.service.bridge, "stop_session"), \
                patch.object(self.service, "_start_inference"):
            self.assertTrue(self.service.start_preview("ver_0002"))
            self.pump(lambda: self.service.session_id is not None)
            start.assert_called_once_with(self.service.project["projectId"], "camera", "preview",
                                          version_id="ver_0002")
            self.assertEqual(self.service.session_mode, "preview")
            self.service.stop_control()

    def test_control_feedback_includes_stability_and_survives_stop(self):
        from backend import store
        from camera import Frame

        project = self.service.create_project("模拟摄像头", FULL_FRAME, preset=True)
        project["activeVersion"] = "ver_0001"
        store.save_project(project, root=self.service.bridge.root)
        sessions = self.service.bridge.sessions
        engine = Mock()
        engine.predict.return_value = {
            "top1ClassId": "cls_0002", "score": .96, "margin": .9, "latencyMs": 3.0,
        }
        sessions._factory = Mock(return_value=engine)
        sessions._launcher = Mock()
        sessions._launcher.launch.return_value = {
            "actionId": "act_0001", "result": "STARTED", "durationMs": 2.0,
        }
        start_ms = time.monotonic_ns() // 1_000_000 - 250

        def next_frame(after, timeout):
            if after >= 3:
                time.sleep(.01)
                raise TimeoutError
            return Frame(after + 1, start_ms + 100 * after, np.zeros((64, 64, 3), np.uint8))

        self.service.source = Mock(live=True)
        self.service.source.wait_for_frame.side_effect = next_frame
        self.service.source.latest.return_value = None
        self.assertTrue(self.service.start_control())
        self.pump(lambda: self.window.events.rowCount() == 1)
        sid = self.service.session_id
        self.service.stop_control()
        summary = self.service.bridge.performance(sid)
        self.assertEqual(summary["feedback"]["count"], 1)
        self.assertGreaterEqual(summary["feedback"]["p95Ms"], 250)
        self.assertEqual(summary["launch"]["p95Ms"], 2.0)
        self.assertEqual(summary["p95Ms"], 3.0)

    def test_record_to_eof_saves_clip(self):
        self.service.create_project("示教", FULL_FRAME)
        self.service.source = VideoSource(synthetic_video(self.tmp / "label.avi"), speed=4).start()
        self.service.start_recording()
        self.pump(lambda: len(self.service.clips()) == 1)
        self.assertGreater(self.service.clips()[0].duration_ms, 0)

    def test_project_creation_fills_panels(self):
        project = self.service.create_project("界面联调", (0.2, 0.1, 0.9, 0.85))
        self.window._reload_projects()
        self.window._on_project_changed(self.service.project)
        self.assertEqual(self.window.rules.classes.rowCount(), 1)  # 空闲
        self.service.add_class("OK")
        self.window._on_project_changed(self.service.project)
        self.assertEqual(self.window.rules.classes.rowCount(), 2)
        self.assertEqual(self.window.project_box.currentData(), project["projectId"])
        reloaded = self.service.bridge.load_project(project["projectId"])
        self.assertEqual(reloaded["roi"], [0.2, 0.1, 0.9, 0.85])

    def test_roi_edit_persists(self):
        project = self.service.create_project("取景", FULL_FRAME)
        self.window._reload_projects()
        self.window.preview.set_roi((0.3, 0.2, 0.8, 0.7))
        self.window._on_roi_edited((0.3, 0.2, 0.8, 0.7))
        reloaded = self.service.bridge.load_project(project["projectId"])
        self.assertEqual(reloaded["roi"], [0.3, 0.2, 0.8, 0.7])
        self.assertIn("取景框", self.window.roi_label.text())

    def test_event_row_and_start_guard(self):
        self.service.create_project("事件", FULL_FRAME)
        self.window._reload_projects()
        self.window._on_project_changed(self.service.project)
        self.window._append_event({"eventId": "evt_0001", "tMs": 1234, "className": "OK",
                                   "ruleType": "单姿态", "actionName": "启动示例 1",
                                   "program": "C:/x/示例1.exe", "result": "STARTED"})
        self.assertEqual(self.window.events.rowCount(), 1)
        self.assertEqual(self.window.events.item(0, 0).text(), "1.23 秒")
        self.assertEqual(self.window.events.item(0, 6).text(), "已启动 启动示例 1")
        # 没有启用模型时不允许开始控制
        self.assertFalse(self.window.control.start.isEnabled())
        self.assertIn("尚未启用模型", self.window.control.mode_label.text())

    def test_training_without_samples_reports_error(self):
        self.service.create_project("训练", FULL_FRAME)
        self.window._on_project_changed(self.service.project)
        messages = []
        self.service.error.connect(messages.append)
        self.assertIsNone(self.service.start_training())
        self.assertTrue(any("示教样本" in text for text in messages))


if __name__ == "__main__":
    unittest.main()
