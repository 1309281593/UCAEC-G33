import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from camera import Frame, crop_frame, export_clip, record_clip
from camera.__main__ import UserQuit, collect
from camera.video import BASE_LABELS


def decode(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


class TimedFrames:
    """A slow camera whose third frame arrives 300 ms after the one before it."""

    def __init__(self):
        self.frames = []
        for i, ms in enumerate([0, 100, 200, 500, 600]):
            image = np.zeros((48, 64, 3), np.uint8)
            image[:, :32, 0] = 40 * i
            image[:, 32:, 2] = 240
            self.frames.append(Frame(i + 1, ms, image))

    def wait_for_frame(self, after_id=0):
        return self.frames[after_id]


class CameraMediaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "摄像头样例"
        self.root.mkdir()
        self.video = self.root / "原始录像.avi"
        self.stream = TimedFrames()
        record_clip(self.stream, self.video, seconds=0.5, fps=10)

    def test_recording_uses_elapsed_time_and_preserves_channels_and_orientation(self):
        roi = (0.0, 0.25, 0.5, 0.75)
        manifest = export_clip(self.video, self.root / "组", clip_id="take", label="THUMB_UP",
                               roi=roi, sample_hz=10)
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual([r["tMs"] for r in rows], [0, 100, 200, 300, 400])
        self.assertEqual(len({r["frameId"] for r in rows}), len(rows))
        # Camera time 100 is media zero. Hold the last available image during the gap.
        for row, source_index in zip(rows, [1, 2, 2, 2, 3]):
            jpeg = decode(manifest.parent / row["fileName"])
            live = crop_frame(self.stream.frames[source_index].bgr, roi)
            self.assertEqual(jpeg.shape, (24, 32, 3))
            self.assertFalse(live.flags.writeable)
            np.testing.assert_allclose(jpeg.mean(axis=(0, 1)), live.mean(axis=(0, 1)), atol=4)

    def test_overlapping_selections_keep_source_ids_and_absolute_times(self):
        def selection(folder, start, end):
            manifest = export_clip(self.video, self.root / folder, clip_id="take", split="test",
                                   start_ms=start, end_ms=end, sample_hz=100)
            return json.loads(manifest.read_text(encoding="utf-8"))

        first = selection("a", 100, 300)
        second = selection("b", 180, 400)
        self.assertEqual([r["tMs"] for r in first], [100, 200])
        self.assertEqual([r["tMs"] for r in second], [200, 300])
        self.assertEqual(first[-1]["frameId"], second[0]["frameId"])
        self.assertIsNone(first[0]["label"])

    def test_failed_export_leaves_destination_available_for_retry(self):
        target = self.root / "group"
        with self.assertRaises(ValueError):
            export_clip(self.video, target, clip_id="take", split="train")
        with self.assertRaises(ValueError):
            export_clip(self.video, target, clip_id="take", split="test", start_ms=1000)
        self.assertFalse(target.exists())
        manifest = export_clip(self.video, target, clip_id="take", split="test")
        with self.assertRaises(FileExistsError):
            export_clip(self.video, target, clip_id="another", split="test")
        self.assertTrue(manifest.is_file())

    def test_cancelled_recording_discards_partial_video(self):
        destination = self.root / "cancel.avi"

        def cancel(frame, elapsed):
            if elapsed > 0:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            record_clip(self.stream, destination, seconds=0.5, fps=10, on_frame=cancel)
        self.assertFalse(destination.exists())

    def test_manual_stop_saves_a_decodable_clip(self):
        stop = threading.Event()
        destination = self.root / "manual.avi"

        def stop_after_two_frames(frame, elapsed):
            if elapsed >= 0.1:
                stop.set()

        record_clip(self.stream, destination, seconds=None, fps=10,
                    on_frame=stop_after_two_frames, stop_event=stop)
        capture = cv2.VideoCapture(str(destination))
        try:
            self.assertTrue(capture.read()[0])
            self.assertLess(capture.get(cv2.CAP_PROP_FRAME_COUNT), 10)
        finally:
            capture.release()

    def test_immediate_manual_stop_saves_one_frame(self):
        stop = threading.Event()
        stop.set()
        destination = self.root / "instant.avi"
        record_clip(self.stream, destination, seconds=None, stop_event=stop)
        capture = cv2.VideoCapture(str(destination))
        try:
            self.assertTrue(capture.read()[0])
            self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 1)
        finally:
            capture.release()

    @unittest.skipUnless(shutil.which("ffmpeg"), "VFR fixture requires ffmpeg")
    def test_variable_frame_rate_import_uses_presentation_timestamps(self):
        video = self.root / "variable.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc=size=64x48:rate=10:duration=1", "-vf",
                        "select='eq(n,0)+eq(n,1)+eq(n,4)+eq(n,9)'",
                        "-fps_mode", "vfr", "-c:v", "ffv1", str(video)], check=True)
        manifest = export_clip(video, self.root / "vfr", clip_id="variable", split="test", sample_hz=10)
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual([r["tMs"] for r in rows], [0, 100, 400, 900])


class GuidedCollectionTests(unittest.TestCase):
    def test_cancel_then_resume_preserves_reviewed_clips(self):
        class Stream:
            image = np.full((48, 64, 3), 100, dtype=np.uint8)

            def wait_for_frame(self, after_id=0):
                return Frame(after_id + 1, after_id * 100, self.image)

        # Exercise the actual recording/export code with operator key presses supplied in order.
        decisions = iter([ord("r"), 13, 27])

        def keypress(image, message):
            if "SPACE record" in message:
                return ord(" ")
            if "ENTER save" in message:
                key = next(decisions, 13)
                if key == 27:
                    raise UserQuit
                return key
            return 255

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp) / "takes"
            args = SimpleNamespace(output=root, roi=(0, 0, 1, 1), split="train")
            with patch("camera.__main__.show", side_effect=keypress):
                with self.assertRaises(UserQuit):
                    collect(Stream(), args)
                self.assertEqual([p.name for p in root.iterdir()], ["THUMB_UP-01"])
                first = root / "THUMB_UP-01" / "clip.json"
                saved = first.read_bytes()
                collect(Stream(), args)
            self.assertEqual(first.read_bytes(), saved)
            self.assertEqual(len(list(root.iterdir())), 8)
            clip_ids = set()
            for label in BASE_LABELS:
                for take in (1, 2):
                    folder = root / f"{label}-{take:02}"
                    settings = json.loads((folder / "clip.json").read_text())
                    rows = json.loads((folder / "images" / "manifest.json").read_text())
                    self.assertTrue((folder / settings["video"]).is_file())
                    self.assertEqual(len(rows), 30)
                    self.assertTrue(all(row["label"] == label and row["clipId"] == settings["clipId"]
                                        for row in rows))
                    clip_ids.add(settings["clipId"])
            self.assertEqual(len(clip_ids), 8)


if __name__ == "__main__":
    unittest.main()
