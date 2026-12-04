import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from backend import config, features, samples, store, training, training_service
from backend.training_service import TrainingService


class DummyModel:
    def save(self, path):
        Path(path).write_bytes(b"fake-head")


class FakeTrainer:
    def __call__(self, x, y, val_x, val_y, class_count, epochs, seed=None, progress=None):
        if progress is not None:
            progress(1, epochs, {"valLoss": 0.5, "valAccuracy": 0.8})
        return {
            "model": DummyModel(),
            "valLoss": 0.4,
            "valAccuracy": 0.85,
            "bestEpoch": 2,
            "epochsRun": epochs,
        }


class BlockingTrainer(FakeTrainer):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, *args, **kwargs):
        self.started.set()
        self.release.wait(10)
        return super().__call__(*args, **kwargs)


class FakeExtractor:
    def __init__(self, dim=4):
        self.dim = dim

    def __call__(self, batch):
        return np.stack([
            np.full(self.dim, float(batch[index].mean()), dtype=np.float32)
            for index in range(len(batch))
        ])


class TrainingServiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.images_dir = base / "images"
        self.images_dir.mkdir()
        self.model_dir = base / "models" / "mobilenetv3-small"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "saved_model.pb").write_bytes(b"weights-v1")

        project = store.create_project({"name": "任务测试"}, root=self.root)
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

    def service(self, listener=None, trainer=None):
        return TrainingService(
            listener,
            root=self.root,
            model_dir=self.model_dir,
            trainer=trainer or FakeTrainer(),
            extractor=FakeExtractor(),
        )

    def test_full_flow_reports_stages_and_result(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        events = []
        service = self.service(events.append)

        task_id = service.start_training(self.pid)
        self.assertRegex(task_id, r"^trn_\d{4}$")
        task = service.wait(task_id, timeout=20)

        self.assertEqual(task["status"], "finished")
        self.assertEqual(task["result"]["versionId"], "ver_0001")
        self.assertEqual(task["result"]["metrics"]["epochsRun"], training.MAX_EPOCHS)
        self.assertEqual(task["result"]["classIds"], ["cls_0001", "cls_0002"])
        self.assertEqual(task["projectId"], self.pid)
        self.assertIsNotNone(task["finishedAt"])

        types = [event["type"] for event in events]
        self.assertEqual(types[0], "started")
        self.assertEqual(types[-1], "finished")
        self.assertNotIn("failed", types)

        stages = [event["stage"] for event in events if event["type"] == "stage"]
        self.assertEqual(stages[0], "validating")
        self.assertEqual(stages[-1], "training")
        self.assertEqual(stages.count("extracting"), 3)

        epochs = [event for event in events if event["type"] == "epoch"]
        self.assertEqual(len(epochs), 1)
        self.assertEqual(epochs[0]["epoch"], 1)
        self.assertEqual(epochs[0]["epochs"], training.MAX_EPOCHS)
        self.assertEqual(epochs[0]["valLoss"], 0.5)
        self.assertEqual(epochs[0]["valAccuracy"], 0.8)

        cache = features.cache_path(self.pid, root=self.root, model_dir=self.model_dir)
        self.assertTrue((cache / "clip-a#0.npy").is_file())
        self.assertTrue((cache / "clip-b#0.npy").is_file())

    def test_failure_reports_reason_and_keeps_no_version(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        events = []
        service = self.service(events.append)

        task = service.wait(service.start_training(self.pid), timeout=20)
        self.assertEqual(task["status"], "failed")
        self.assertIn("验证集为空", task["reason"])
        self.assertTrue(task["issues"])
        self.assertIsNone(task["result"])
        self.assertEqual(events[-1]["type"], "failed")
        self.assertEqual(list((self.root / self.pid / "versions").iterdir()), [])

    def test_same_project_rejects_second_running_task(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        blocking = BlockingTrainer()
        service = self.service(trainer=blocking)

        task_id = service.start_training(self.pid)
        self.assertTrue(blocking.started.wait(10))
        with self.assertRaises(store.ProjectError):
            service.start_training(self.pid)

        blocking.release.set()
        self.assertEqual(service.wait(task_id, timeout=20)["status"], "finished")

    def test_unknown_project_rejected_synchronously(self):
        with self.assertRaises(store.ProjectNotFound):
            self.service().start_training("prj_000000000000")

    def test_listener_failure_does_not_abort_task(self):
        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])

        def broken(_event):
            raise RuntimeError("界面已关闭")

        with mock.patch.object(training_service.logger, "exception"):
            service = self.service(broken)
            task = service.wait(service.start_training(self.pid), timeout=20)
        self.assertEqual(task["status"], "finished")

    def test_get_task_snapshot_and_unknown(self):
        service = self.service()
        with self.assertRaises(store.ProjectError):
            service.get_task("trn_9999")

        self.import_frames("clip-a", "train", ["cls_0001", "cls_0002"])
        self.import_frames("clip-b", "val", ["cls_0001", "cls_0002"])
        task = service.wait(service.start_training(self.pid), timeout=20)
        self.assertIsInstance(task["events"], list)
        self.assertTrue(task["events"])


if __name__ == "__main__":
    unittest.main()
