"""训练任务的后台编排：提取特征 → 训练 → 保存候选版本，并推送进度事件。

``listener`` 在后台线程被调用，事件字典始终含 ``taskId``；Qt 层可用信号桥接，
但本模块不依赖 Qt。
"""

from __future__ import annotations

import itertools
import logging
import threading
from datetime import datetime

from backend import features, samples, store, training

logger = logging.getLogger(__name__)


class TrainingService:
    def __init__(self, listener=None, *, root=None, model_dir=None, trainer=None, extractor=None,
                 allow_unvalidated=False):
        self._listener = listener
        self._allow_unvalidated = allow_unvalidated
        self._root = root
        self._model_dir = model_dir
        self._trainer = trainer
        self._extractor = extractor
        self._lock = threading.Lock()
        self._tasks = {}
        self._threads = {}
        self._running = set()
        self._counter = itertools.count(1)

    def start_training(self, project_id):
        """提交训练并立即返回任务 ID；同一项目同时只允许一个任务。"""
        store.load_project(project_id, root=self._root)
        with self._lock:
            if project_id in self._running:
                raise store.ProjectError("该项目已有训练任务在运行")
            task_id = f"trn_{next(self._counter):04d}"
            record = {
                "taskId": task_id,
                "projectId": project_id,
                "status": "running",
                "events": [],
                "result": None,
                "reason": None,
                "issues": [],
                "startedAt": _now(),
                "finishedAt": None,
            }
            thread = threading.Thread(
                target=self._run, args=(task_id, project_id), daemon=True, name=task_id,
            )
            self._tasks[task_id] = record
            self._threads[task_id] = thread
            self._running.add(project_id)
            thread.start()
        return task_id

    def get_task(self, task_id):
        with self._lock:
            record = self._tasks.get(task_id)
            if record is None:
                raise store.ProjectError(f"任务不存在：{task_id}")
            snapshot = dict(record)
            snapshot["events"] = list(record["events"])
            return snapshot

    def wait(self, task_id, timeout=None):
        with self._lock:
            thread = self._threads.get(task_id)
        if thread is None:
            raise store.ProjectError(f"任务不存在：{task_id}")
        thread.join(timeout)
        return self.get_task(task_id)

    def _run(self, task_id, project_id):
        try:
            self._emit(task_id, {"type": "started"})
            self._emit(task_id, {"type": "stage", "stage": "validating"})
            store.load_project(project_id, root=self._root)

            self._emit(task_id, {"type": "stage", "stage": "extracting"})
            clips = samples.list_clips(project_id, root=self._root)
            for index, clip in enumerate(clips, start=1):
                result = features.extract_clip(
                    project_id, clip["clipId"], root=self._root,
                    model_dir=self._model_dir, extractor=self._extractor,
                )
                if result["failed"]:
                    raise store.ProjectValidationError([
                        f"片段 {clip['clipId']} 有 {len(result['failed'])} 帧无法提取特征"
                    ])
                self._emit(task_id, {
                    "type": "stage", "stage": "extracting", "clipId": clip["clipId"],
                    "index": index, "total": len(clips),
                })

            self._emit(task_id, {"type": "stage", "stage": "training"})
            outcome = training.train_head(
                project_id, root=self._root, model_dir=self._model_dir,
                trainer=self._trainer, allow_unvalidated=self._allow_unvalidated,
                progress=lambda epoch, total, logs: self._emit(task_id, {
                    "type": "epoch", "epoch": epoch, "epochs": total, **(logs or {}),
                }),
            )
            self._finish(task_id, "finished", result=outcome)
            self._emit(task_id, {"type": "finished", "result": outcome})
        except store.ProjectError as exc:
            issues = getattr(exc, "issues", None) or [str(exc)]
            self._finish(task_id, "failed", reason=str(exc), issues=issues)
            self._emit(task_id, {"type": "failed", "reason": str(exc), "issues": issues})
        except Exception as exc:  # noqa: BLE001
            logger.exception("训练任务 %s 失败", task_id)
            reason = f"{type(exc).__name__}: {exc}"
            self._finish(task_id, "failed", reason=reason)
            self._emit(task_id, {"type": "failed", "reason": reason})
        finally:
            with self._lock:
                self._running.discard(project_id)

    def _finish(self, task_id, status, *, result=None, reason=None, issues=None):
        with self._lock:
            record = self._tasks[task_id]
            record["status"] = status
            record["result"] = result
            record["reason"] = reason
            record["issues"] = list(issues or [])
            record["finishedAt"] = _now()

    def _emit(self, task_id, event):
        event = {"taskId": task_id, **event}
        with self._lock:
            record = self._tasks.get(task_id)
            if record is not None:
                record["events"].append(event)
        if self._listener is not None:
            try:
                self._listener(event)
            except Exception:  # noqa: BLE001
                logger.exception("训练事件监听器异常")


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")
