"""推理会话：来源与模式校验、单帧提交、失效处理。

同一项目同时只保留一个活跃会话；重新开始、停止或切换模型版本都会使旧会话失效，
之后的提交一律拒绝，旧帧结果不再返回。
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

from backend import inference, rules, store
from backend.events import EventStore
from backend.launcher import Launcher
from backend.metrics import PerformanceRecorder
from backend.state_machine import StabilityFilter

logger = logging.getLogger(__name__)

SOURCES = ("camera", "replay")
MODES = ("preview", "control")


class SessionService:
    def __init__(self, *, root=None, model_dir=None, engine_factory=None,
                 stability_factory=StabilityFilter, rule_factory=None, launcher=None,
                 event_store=None, after_frames=10, recent_frames=15, performance=None):
        self._root = root
        self._model_dir = model_dir
        self._factory = engine_factory or _default_engine
        self._stability_factory = stability_factory
        self._rule_factory = rule_factory or default_rule_engine
        self._launcher = launcher or Launcher()
        self._events = event_store or EventStore()
        self._performance = performance or PerformanceRecorder()
        self._after_frames = after_frames
        self._recent_frames = recent_frames
        self._lock = threading.Lock()
        self._sessions = {}
        self._counter = itertools.count(1)

    def start_session(self, project_id, source, mode):
        """建立会话并返回会话 ID；实控只允许摄像头来源。"""
        project = store.load_project(project_id, root=self._root)
        if source not in SOURCES:
            raise store.ProjectValidationError([f"来源必须是 {list(SOURCES)} 之一"])
        if mode not in MODES:
            raise store.ProjectValidationError([f"模式必须是 {list(MODES)} 之一"])
        if mode == "control" and source != "camera":
            raise store.ProjectValidationError(["录像会话只能以 preview 模式运行"])

        version = project["activeVersion"]
        if version is None:
            raise store.ProjectValidationError(["尚未启用模型，无法开始会话"])

        self.invalidate_project(project_id, "已开始新的会话")
        started = time.perf_counter()
        engine = self._factory(project_id, version, root=self._root, model_dir=self._model_dir)
        first_load_ms = (time.perf_counter() - started) * 1000

        with self._lock:
            session_id = f"ses_{next(self._counter):04d}"
            self._sessions[session_id] = {
                "sessionId": session_id,
                "projectId": project_id,
                "source": source,
                "mode": mode,
                "versionId": version,
                "status": "active",
                "startedAt": _now(),
                "endedAt": None,
                "closeReason": None,
                "frames": 0,
                "engine": engine,
                "stability": self._stability_factory(),
                "rules": self._rule_factory(
                    project,
                    event_id_start=self._events.next_sequence(project_id, root=self._root),
                ),
                "actions": {item["actionId"]: item for item in project["actions"]},
                "recent": deque(maxlen=self._recent_frames),
                "steps": {},
                "after": None,
                "lock": threading.Lock(),
            }
        self._performance.session_started(session_id, first_load_ms)
        return session_id

    def submit_frame(self, session_id, frame_id, t_ms, crop):
        """提交一帧裁剪图并返回预测；会话失效或版本切换时拒绝。"""
        session = self._session(session_id)
        if not _is_int(frame_id) or frame_id < 0:
            raise store.ProjectValidationError(["frameId 必须是非负整数"])
        if not _is_number(t_ms) or t_ms < 0:
            raise store.ProjectValidationError(["tMs 必须是非负数"])
        if (
            not isinstance(crop, np.ndarray)
            or crop.ndim != 3
            or crop.shape[2] != 3
            or crop.dtype != np.uint8
            or crop.shape[0] == 0
            or crop.shape[1] == 0
        ):
            raise store.ProjectValidationError(["crop 必须是 uint8 的三通道图像"])
        if session["status"] != "active":
            raise store.ProjectError("会话已失效")

        project = store.load_project(session["projectId"], root=self._root)
        if project["activeVersion"] != session["versionId"]:
            self._close(session, "模型版本已切换")
            raise store.ProjectError("模型版本已切换，会话已失效")

        with session["lock"]:
            if session["status"] != "active":
                raise store.ProjectError("会话已失效")
            result = session["engine"].predict(crop)
            self._performance.record_frame(session_id, result["latencyMs"])

        if session["status"] != "active":
            raise store.ProjectError("会话已失效")

        stable = session["stability"].update(t_ms, result["top1ClassId"], result["score"], result["margin"])
        session["recent"].append((frame_id, float(t_ms), crop.copy()))

        rule_events = session["rules"].update(
            t_ms, stable["stableClassId"], stable_changed=stable["stableChanged"],
        )
        for hit in session["rules"].take_step_hits():
            buffer = session["steps"].setdefault(hit["ruleId"], [])
            if hit["stepIndex"] == 0:
                buffer.clear()
            buffer.append((hit["stepIndex"], frame_id, float(t_ms), crop.copy()))

        actions = session["actions"]
        preview = session["mode"] != "control" or session["source"] != "camera"
        events = []
        for event in rule_events:
            action = actions.get(event["actionId"])
            if action is None:
                outcome = {"actionId": event["actionId"], "result": "FAILED", "reason": "动作不存在"}
            else:
                outcome = self._launcher.launch(action, preview=preview)
                if "durationMs" in outcome:
                    self._performance.record_launch(outcome["durationMs"])
            event.update({
                "sessionId": session_id,
                "frameId": frame_id,
                "source": session["source"],
                "versionId": session["versionId"],
                "launch": outcome,
            })
            events.append(event)
            self._persist_event(session, event, frame_id, t_ms, crop)

        self._capture_after(session, frame_id, t_ms, crop)

        session["frames"] += 1
        return {
            "sessionId": session_id,
            "frameId": frame_id,
            "tMs": t_ms,
            "versionId": session["versionId"],
            **result,
            **stable,
            "events": events,
        }

    def stop_session(self, session_id):
        """关闭会话；重复停止幂等。"""
        session = self._session(session_id)
        self._close(session, "stopped")
        return {"sessionId": session_id, "status": session["status"]}

    def _persist_event(self, session, event, frame_id, t_ms, crop):
        frames = [
            {"stage": "before", "frameId": old_id, "tMs": old_ms, "bgr": old_crop}
            for old_id, old_ms, old_crop in list(session["recent"])[:-1]
        ]
        frames.append({"stage": "trigger", "frameId": frame_id, "tMs": t_ms, "bgr": crop})
        if event["type"] == "sequence":
            for step_index, step_frame, step_ms, step_crop in session["steps"].pop(event["ruleId"], []):
                frames.append({
                    "stage": f"step{step_index}", "frameId": step_frame,
                    "tMs": step_ms, "bgr": step_crop,
                })

        self._events.record(session["projectId"], event, root=self._root)
        self._events.save_frames(session["projectId"], event["eventId"], frames, root=self._root)

        after = session.get("after")
        if after is None:
            session["after"] = {
                "eventIds": [event["eventId"]],
                "triggerFrameId": frame_id,
                "remaining": self._after_frames,
            }
        else:
            after["eventIds"].append(event["eventId"])
            after["remaining"] = max(after["remaining"], self._after_frames)

    def _capture_after(self, session, frame_id, t_ms, crop):
        after = session.get("after")
        if not after or after["remaining"] <= 0 or frame_id <= after["triggerFrameId"]:
            return
        for event_id in after["eventIds"]:
            self._events.save_frames(
                session["projectId"], event_id,
                [{"stage": "after", "frameId": frame_id, "tMs": t_ms, "bgr": crop}],
                root=self._root,
            )
        after["remaining"] -= 1
        if after["remaining"] <= 0:
            session["after"] = None

    def get_session(self, session_id):
        session = self._session(session_id)
        keys = ("sessionId", "projectId", "source", "mode", "versionId",
                "status", "startedAt", "endedAt", "closeReason", "frames")
        return {key: session[key] for key in keys}

    def get_performance(self, session_id=None):
        """返回指定会话或全局的性能统计（P50/P95、推理频率）。"""
        if session_id is None:
            return self._performance.summary()
        summary = self._performance.session_summary(session_id)
        if summary is None:
            raise store.ProjectError(f"会话不存在：{session_id}")
        return summary

    def invalidate_project(self, project_id, reason="会话已失效"):
        """使某项目的全部活跃会话失效，供切换项目/输入/模型时调用。"""
        with self._lock:
            targets = [
                item for item in self._sessions.values()
                if item["projectId"] == project_id and item["status"] == "active"
            ]
        for item in targets:
            self._close(item, reason)

    def _close(self, session, reason):
        with self._lock:
            if session["status"] != "active":
                return
            session["status"] = "closed"
            session["closeReason"] = reason
            session["endedAt"] = _now()
        engine = session.get("engine")
        session["engine"] = None
        if engine is not None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001
                logger.exception("关闭推理引擎失败")

    def _session(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise store.ProjectError(f"会话不存在：{session_id}")
        return session


def _default_engine(project_id, version_id, *, root=None, model_dir=None):
    return inference.InferenceEngine(project_id, version_id, root=root, model_dir=model_dir)


def default_rule_engine(project, *, event_id_start=1):
    idle = next((item["classId"] for item in project["categories"] if item["isIdle"]), None)
    return rules.RuleEngine(project["rules"], idle_class_id=idle,
                            event_id_start=event_id_start)


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)
