"""动作事件记录与关键帧缓存。

事件追加到 ``events/events.csv``；关键帧按事件存放在 ``events/keyframes/<eventId>/``，
写真 JPEG 时使用 ``imencode`` 以兼容中文路径。缓存超过保留期后由 ``cleanup`` 清理。
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import threading
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from backend import store
from backend.jsonio import write_json

logger = logging.getLogger(__name__)

COLUMNS = [
    "eventId", "sessionId", "frameId", "source", "tMs", "classId", "ruleId",
    "ruleType", "versionId", "actionId", "launchResult", "launchReason", "createdAt",
]


def _sequence_of(event_id):
    text = str(event_id or "")
    if not text.startswith("evt_"):
        return 0
    try:
        return int(text[4:])
    except ValueError:
        return 0


class EventStore:
    def __init__(self, *, retention_days=7):
        self._retention = timedelta(days=retention_days)
        self._lock = threading.Lock()

    def record(self, project_id, event, *, root=None):
        directory = store.project_dir(project_id, root) / "events"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "events.csv"
        launch = event.get("launch") or {}
        row = {
            "eventId": event["eventId"],
            "sessionId": event.get("sessionId"),
            "frameId": event.get("frameId"),
            "source": event.get("source"),
            "tMs": event.get("tMs"),
            "classId": event.get("classId"),
            "ruleId": event.get("ruleId"),
            "ruleType": event.get("type"),
            "versionId": event.get("versionId"),
            "actionId": event.get("actionId"),
            "launchResult": launch.get("result"),
            "launchReason": launch.get("reason", ""),
            "createdAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        with self._lock:
            new_file = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=COLUMNS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        return row

    def next_sequence(self, project_id, *, root=None):
        """返回下一个事件序号；跨进程从已有 CSV 与关键帧目录续号，避免编号复用。"""
        base = store.project_dir(project_id, root) / "events"
        highest = 0
        path = base / "events.csv"
        if path.is_file():
            with path.open("r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    highest = max(highest, _sequence_of(row.get("eventId")))
        keyframes = base / "keyframes"
        if keyframes.is_dir():
            for entry in keyframes.iterdir():
                highest = max(highest, _sequence_of(entry.name))
        return highest + 1

    def save_frames(self, project_id, event_id, frames, *, root=None):
        """保存关键帧；``frames`` 每项含 ``stage / frameId / tMs / bgr``。"""
        if not frames:
            return []
        directory = store.project_dir(project_id, root) / "events" / "keyframes" / event_id
        directory.mkdir(parents=True, exist_ok=True)

        saved = []
        metadata = self._frame_info(directory)
        for frame in frames:
            name = f"{frame['stage']}_{frame['frameId']}.jpg"
            ok, buffer = cv2.imencode(".jpg", frame["bgr"])
            if not ok:
                logger.warning("关键帧编码失败：%s", name)
                continue
            (directory / name).write_bytes(buffer.tobytes())
            metadata[name] = {k: frame[k] for k in ("tMs", "top1ClassId", "score", "margin")
                              if k in frame}
            saved.append(name)
        if saved:
            write_json(directory / "frames.json", metadata)
        return saved

    @staticmethod
    def _frame_info(directory):
        try:
            return json.loads((directory / "frames.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}  # 旧版事件仅有 JPEG

    def get_event(self, project_id, event_id, *, root=None):
        row = self._find(project_id, event_id, root=root)
        if row is None:
            raise store.ProjectError(f"事件不存在：{event_id}")

        directory = store.project_dir(project_id, root) / "events" / "keyframes" / event_id
        frames = []
        if directory.is_dir():
            metadata = self._frame_info(directory)
            for path in sorted(directory.glob("*.jpg")):
                stage, _, frame_part = path.stem.partition("_")
                try:
                    frame_id = int(frame_part)
                except ValueError:
                    frame_id = None
                frames.append({
                    **metadata.get(path.name, {}),
                    "name": path.name,
                    "stage": stage,
                    "frameId": frame_id,
                    "path": str(path),
                })

        result = dict(row)
        result["keyframes"] = frames
        result["available"] = bool(frames)
        if not frames:
            result["message"] = "关键帧已过期或未保存，请重新演示"
        return result

    def cleanup(self, project_id, *, root=None, now=None):
        """删除超过保留期的关键帧目录，返回清理数量。"""
        base = store.project_dir(project_id, root) / "events" / "keyframes"
        if not base.is_dir():
            return 0

        now = now or datetime.now()
        removed = 0
        for entry in base.iterdir():
            if not entry.is_dir() or entry.is_symlink() or not _sequence_of(entry.name):
                continue
            try:
                modified = datetime.fromtimestamp(entry.stat().st_mtime)
            except OSError:
                continue
            if now - modified > self._retention:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

    def _find(self, project_id, event_id, root=None):
        path = store.project_dir(project_id, root) / "events" / "events.csv"
        if not path.is_file():
            return None
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("eventId") == event_id:
                    return row
        return None
