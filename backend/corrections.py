"""事件纠正：把用户确认的关键帧保存为训练样本。

修正样本以 ``split=train`` 写入 ``samples/fix-<eventId>/``，按帧 ID 去重；
重复纠正同一帧只更新标签，标签传 ``None`` 表示舍弃该帧。
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

import cv2
import numpy as np

from backend import store
from backend.events import EventStore
from backend.jsonio import write_json

logger = logging.getLogger(__name__)

_EVENT_ID = re.compile(r"^evt_\d{4}$")
_CLIP_ID = re.compile(r"^[A-Za-z0-9_-]+$")

_lock = threading.Lock()


def correct_frames(project_id, event_id, labels_by_frame, *, root=None):
    """按帧号提交修正标签，返回增删改统计。

    ``labels_by_frame`` 形如 ``{3: "cls_0002", 4: None}``；``None`` 表示舍弃。
    """
    if not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
        raise store.ProjectValidationError([f"事件 ID 不合法：{event_id!r}"])
    if not isinstance(labels_by_frame, dict) or not labels_by_frame:
        raise store.ProjectValidationError(["labels_by_frame 必须是非空字典"])

    project = store.load_project(project_id, root=root)
    valid_classes = {item["classId"] for item in project["categories"]}

    event = EventStore().get_event(project_id, event_id, root=root)
    if not event["available"]:
        raise store.ProjectValidationError(["关键帧已过期或未保存，请重新演示"])

    frames = {}
    for item in event["keyframes"]:
        frame_id = item.get("frameId")
        if frame_id is None:
            continue
        if frame_id not in frames or item["stage"] == "trigger":
            frames[frame_id] = item

    issues = []
    requested = {}
    for key, label in labels_by_frame.items():
        try:
            frame_id = int(key)
        except (TypeError, ValueError):
            issues.append(f"帧号不合法：{key!r}")
            continue
        if frame_id not in frames:
            issues.append(f"事件中没有帧 {frame_id} 的关键帧")
            continue
        if label is not None:
            if not isinstance(label, str) or label not in valid_classes:
                issues.append(f"帧 {frame_id} 的标签不属于当前项目：{label!r}")
                continue
        requested[frame_id] = label

    if not requested:
        issues.append("没有可用的修正标签")
    if issues:
        raise store.ProjectValidationError(issues)

    clip_id = f"fix-{event_id}"
    if not _CLIP_ID.fullmatch(clip_id):
        raise store.ProjectValidationError([f"纠正片段名不合法：{clip_id}"])

    with _lock:
        return _apply(project_id, root, clip_id, requested, frames)


def _apply(project_id, root, clip_id, requested, frames):
    directory = store.project_dir(project_id, root) / "samples" / clip_id
    manifest_path = directory / "manifest.json"
    manifest = _read_manifest(manifest_path, clip_id)

    by_frame = {record["frameId"]: record for record in manifest["frames"]}
    added = updated = discarded = unchanged = 0

    for frame_id, label in requested.items():
        record = by_frame.get(frame_id)
        if label is None:
            if record is not None:
                _remove_file(directory / record.get("storedName", ""))
                manifest["frames"].remove(record)
                by_frame.pop(frame_id, None)
                discarded += 1
            continue

        if record is not None:
            if record.get("label") != label:
                record["label"] = label
                updated += 1
            else:
                unchanged += 1
            continue

        source = Path(frames[frame_id]["path"])
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise store.ProjectError(f"关键帧无法解码：{source.name}")

        stored_name = f"{frames[frame_id]['stage']}_{frame_id}.jpg"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / stored_name).write_bytes(source.read_bytes())
        record = {
            "fileName": stored_name,
            "storedName": stored_name,
            "imageId": f"{clip_id}#{frame_id}",
            "clipId": clip_id,
            "frameId": frame_id,
            "tMs": float(frames[frame_id].get("tMs", 0.0)),
            "label": label,
            "split": "train",
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
        }
        manifest["frames"].append(record)
        by_frame[frame_id] = record
        added += 1

    if manifest["frames"]:
        directory.mkdir(parents=True, exist_ok=True)
        manifest["frames"].sort(key=lambda item: item["frameId"])
        write_json(manifest_path, manifest)
    else:
        _remove_file(manifest_path)
        if directory.is_dir():
            try:
                directory.rmdir()
            except OSError:
                pass

    return {
        "eventId": clip_id[len("fix-"):],
        "clipId": clip_id,
        "added": added,
        "updated": updated,
        "discarded": discarded,
        "unchanged": unchanged,
        "total": len(manifest["frames"]),
    }


def _read_manifest(path, clip_id):
    if not path.is_file():
        return {"clipId": clip_id, "split": "train", "frames": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise store.ProjectError(f"纠正样本清单损坏：{exc}") from exc
    data.setdefault("clipId", clip_id)
    data.setdefault("split", "train")
    data.setdefault("frames", [])
    return data


def _remove_file(path):
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("删除纠正样本失败：%s", path)
