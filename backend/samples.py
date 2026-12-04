"""片段导入：解析标注清单，校验图片、标签、帧号与数据划分。

本模块只做校验与归一化，不落盘；写入项目目录由 import_clip 完成。
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from backend import store
from backend.jsonio import write_json

_REQUIRED = ("fileName", "clipId", "frameId", "tMs", "label", "split")
_SPLITS = {"train", "val"}
_CLIP_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def parse_manifest(manifest):
    """接受记录数组或 ``{"clipId": ..., "frames": [...]}``，返回 (clipId, records)。"""
    if isinstance(manifest, dict):
        declared = manifest.get("clipId")
        records = manifest.get("frames")
    elif isinstance(manifest, list):
        declared = None
        records = manifest
    else:
        raise store.ProjectValidationError(["manifest 必须是记录数组或包含 frames 的对象"])

    if not isinstance(records, list) or not records:
        raise store.ProjectValidationError(["manifest 中没有任何帧记录"])
    return declared, records


def validate_clip(project_id, images, manifest, *, root=None):
    """校验一个片段的图片组与清单，返回接收记录和无效记录。

    ``images`` 为图片路径序列（也接受单个路径），按文件名与清单的 ``fileName`` 对应。
    同一片段内帧号唯一；全部记录的 ``split`` 必须一致，否则整段拒绝。
    """
    project = store.load_project(project_id, root=root)
    declared_clip, records = parse_manifest(manifest)
    _ensure_clip_ids(declared_clip, records)
    image_index, ambiguous = _index_images(images)
    class_ids = {item["classId"] for item in project["categories"]}

    accepted, invalid = [], []
    seen_frames = set()
    seen_names = set()
    decoded = {}
    clip_id = declared_clip if isinstance(declared_clip, str) and declared_clip.strip() else None

    for position, record in enumerate(records):
        if not isinstance(record, dict):
            invalid.append(_invalid(position, None, None, "记录必须是对象"))
            continue

        normalized, reason = _normalize(record, class_ids)
        if reason:
            invalid.append(_invalid(position, record.get("fileName"), record.get("frameId"), reason))
            continue

        if clip_id is None:
            clip_id = normalized["clipId"]
        elif normalized["clipId"] != clip_id:
            invalid.append(_invalid(
                position, normalized["fileName"], normalized["frameId"],
                f"clipId 与本次导入的片段 {clip_id} 不一致",
            ))
            continue

        if normalized["fileName"] in ambiguous:
            invalid.append(_invalid(
                position, normalized["fileName"], normalized["frameId"], "图片文件名重复，无法确定使用哪一个",
            ))
            continue
        path = image_index.get(normalized["fileName"])
        if path is None:
            invalid.append(_invalid(
                position, normalized["fileName"], normalized["frameId"], "找不到对应的图片文件",
            ))
            continue

        size = decoded.get(normalized["fileName"])
        if size is None:
            size = _decode_size(path)
            decoded[normalized["fileName"]] = size
        if size is None:
            invalid.append(_invalid(
                position, normalized["fileName"], normalized["frameId"], "图片无法解码",
            ))
            continue

        if normalized["frameId"] in seen_frames:
            invalid.append(_invalid(
                position, normalized["fileName"], normalized["frameId"], "帧 ID 重复",
            ))
            continue
        seen_frames.add(normalized["frameId"])

        if normalized["fileName"] in seen_names:
            invalid.append(_invalid(
                position, normalized["fileName"], normalized["frameId"], "同一片段内图片文件名重复",
            ))
            continue
        seen_names.add(normalized["fileName"])

        normalized["path"] = str(path)
        normalized["width"], normalized["height"] = size
        normalized["imageId"] = f"{clip_id}#{normalized['frameId']}"
        accepted.append(normalized)

    splits = {item["split"] for item in accepted}
    if len(splits) > 1:
        raise store.ProjectValidationError([
            f"片段 {clip_id} 的 split 必须一致，实际为 {sorted(splits)}"
        ])

    return {
        "clipId": clip_id,
        "split": splits.pop() if splits else None,
        "accepted": accepted,
        "acceptedCount": len(accepted),
        "invalid": invalid,
    }


def import_clip(project_id, images, manifest, *, root=None):
    """校验后把图片与清单写入 ``samples/<clipId>/``，重复帧返回已有记录。

    同一片段内以 ``imageId`` 去重；已存在且文件完整的帧不再复制，拷贝或解码失败的单条记录
    记入 ``invalid`` 并继续处理其余记录。
    """
    report = validate_clip(project_id, images, manifest, root=root)
    clip_id = report["clipId"]
    result = {
        "clipId": clip_id,
        "split": report["split"],
        "accepted": [],
        "acceptedCount": 0,
        "existing": [],
        "existingCount": 0,
        "invalid": list(report["invalid"]),
    }
    if not report["accepted"]:
        return result

    directory = store.project_dir(project_id, root) / "samples" / clip_id
    frames = _load_frames(directory / "manifest.json")
    existing_frames = list(frames.values())
    if existing_frames:
        old_split = existing_frames[0].get("split")
        if old_split and report["split"] and old_split != report["split"]:
            raise store.ProjectValidationError([
                f"片段 {clip_id} 已按 {old_split} 导入，不能混入 {report['split']}"
            ])

    used_names = {frame.get("storedName") or frame.get("fileName") for frame in existing_frames}
    existing, new_frames = [], []

    for record in report["accepted"]:
        previous = frames.get(record["imageId"])
        stored = None
        if previous is not None:
            stored = previous.get("storedName") or previous.get("fileName")
            if stored and (directory / stored).is_file():
                existing.append(previous)
                continue

        name = stored or _unique_name(record["fileName"], record["frameId"], used_names)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(record["path"], directory / name)
        except OSError as exc:
            result["invalid"].append({
                "index": None,
                "fileName": record["fileName"],
                "frameId": record["frameId"],
                "reason": f"复制失败：{exc}",
            })
            continue

        used_names.add(name)
        frame = {
            "fileName": record["fileName"],
            "storedName": name,
            "imageId": record["imageId"],
            "clipId": record["clipId"],
            "frameId": record["frameId"],
            "tMs": record["tMs"],
            "label": record["label"],
            "split": record["split"],
            "width": record["width"],
            "height": record["height"],
        }
        frames[frame["imageId"]] = frame
        new_frames.append(frame)

    if new_frames:
        write_json(directory / "manifest.json", {
            "clipId": clip_id,
            "split": report["split"],
            "frames": list(frames.values()),
        })

    result["accepted"] = new_frames
    result["acceptedCount"] = len(new_frames)
    result["existing"] = existing
    result["existingCount"] = len(existing)
    return result


def load_clip_frames(project_id, clip_id, *, root=None):
    """读取已落盘片段的帧记录（按导入顺序）。"""
    if not isinstance(clip_id, str) or not _CLIP_ID.fullmatch(clip_id):
        raise store.ProjectValidationError([f"clipId 不合法：{clip_id!r}"])
    directory = store.project_dir(project_id, root) / "samples" / clip_id
    if not directory.is_dir():
        raise store.ProjectError(f"片段不存在：{clip_id}")
    return list(_load_frames(directory / "manifest.json").values())


def list_clips(project_id, *, root=None):
    """列出项目内所有已落盘片段及其帧记录（按目录名排序）。"""
    base = store.project_dir(project_id, root) / "samples"
    if not base.is_dir():
        return []

    clips = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir() or not _CLIP_ID.fullmatch(entry.name):
            continue
        frames = list(_load_frames(entry / "manifest.json").values())
        if frames:
            clips.append({"clipId": entry.name, "frames": frames})
    return clips


def _load_frames(path):
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise store.ProjectValidationError([f"样本清单损坏：{exc}"]) from exc
    frames = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(frames, list) or any(
        not isinstance(frame, dict) or not frame.get("imageId") for frame in frames
    ):
        raise store.ProjectValidationError([f"样本清单格式不正确：{path}"])
    return {frame["imageId"]: frame for frame in frames}


def _unique_name(file_name, frame_id, used_names):
    if file_name not in used_names:
        return file_name
    stem, suffix = os.path.splitext(file_name)
    candidate = f"{stem}__{frame_id}{suffix}"
    counter = 2
    while candidate in used_names:
        candidate = f"{stem}__{frame_id}_{counter}{suffix}"
        counter += 1
    return candidate


def _ensure_clip_ids(declared, records):
    """clipId 会作为目录名，非法值直接拒绝整段导入。"""
    candidates = [] if declared is None else [declared]
    for record in records:
        if isinstance(record, dict) and "clipId" in record:
            candidates.append(record["clipId"])
    for value in candidates:
        if not isinstance(value, str) or not _CLIP_ID.fullmatch(value):
            raise store.ProjectValidationError([
                f"clipId 不合法：{value!r}，只能包含字母、数字、下划线和连字符"
            ])


def _normalize(record, class_ids):
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        return None, f"缺少字段：{', '.join(missing)}"

    file_name = record["fileName"]
    if not isinstance(file_name, str) or not file_name.strip():
        return None, "fileName 必须是非空字符串"
    if os.path.basename(file_name) != file_name or file_name in {".", ".."}:
        return None, "fileName 只能是文件名，不能包含路径"

    clip = record["clipId"]
    if not isinstance(clip, str) or not clip.strip():
        return None, "clipId 必须是非空字符串"
    if not _CLIP_ID.fullmatch(clip):
        return None, "clipId 只能包含字母、数字、下划线和连字符"

    frame = record["frameId"]
    if not _is_int(frame) or frame < 0:
        return None, "frameId 必须是非负整数"

    t_ms = record["tMs"]
    if not _is_number(t_ms) or t_ms < 0:
        return None, "tMs 必须是非负数"

    label = record["label"]
    if label not in class_ids:
        return None, f"标签不属于本项目：{label}"

    split = record["split"]
    if split not in _SPLITS:
        return None, "split 必须是 train 或 val"

    return {
        "fileName": file_name,
        "clipId": clip,
        "frameId": frame,
        "tMs": t_ms,
        "label": label,
        "split": split,
    }, None


def _index_images(images):
    if isinstance(images, (str, os.PathLike)):
        images = [images]
    try:
        paths = [Path(item) for item in images]
    except TypeError as exc:
        raise store.ProjectValidationError(["images 必须是图片路径序列"]) from exc

    index, ambiguous = {}, set()
    for path in paths:
        if path.name in index:
            ambiguous.add(path.name)
        index[path.name] = path
    return index, ambiguous


def _decode_size(path):
    if not path.is_file():
        return None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error):
        return None
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    height, width = image.shape[:2]
    return (width, height) if width and height else None


def _invalid(index, file_name, frame_id, reason):
    return {"index": index, "fileName": file_name, "frameId": frame_id, "reason": reason}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)
