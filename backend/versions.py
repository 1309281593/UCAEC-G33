"""模型版本的枚举、自检与启用。

启用前核对类别顺序、骨干摘要、预处理版本，并通过固定测试图重放确认骨干与分类头输出；
回退与首次启用走同一套检查。
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

import numpy as np

from backend import features, store

logger = logging.getLogger(__name__)

# 版本落盘和最后一次实控检查共用临界区，耗时的模型加载在锁外完成。
ACTIVATION_LOCK = threading.RLock()

_VERSION_ID = re.compile(r"^ver_\d{4}$")


def list_versions(project_id, *, root=None):
    project = store.load_project(project_id, root=root)
    base = store.project_dir(project_id, root) / "versions"
    if not base.is_dir():
        return []

    items = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir() or not _VERSION_ID.fullmatch(entry.name):
            continue
        try:
            metadata = _read_metadata(entry)
        except store.ProjectValidationError as exc:
            logger.warning("跳过版本 %s：%s", entry.name, exc)
            continue
        items.append({
            "versionId": metadata["versionId"],
            "createdAt": metadata.get("createdAt"),
            "classIds": metadata.get("classIds"),
            "metrics": metadata.get("metrics"),
            "active": metadata["versionId"] == project["activeVersion"],
        })
    return items


def activate_version(project_id, version_id, *, root=None, model_dir=None, selfcheck=None):
    """自检通过后切换 ``activeVersion``，返回版本摘要。"""
    project = store.load_project(project_id, root=root)
    if not isinstance(version_id, str) or not _VERSION_ID.fullmatch(version_id):
        raise store.ProjectValidationError([f"版本 ID 不合法：{version_id!r}"])

    directory = store.project_dir(project_id, root) / "versions" / version_id
    if not directory.is_dir():
        raise store.ProjectValidationError([f"版本不存在：{version_id}"])

    metadata = _read_metadata(directory)
    issues = _check_metadata(project, metadata, directory, model_dir)
    if issues:
        raise store.ProjectValidationError(issues)

    weights = directory / metadata["weightsFile"]
    checker = selfcheck if selfcheck is not None else _savedmodel_selfcheck
    try:
        report = checker(metadata, weights, model_dir)
    except store.ProjectError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise store.ProjectValidationError([f"加载自检失败：{exc}"]) from exc

    issues = []
    if report.get("featureDim") != metadata["featureDim"]:
        issues.append(
            f"自检特征维度 {report.get('featureDim')} 与版本记录 {metadata['featureDim']} 不一致"
        )
    classes = report.get("classes", len(metadata["classIds"]))
    if classes != len(metadata["classIds"]):
        issues.append(
            f"分类头输出 {classes} 类与记录 {len(metadata['classIds'])} 类不一致"
        )
    if issues:
        raise store.ProjectValidationError(issues)

    with ACTIVATION_LOCK:
        project = store.load_project(project_id, root=root)
        issues = _check_metadata(project, metadata, directory, model_dir)
        if issues:
            raise store.ProjectValidationError(issues)
        project["activeVersion"] = version_id
        store.save_project(project, root=root)
    return {
        "versionId": version_id,
        "classIds": metadata["classIds"],
        "metrics": metadata.get("metrics"),
        "featureDim": metadata["featureDim"],
    }


def check_preview(project, version_id, *, root=None, model_dir=None):
    """复测只读候选权重，校验文件与类别映射，不写入 activeVersion。"""
    metadata = load_version(project["projectId"], version_id, root=root)
    directory = store.project_dir(project["projectId"], root) / "versions" / version_id
    issues = _check_metadata(project, metadata, directory, model_dir)
    if issues:
        raise store.ProjectValidationError(issues)


def load_version(project_id, version_id, *, root=None):
    """读取指定版本的元数据（调用方负责已通过启用自检）。"""
    if not isinstance(version_id, str) or not _VERSION_ID.fullmatch(version_id):
        raise store.ProjectValidationError([f"版本 ID 不合法：{version_id!r}"])
    directory = store.project_dir(project_id, root) / "versions" / version_id
    if not directory.is_dir():
        raise store.ProjectValidationError([f"版本不存在：{version_id}"])
    return _read_metadata(directory)


def _read_metadata(directory):
    path = directory / "version.json"
    if not path.is_file():
        raise store.ProjectValidationError([f"版本缺少 version.json：{directory.name}"])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise store.ProjectValidationError([f"version.json 损坏：{exc}"]) from exc

    required = ("versionId", "classIds", "featureDim", "backbone", "weightsFile")
    if not isinstance(data, dict) or any(key not in data for key in required):
        raise store.ProjectValidationError([f"version.json 字段不完整：{directory.name}"])
    if data["versionId"] != directory.name:
        raise store.ProjectValidationError([f"version.json 与目录名不一致：{directory.name}"])
    return data


def _check_metadata(project, metadata, directory, model_dir):
    issues = []
    class_ids = [item["classId"] for item in project["categories"]]
    if metadata.get("classIds") != class_ids:
        issues.append("版本类别与当前项目不一致，请重新训练")

    model_dir = Path(model_dir) if model_dir else features.DEFAULT_MODEL_DIR
    try:
        digest = features.backbone_digest(model_dir / "saved_model.pb")
    except store.ProjectError as exc:
        issues.append(str(exc))
        digest = None
    backbone = metadata.get("backbone") or {}
    if digest is not None and backbone.get("digest") != digest:
        issues.append("骨干权重摘要与版本记录不一致")
    if backbone.get("preprocessVersion") != features.PREPROCESS_VERSION:
        issues.append("预处理版本与当前后端不一致")

    weights = directory / str(metadata.get("weightsFile") or "")
    if not weights.is_file():
        issues.append("分类头文件缺失")
    return issues


def _savedmodel_selfcheck(metadata, weights_path, model_dir):
    """固定测试图重放：骨干输出有限、分类头输出维度正确且概率和为 1。"""
    import keras

    model_dir = Path(model_dir) if model_dir else features.DEFAULT_MODEL_DIR
    backbone = features.Backbone(model_dir)
    size = features.IMAGE_SIZE
    test = np.linspace(0.0, 1.0, size * size * 3, dtype=np.float32).reshape(1, size, size, 3)
    vector = np.asarray(backbone(test), dtype=np.float32)
    if vector.ndim != 2 or vector.shape[0] != 1:
        raise store.ProjectError(f"骨干输出形状异常：{vector.shape}")
    if not np.isfinite(vector).all():
        raise store.ProjectError("骨干输出包含非有限值")

    head = keras.models.load_model(str(weights_path))
    probabilities = np.asarray(head.predict(vector, verbose=0), dtype=np.float32)
    expected = len(metadata["classIds"])
    if probabilities.shape != (1, expected):
        raise store.ProjectError(f"分类头输出形状异常：{probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise store.ProjectError("分类头输出包含非有限值")
    total = float(probabilities.sum())
    if abs(total - 1.0) > 1e-3:
        raise store.ProjectError(f"分类头输出概率和异常：{total:.4f}")
    return {"featureDim": int(vector.shape[1]), "classes": int(probabilities.shape[1])}
