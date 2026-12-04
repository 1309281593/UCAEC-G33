"""冻结骨干的特征提取与磁盘缓存。

缓存路径：``projects/<projectId>/features/<预处理版本>/<骨干摘要>/<imageId>.npy``，
键由图像 ID、预处理版本和骨干权重摘要共同决定；换模型或改预处理即自动失效。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from backend import samples, store

PREPROCESS_VERSION = "v1"
IMAGE_SIZE = 224
BATCH_SIZE = 16
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "mobilenetv3-small"

_BACKBONES = {}


def extract_clip(project_id, clip_id, *, root=None, model_dir=None, extractor=None):
    """为片段内每帧提取特征并写缓存，返回统计。

    ``extractor`` 需接受 ``(N, 224, 224, 3) float32`` 并返回 ``(N, D)``，默认使用本地 SavedModel。
    已缓存的帧跳过；单帧读取失败记入 ``failed`` 并继续。
    """
    frames = samples.load_clip_frames(project_id, clip_id, root=root)
    result = {
        "clipId": clip_id,
        "total": len(frames),
        "cached": 0,
        "computed": 0,
        "failed": [],
        "featureDim": None,
    }
    if not frames:
        return result

    model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    cache = cache_path(project_id, root=root, model_dir=model_dir)
    clip_dir = store.project_dir(project_id, root) / "samples" / clip_id

    pending = []
    for frame in frames:
        vector = load_vector(cache / f"{frame['imageId']}.npy")
        if vector is not None:
            result["cached"] += 1
            result["featureDim"] = vector.shape[0]
            continue

        image = _read_image(clip_dir / str(frame.get("storedName", "")))
        if image is None:
            result["failed"].append({
                "imageId": frame.get("imageId"),
                "fileName": frame.get("fileName"),
                "reason": "图片缺失或无法解码",
            })
            continue
        pending.append((frame, preprocess(image)))

    if pending:
        cache.mkdir(parents=True, exist_ok=True)
        run = extractor if extractor is not None else _get_backbone(model_dir)
        for start in range(0, len(pending), BATCH_SIZE):
            batch = pending[start:start + BATCH_SIZE]
            matrix = np.stack([item[1] for item in batch]).astype(np.float32)
            vectors = np.asarray(run(matrix), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                raise store.ProjectError(f"特征提取返回形状异常：{vectors.shape}")

            result["featureDim"] = vectors.shape[1]
            for (frame, _), vector in zip(batch, vectors):
                _save_vector(cache / f"{frame['imageId']}.npy", vector)
                result["computed"] += 1

    return result


def preprocess(bgr):
    """BGR uint8 → RGB float32 [0,1]，缩放到 224×224。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def backbone_digest(saved_model_pb):
    path = Path(saved_model_pb)
    if not path.is_file():
        raise store.ProjectError(f"缺少骨干模型文件：{path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def cache_path(project_id, *, root=None, model_dir=None):
    """返回当前预处理版本与骨干摘要对应的缓存目录（可能尚不存在）。"""
    model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    digest = backbone_digest(model_dir / "saved_model.pb")
    return store.project_dir(project_id, root) / "features" / PREPROCESS_VERSION / digest


def load_vector(path):
    """读取单个缓存向量；文件缺失或损坏返回 None。"""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        vector = np.load(path)
    except (OSError, ValueError):
        return None
    if vector.ndim != 1 or vector.size == 0:
        return None
    return vector.astype(np.float32, copy=False)


class Backbone:
    """本地 SavedModel 包装：批量输入 ``[0,1]`` RGB，输出特征向量。"""

    def __init__(self, model_dir):
        import tensorflow as tf

        self._tf = tf
        loaded = tf.saved_model.load(str(model_dir))
        self._signature = loaded.signatures["serve"]

    def __call__(self, batch):
        output = self._signature(images=self._tf.constant(batch, dtype=self._tf.float32))
        if isinstance(output, dict):
            tensor = output.get("output_0")
            if tensor is None:
                tensor = next(iter(output.values()))
            output = tensor
        return output.numpy()


def _get_backbone(model_dir):
    key = str(Path(model_dir).resolve())
    if key not in _BACKBONES:
        _BACKBONES[key] = Backbone(Path(model_dir))
    return _BACKBONES[key]


def _read_image(path):
    if not path.is_file():
        return None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error):
        return None
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    return image


def _save_vector(path, vector):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            np.save(handle, np.asarray(vector, dtype=np.float32))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
