"""单帧推理：裁剪图 → 预处理 → 冻结骨干 → 分类头 → 概率。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from backend import features, store, versions


class InferenceEngine:
    """加载一个版本的骨干与分类头，串行执行单帧推理。"""

    def __init__(self, project_id, version_id, *, root=None, model_dir=None, backbone=None, head=None):
        metadata = versions.load_version(project_id, version_id, root=root)
        self.class_ids = list(metadata["classIds"])

        weights = store.project_dir(project_id, root) / "versions" / version_id / metadata["weightsFile"]
        if not weights.is_file():
            raise store.ProjectError(f"分类头文件缺失：{weights}")

        model_dir = Path(model_dir) if model_dir else features.DEFAULT_MODEL_DIR
        self._backbone = backbone if backbone is not None else features.Backbone(model_dir)
        if head is None:
            import keras

            head = keras.models.load_model(str(weights))
        self._head = head
        self._lock = threading.Lock()

    def predict(self, crop_bgr):
        started = time.perf_counter()
        batch = features.preprocess(crop_bgr)[None, ...].astype(np.float32)

        with self._lock:
            vector = np.asarray(self._backbone(batch), dtype=np.float32)
            if vector.ndim != 2 or vector.shape[0] != 1:
                raise store.ProjectError(f"骨干输出形状异常：{vector.shape}")
            probabilities = np.asarray(self._head.predict(vector, verbose=0), dtype=np.float32)
            if probabilities.ndim != 2 or probabilities.shape[0] != 1:
                raise store.ProjectError(f"分类头输出形状异常：{probabilities.shape}")
            probabilities = probabilities[0]

        if probabilities.size != len(self.class_ids):
            raise store.ProjectError("分类头输出类别数与版本记录不一致")
        if not np.isfinite(probabilities).all():
            raise store.ProjectError("分类头输出包含非有限值")

        top = int(np.argmax(probabilities))
        ordered = np.sort(probabilities)
        margin = float(ordered[-1] - ordered[-2]) if probabilities.size > 1 else float(ordered[-1])
        return {
            "classIds": list(self.class_ids),
            "probabilities": [float(value) for value in probabilities],
            "top1Index": top,
            "top1ClassId": self.class_ids[top],
            "score": float(probabilities[top]),
            "margin": margin,
            "latencyMs": round((time.perf_counter() - started) * 1000, 2),
        }

    def close(self):
        self._backbone = None
        self._head = None
