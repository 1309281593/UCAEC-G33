"""按片段汇总特征并构建训练/验证集。

同一片段的全部帧只进入一个 split，划分以 clip 为单位，避免相邻帧跨集合造成泄漏。
"""

from __future__ import annotations

import numpy as np

from backend import features, samples, store


def build_dataset(project_id, *, root=None, model_dir=None):
    """返回按类别顺序对齐的特征矩阵与统计。

    缺特征的帧记入 ``missingFeatures``，不参与矩阵；``counts`` 按 split 统计各类别样本数。
    """
    project = store.load_project(project_id, root=root)
    cache = features.cache_path(project_id, root=root, model_dir=model_dir)

    class_ids = [item["classId"] for item in project["categories"]]
    label_index = {class_id: index for index, class_id in enumerate(class_ids)}
    parts = {"train": {"x": [], "y": [], "ids": []}, "val": {"x": [], "y": [], "ids": []}}
    counts = {class_id: {"train": 0, "val": 0} for class_id in class_ids}
    missing, clips = [], []
    dim = None

    for clip in samples.list_clips(project_id, root=root):
        clip_id = clip["clipId"]
        splits = {frame.get("split") for frame in clip["frames"]}
        if len(splits) != 1 or not splits <= {"train", "val"}:
            raise store.ProjectValidationError(
                [f"片段 {clip_id} 的 split 不一致：{sorted(splits)}"]
            )
        split = splits.pop()
        clips.append({"clipId": clip_id, "split": split, "frameCount": len(clip["frames"])})

        for frame in clip["frames"]:
            label = frame.get("label")
            if label not in label_index:
                raise store.ProjectValidationError(
                    [f"片段 {clip_id} 的帧 {frame.get('frameId')} 引用了未知类别：{label}"]
                )

            vector = features.load_vector(cache / f"{frame['imageId']}.npy")
            if vector is None:
                missing.append({
                    "clipId": clip_id,
                    "imageId": frame.get("imageId"),
                    "fileName": frame.get("fileName"),
                })
                continue

            if dim is None:
                dim = vector.shape[0]
            elif vector.shape[0] != dim:
                raise store.ProjectError(f"特征维度不一致：{frame['imageId']}")

            parts[split]["x"].append(vector)
            parts[split]["y"].append(label_index[label])
            parts[split]["ids"].append(frame["imageId"])
            counts[label][split] += 1

    return {
        "classIds": class_ids,
        "labelIndex": label_index,
        "featureDim": dim,
        "train": _stack(parts["train"], dim),
        "val": _stack(parts["val"], dim),
        "missingFeatures": missing,
        "counts": counts,
        "emptyClasses": [
            class_id for class_id in class_ids
            if counts[class_id]["train"] + counts[class_id]["val"] == 0
        ],
        "clips": clips,
    }


def _stack(part, dim):
    if not part["x"]:
        return {
            "x": np.zeros((0, dim or 0), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int32),
            "imageIds": [],
        }
    return {
        "x": np.stack(part["x"]).astype(np.float32),
        "y": np.asarray(part["y"], dtype=np.int32),
        "imageIds": list(part["ids"]),
    }
