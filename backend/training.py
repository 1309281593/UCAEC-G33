"""在冻结特征上训练 Dense(K, softmax) 分类头，并保存候选版本。

候选版本只写入 ``versions/<versionId>/``，不自动启用；启用由 activate_version 完成。
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from backend import dataset, features, store
from backend.jsonio import write_json

LEARNING_RATE = 0.001
BATCH_SIZE = 16
MAX_EPOCHS = 30


def train_head(project_id, *, root=None, model_dir=None, epochs=MAX_EPOCHS, seed=None, trainer=None, progress=None,
               allow_unvalidated=False):
    """训练分类头并返回 ``{versionId, classIds, metrics, weightsPath}``。

    ``trainer`` 需接受 ``(x, y, val_x, val_y, class_count, epochs, seed=..., progress=...)``，
    返回包含 ``model / valLoss / valAccuracy / bestEpoch / epochsRun`` 的字典；默认使用 Keras。
    ``progress`` 会在每轮结束后以 ``(epoch, total, {"valLoss": ..., "valAccuracy": ...})`` 调用。
    """
    data = dataset.build_dataset(project_id, root=root, model_dir=model_dir)
    _check_dataset(data, allow_unvalidated=allow_unvalidated)
    validated = bool(len(data["val"]["y"]))

    model_dir = Path(model_dir) if model_dir else features.DEFAULT_MODEL_DIR
    digest = features.backbone_digest(model_dir / "saved_model.pb")

    project = store.load_project(project_id, root=root)
    version_id = _allocate_version(project)
    store.save_project(project, root=root)

    run = trainer if trainer is not None else _keras_trainer
    extra = {} if progress is None else {"progress": progress}
    started = time.perf_counter()
    outcome = run(
        data["train"]["x"], data["train"]["y"],
        data["val"]["x"], data["val"]["y"],
        len(data["classIds"]), epochs, seed=seed, **extra,
    )
    elapsed = time.perf_counter() - started

    directory = store.project_dir(project_id, root) / "versions" / version_id
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise store.ProjectError(f"版本目录已存在：{version_id}") from exc

    weights = directory / "head.keras"
    outcome["model"].save(str(weights))

    metrics = {
        "valLoss": float(outcome["valLoss"]) if validated else None,
        "valAccuracy": float(outcome["valAccuracy"]) if validated else None,
        "bestEpoch": int(outcome["bestEpoch"]),
        "epochsRun": int(outcome["epochsRun"]),
        "trainSamples": int(len(data["train"]["y"])),
        "valSamples": int(len(data["val"]["y"])),
        "trainSeconds": round(elapsed, 3),
    }
    write_json(directory / "version.json", {
        "versionId": version_id,
        "createdAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "classIds": data["classIds"],
        "featureDim": int(data["featureDim"]),
        "backbone": {
            "name": "mobilenet_v3_small_100_224",
            "digest": digest,
            "preprocessVersion": features.PREPROCESS_VERSION,
            "inputSize": features.IMAGE_SIZE,
        },
        "weightsFile": weights.name,
        "metrics": metrics,
    })
    return {
        "versionId": version_id,
        "classIds": data["classIds"],
        "metrics": metrics,
        "weightsPath": str(weights),
    }


def _check_dataset(data, *, allow_unvalidated=False):
    issues = []
    if data["featureDim"] is None:
        issues.append("没有可用特征，请先导入样本并完成特征提取")
    if len(data["classIds"]) < 2:
        issues.append("至少需要两个类别（含空闲类）才能训练")
    if data["missingFeatures"]:
        issues.append(f"{len(data['missingFeatures'])} 帧缺少特征缓存，请重新提取")
    if len(data["train"]["y"]) == 0:
        issues.append("训练集为空")
    if not allow_unvalidated and len(data["val"]["y"]) == 0:
        issues.append("验证集为空，至少需要一个验证片段")
    missing_train = [
        class_id for class_id in data["classIds"]
        if data["counts"][class_id]["train"] == 0
    ]
    if missing_train:
        issues.append(f"以下类别缺少训练样本：{missing_train}")
    if issues:
        raise store.ProjectValidationError(issues)


def _allocate_version(project):
    sequence = project["counters"]["version"]
    project["counters"]["version"] = sequence + 1
    return f"ver_{sequence:04d}"


def _keras_trainer(x, y, val_x, val_y, class_count, epochs, seed=None, progress=None):
    import keras

    if seed is not None:
        keras.utils.set_random_seed(seed)

    model = keras.Sequential([
        keras.Input(shape=(x.shape[1],), name="features"),
        keras.layers.Dense(class_count, activation="softmax", name="logits"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class BestWeights(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.loss = None
            self.epoch = None
            self.weights = None

        def on_epoch_end(self, epoch, logs=None):
            loss = (logs or {}).get("val_loss")
            if loss is not None and (self.loss is None or loss < self.loss):
                self.loss = float(loss)
                self.epoch = epoch + 1
                self.weights = self.model.get_weights()

    class Reporter(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if progress is None:
                return
            logs = logs or {}
            progress(epoch + 1, epochs, {
                "valLoss": _float_or_none(logs.get("val_loss")),
                "valAccuracy": _float_or_none(logs.get("val_accuracy")),
            })

    best = BestWeights()
    history = model.fit(
        x, y,
        validation_data=(val_x, val_y) if len(val_y) else None,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=0,
        shuffle=True,
        callbacks=[best, Reporter()],
    )
    if best.weights is not None:
        model.set_weights(best.weights)

    loss, accuracy = model.evaluate(val_x, val_y, verbose=0) if len(val_y) else (None, None)
    run_epochs = len(history.history.get("loss", []))
    return {
        "model": model,
        "valLoss": _float_or_none(loss),
        "valAccuracy": _float_or_none(accuracy),
        "bestEpoch": best.epoch or run_epochs,
        "epochsRun": run_epochs,
    }


def _float_or_none(value):
    return None if value is None else float(value)
