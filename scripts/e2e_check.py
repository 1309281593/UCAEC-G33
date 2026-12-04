"""端到端集成检查：合成图片 → 真实骨干训练 → 启用 → 会话触发 → 纠正 → 验收导出。

不依赖摄像头和外部图片；用于验证各模块串联后的完整链路。
运行：
    .venv\\Scripts\\python.exe scripts\\e2e_check.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from backend import config, corrections, features, report, samples, store, training, versions
from backend.events import EventStore
from backend.launcher import Launcher
from backend.sessions import SessionService

MODEL_DIR = features.DEFAULT_MODEL_DIR
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

_state = {"failed": 0}


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"：{detail}" if detail else ""))
    if not condition:
        _state["failed"] += 1
    return condition


def make_image(kind, seed):
    rs = np.random.RandomState(seed)
    image = np.full((224, 224, 3), 200, dtype=np.uint8)
    if kind == "ok":
        cv2.circle(image, (112, 112), 70, (40, 40, 40), -1)
        cv2.circle(image, (112, 112), 35, (200, 200, 200), -1)
    else:
        noise = rs.randint(-3, 4, image.shape)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image


def save_jpeg(path, image):
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError(f"JPEG 编码失败：{path.name}")
    path.write_bytes(buffer.tobytes())


def import_clip(root, pid, workdir, clip_id, split, kinds, start_frame):
    paths, manifest = [], []
    for index, kind in enumerate(kinds):
        frame_id = start_frame + index
        name = f"{clip_id}-{frame_id}.jpg"
        path = workdir / name
        save_jpeg(path, make_image(kind, hash((clip_id, frame_id)) & 0xFFFF))
        paths.append(path)
        manifest.append({
            "fileName": name,
            "clipId": clip_id,
            "frameId": frame_id,
            "tMs": frame_id * 100,
            "label": "cls_0002" if kind == "ok" else "cls_0001",
            "split": split,
        })
    return samples.import_clip(pid, paths, manifest, root=root)


def feed(service, session_id, image, start_frame, count=3):
    results = []
    for offset in range(count):
        frame_id = start_frame + offset
        results.append(service.submit_frame(session_id, frame_id, frame_id * 100, image))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="端到端集成检查")
    parser.add_argument("--keep", action="store_true", help="保留临时项目目录")
    args = parser.parse_args(argv)

    temp = Path(tempfile.mkdtemp(prefix="ucaec-e2e-"))
    root = temp / "projects"
    workdir = temp / "images"
    workdir.mkdir()

    try:
        print("[1/7] 创建项目与绑定")
        project = store.create_project({"name": "端到端检查"}, root=root)
        pid = project["projectId"]
        config.add_class(pid, "OK", root=root)
        exe = temp / "demo.exe"
        exe.write_bytes(b"MZ")
        config.save_action(pid, {"name": "示例1", "exePath": str(exe)}, root=root)
        config.save_rule(
            pid, {"type": "pose", "classId": "cls_0002", "actionId": "act_0001"}, root=root,
        )

        print("[2/7] 导入合成示教片段")
        train = import_clip(
            root, pid, workdir, "clip-train", "train",
            ["idle"] * 20 + ["ok"] * 20, start_frame=0,
        )
        val = import_clip(
            root, pid, workdir, "clip-val", "val",
            ["idle"] * 6 + ["ok"] * 6, start_frame=0,
        )
        check("训练片段全部接收", train["acceptedCount"] == 40, str(train["acceptedCount"]))
        check("验证片段全部接收", val["acceptedCount"] == 12, str(val["acceptedCount"]))

        for clip_id in ("clip-train", "clip-val"):
            extracted = features.extract_clip(pid, clip_id, root=root, model_dir=MODEL_DIR)
            check(
                f"{clip_id} 特征提取",
                len(extracted["failed"]) == 0 and extracted["featureDim"] == 1024,
                f"failed={len(extracted['failed'])} dim={extracted['featureDim']}",
            )

        print("[3/7] 训练分类头（真实骨干与 Keras）")
        started = time.perf_counter()
        trained = training.train_head(pid, root=root, model_dir=MODEL_DIR, epochs=30, seed=0)
        train_seconds = time.perf_counter() - started
        metrics = trained["metrics"]
        print(f"      版本 {trained['versionId']}，验证准确率 {metrics['valAccuracy']}，"
              f"耗时 {train_seconds:.1f} s")

        print("[4/7] 启用版本（真实自检）")
        versions.activate_version(pid, trained["versionId"], root=root, model_dir=MODEL_DIR)
        status = config.get_status(pid, root=root)
        check("模型就绪", status["model"]["ready"], str(status["model"].get("reason")))
        check("验证准确率达标", metrics["valAccuracy"] >= 0.9, str(metrics["valAccuracy"]))

        print("[5/7] 会话与现实规则链路")
        def no_launch(*_args, **_kwargs):
            raise AssertionError("预览模式不应启动程序")

        service = SessionService(root=root, launcher=Launcher(popen=no_launch))
        session_id = service.start_session(pid, "replay", "preview")
        ok_image = make_image("ok", 7)
        idle_image = make_image("idle", 8)

        first = feed(service, session_id, ok_image, start_frame=1)
        check("稳定命中 OK", first[-1]["stableClassId"] == "cls_0002",
              str(first[-1]["stableClassId"]))
        events = [item for result in first for item in result["events"]]
        check("首次触发一条事件", len(events) == 1, str(len(events)))
        check("事件为预览", bool(events) and events[0]["launch"]["result"] == "PREVIEW")

        back_idle = feed(service, session_id, idle_image, start_frame=4)
        check("稳定回到空闲", back_idle[-1]["stableClassId"] == "cls_0001",
              str(back_idle[-1]["stableClassId"]))

        second = feed(service, session_id, ok_image, start_frame=7)
        more = [item for result in second for item in result["events"]]
        check("空闲后再次触发", len(more) == 1, str(len(more)))

        performance = service.get_performance(session_id)
        check("性能指标有数据", performance["count"] == 9, str(performance["count"]))
        service.stop_session(session_id)
        service.stop_session(session_id)

        print("[6/7] 事件回看与纠正")
        event = EventStore().get_event(pid, events[0]["eventId"], root=root)
        check("关键帧可回看", event["available"] and len(event["keyframes"]) >= 2,
              str(len(event["keyframes"])))
        summary = corrections.correct_frames(
            pid, event["eventId"], {event["frameId"]: "cls_0002"}, root=root,
        )
        check("纠正样本入库", summary["added"] == 1, str(summary["added"]))

        print("[7/7] 验收记录导出")
        exported = report.export_acceptance(pid, root=root, results_dir=RESULTS_DIR,
                                            performance=performance)
        check("报告已生成", Path(exported["reportPath"]).is_file(), exported["reportPath"])
        check("事件 CSV 已归档", Path(exported["eventsPath"]).is_file())
    finally:
        if args.keep:
            print(f"临时目录保留在：{temp}")
        else:
            shutil.rmtree(temp, ignore_errors=True)

    if _state["failed"]:
        print(f"\n端到端检查失败：{_state['failed']} 项未通过")
        return 1
    print("\n端到端检查全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
