"""丙侧端到端检查：界面集成层 + 真实 MobileNetV3 骨干与 Keras 分类头。

走完整链路：新建项目 → 添加类别/动作/规则 → 导入示教样本 → 后台训练 → 启用版本 →
录像帧源 + 预览会话 → 命中动作 → 事件回标 → 验收记录导出 → 再训练、复测与回退。全程只通过
``frontend.service.DesktopService``（界面用的同一个集成层），不直接调后端内部函数。

运行（仓库根目录）::

    python scripts\\ui_e2e_check.py            # 默认用 models/mobilenetv3-small 与临时目录
    python scripts\\ui_e2e_check.py --keep     # 保留临时项目便于手动检查

需要 TensorFlow 与 Keras（见 backend/requirements.txt）。无摄像头即可运行。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication

from frontend.paths import models_dir
from frontend.service import DesktopService

FAILED = {"count": 0}


def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"：{detail}" if detail else ""))
    if not condition:
        FAILED["count"] += 1
    return condition


def make_image(kind: str, seed: int):
    """与乙的 e2e_check 同构的合成画面：idle 为带噪灰底，ok 为同心圆手势替代。"""
    rs = np.random.RandomState(seed)
    image = np.full((224, 224, 3), 200, dtype=np.uint8)
    if kind == "ok":
        cv2.circle(image, (112, 112), 70, (40, 40, 40), -1)
        cv2.circle(image, (112, 112), 35, (200, 200, 200), -1)
    else:
        noise = rs.randint(-3, 4, image.shape)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image


def save_jpeg(path: Path, image) -> None:
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError(f"JPEG 编码失败：{path.name}")
    path.write_bytes(buffer.tobytes())


def build_clip(workdir: Path, clip_id: str, split: str, kinds, idle_id: str, ok_id: str):
    """生成一组图片与清单（字段与后端 samples.import_clip 的约定一致）。"""
    images, rows = [], []
    for index, kind in enumerate(kinds):
        name = f"{clip_id}-{index:04d}.jpg"
        path = workdir / name
        save_jpeg(path, make_image(kind, hash((clip_id, index)) & 0xFFFF))
        images.append(path)
        rows.append({
            "fileName": name,
            "clipId": clip_id,
            "frameId": index,
            "tMs": index * 100.0,
            "label": ok_id if kind == "ok" else idle_id,
            "split": split,
        })
    return images, rows


def write_video(path: Path, script, fps: int = 10, size=(320, 240)) -> Path:
    """按 ``script``（"idle"/"ok" 序列）生成回放录像，画面缩放自合成图。"""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), size)
    if not writer.isOpened():
        raise OSError("测试录像创建失败")
    try:
        for index, kind in enumerate(script):
            frame = cv2.resize(make_image(kind, index), size)
            writer.write(frame)
    finally:
        writer.release()
    return path


class Pump:
    """在没有窗口的脚本里驱动 Qt 事件循环。"""

    def __init__(self, app: QCoreApplication):
        self.app = app

    def until(self, predicate, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.02)
        self.app.processEvents()
        return bool(predicate())

    def for_seconds(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.02)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="丙侧端到端检查（真实模型）")
    parser.add_argument("--model-dir", type=Path, default=models_dir())
    parser.add_argument("--keep", action="store_true", help="保留临时目录")
    args = parser.parse_args(argv)

    temp = Path(tempfile.mkdtemp(prefix="ucaec-ui-e2e-"))
    root = temp / "projects"
    workdir = temp / "images"
    workdir.mkdir(parents=True)
    app = QCoreApplication.instance() or QCoreApplication([])
    pump = Pump(app)
    events, errors, notices, versions = [], [], [], []
    exported = []

    service = DesktopService(root, args.model_dir)
    service.eventRaised.connect(events.append)
    service.error.connect(errors.append)
    service.sessionFailed.connect(errors.append)
    service.notice.connect(notices.append)
    service.versionsChanged.connect(versions.append)
    service.reportExported.connect(exported.append)

    try:
        print("[1/8] 新建项目与绑定")
        project = service.create_project("端到端检查", [0.0, 0.0, 1.0, 1.0])
        if not check("项目创建", project is not None):
            return 1
        pid = project["projectId"]
        idle_id = project["categories"][0]["classId"]
        ok = service.add_class("OK")
        if not check("新增类别", ok is not None):
            return 1
        exe = temp / "示例1.exe"
        exe.write_bytes(b"MZ")
        service.save_action({"name": "示例1", "exePath": str(exe)})
        action = (service.project or {}).get("actions", [{}])[0]
        service.save_rule({"type": "pose", "classId": ok["classId"],
                           "actionId": action.get("actionId")})
        project = service.project or {}
        check("规则已保存", len(project.get("rules", [])) == 1,
              str(project.get("rules")))

        print("[2/8] 导入示教样本（模拟「选段并绑定标签」的产物）")
        train_images, train_rows = build_clip(workdir, "clip-train", "train",
                                              ["idle"] * 20 + ["ok"] * 20, idle_id,
                                              ok["classId"])
        val_images, val_rows = build_clip(workdir, "clip-val", "val",
                                          ["idle"] * 6 + ["ok"] * 6, idle_id, ok["classId"])
        first = service.bridge.import_clip(pid, train_images, train_rows)
        second = service.bridge.import_clip(pid, val_images, val_rows)
        check("训练片段导入", first["acceptedCount"] == 40, str(first["acceptedCount"]))
        check("验证片段导入", second["acceptedCount"] == 12, str(second["acceptedCount"]))
        summary = service.sample_summary()
        check("样本汇总", summary["clips"] == 2 and summary["frames"] == 52, str(summary))

        print("[3/8] 后台训练（真实骨干 + Keras 分类头）")
        started = time.perf_counter()
        task_id = service.start_training()
        if not check("提交训练任务", bool(task_id), str(task_id)):
            return 1
        task = service.bridge.wait_training(task_id, timeout=900)
        training_seconds = time.perf_counter() - started
        # wait_training 只等待后台线程，需要再分发 Qt 完成信号才能启用版本。
        if not check("训练完成", task["status"] == "finished" and
                     pump.until(lambda: not service.training, 5), task.get("reason") or ""):
            return 1
        result = task.get("result") or {}
        metrics = result.get("metrics") or {}
        print(f"      版本 {result.get('versionId')}，验证准确率 {metrics.get('valAccuracy')}，"
              f"耗时 {training_seconds:.1f} s")
        check("验证准确率达标", (metrics.get("valAccuracy") or 0) >= 0.9,
              str(metrics.get("valAccuracy")))

        print("[4/8] 启用版本（经集成层，含加载自检）")
        version_id = result.get("versionId")
        service.activate_version(version_id)
        ready = pump.until(
            lambda: (service.project or {}).get("activeVersion") == version_id or errors, 300)
        if not check("版本已启用", ready and not errors, str(errors or service.project.get("activeVersion"))):
            return 1
        status = service.bridge.get_status(pid)
        model_state = status["model"]
        check("模型就绪", model_state["ready"],
              f"{model_state.get('activeVersion')} / {model_state.get('reason') or '已加载'}")

        print("[5/8] 录像帧源 + 预览会话")
        video = write_video(temp / "replay.avi",
                            ["idle"] * 15 + ["ok"] * 25 + ["idle"] * 15)
        service.connect_source("video", path=video, speed=1.0)
        connected = pump.until(lambda: service.source is not None, 20)
        check("帧源已连接", connected)
        if not connected:
            return 1
        service.start_control()
        session_ready = pump.until(lambda: service.session_id is not None, 120)
        check("会话已建立", session_ready, str(service.session_id))
        if not session_ready:
            check("会话错误信息", False, errors[-1] if errors else "无错误信息")
            return 1
        print("      回放 5.5 秒，等待稳定命中…")
        check("片尾自动停止识别", pump.until(lambda: service.session_id is None, 20))
        check("录像会话只产生预览事件",
              bool(events) and all(e.get("result") == "PREVIEW" for e in events),
              str([e.get("result") for e in events]))
        check("命中 OK 至少一次", any(e.get("className") == "OK" for e in events),
              str([e.get("className") for e in events]))
        check("保持期间不重复触发", len(events) == 1, f"{len(events)} 条")

        print("[6/8] 事件回标")
        if events:
            event_id = events[0]["eventId"]
            detail = service.get_event(event_id)
            check("关键帧可回看", bool(detail and detail.get("available")),
                  str(len((detail or {}).get("keyframes") or [])))
            trigger = [frame for frame in (detail or {}).get("keyframes", [])
                       if frame.get("stage") == "trigger"]
            if trigger:
                check("关键帧带预测和时间", trigger[0].get("top1ClassId") == ok["classId"]
                      and trigger[0].get("score", 0) >= .8 and trigger[0].get("tMs", 0) > 0)
                service.correct_frames(event_id, {int(trigger[0]["frameId"]): ok["classId"]})
                pump.until(lambda: any("纠正" in text for text in notices), 20)
                check("纠正样本入库", any("纠正" in text for text in notices),
                      notices[-1] if notices else "无提示")
        else:
            check("事件回标", False, "没有事件可用于纠正")

        print("[7/8] 验收记录导出")
        results = temp / "results"
        service.export_report(results)
        pump.until(lambda: bool(exported), 60)
        if exported:
            report_path = Path(exported[0].get("reportPath", ""))
            check("报告已生成", report_path.is_file(), str(report_path))
            check("片尾导出保留性能", exported[0]["performance"].get("count", 0) > 0)
            check("回放不冒充实控反馈", "动作反馈 P95 | 未测量" in report_path.read_text("utf-8"))
            check("事件 CSV 已归档",
                  Path(exported[0].get("eventsPath") or "").is_file(),
                  str(exported[0].get("eventsPath")))
        else:
            check("报告已生成", False, "未收到导出结果")

        print(f"      会话性能：{service.bridge.performance()}")
        print("[8/8] 回标再训练、对比独立录像、启用与回退")
        task_id = service.start_training()
        if not check("提交再训练任务", bool(task_id)):
            return 1
        task = service.bridge.wait_training(task_id, timeout=900)
        if not check("候选已生成", task["status"] == "finished" and
                     pump.until(lambda: not service.training, 5), task.get("reason") or ""):
            return 1
        candidate = task["result"]["versionId"]
        check("回标样本参与训练", task["result"]["metrics"]["trainSamples"] == 41)
        positive = write_video(temp / "normal.avi", ["idle"] * 7 + ["ok"] * 12 + ["idle"] * 6)
        negative = write_video(temp / "idle.avi", ["idle"] * 11)
        suite = temp / "suite.json"
        suite.write_text(json.dumps([
            {"video": positive.name, "expected": [
                {"actionId": action["actionId"], "startMs": 700, "endMs": 1900}]},
            {"video": negative.name, "expected": []},
        ]), encoding="utf-8")
        exported.clear()
        with patch("frontend.paths.results_dir", return_value=results):
            service.compare_versions(candidate, suite)
            pump.until(lambda: bool(exported or errors), 120)
        if not check("对比报告已生成", bool(exported), str(errors)):
            return 1
        for vid in (version_id, candidate):
            totals = exported[0]["versions"][vid]["totals"]
            check(f"{vid} 正例与空闲复测", totals == {
                "hits": 1, "expected": 1, "falseTriggers": 0, "misses": 0}, str(totals))
        check("复测未替换有效模型", service.bridge.load_project(pid)["activeVersion"] == version_id)
        for vid in (candidate, version_id):
            service.activate_version(vid)
            check(f"切换版本 {vid}", pump.until(lambda: service.project["activeVersion"] == vid, 60))
        check("集成层无错误上报", not errors, "；".join(errors[:2]))
    finally:
        service.shutdown()
        if args.keep:
            print(f"临时目录保留在：{temp}")
        else:
            shutil.rmtree(temp, ignore_errors=True)

    if FAILED["count"]:
        print(f"\n端到端检查失败：{FAILED['count']} 项未通过")
        return 1
    print("\n端到端检查全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
