"""验收记录导出：事件统计、性能指标、版本与依赖版本。

输出 Markdown 报告到 ``results/``，并复制当前项目的事件 CSV 便于归档。
"""

from __future__ import annotations

import csv
import platform
import shutil
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from backend import store, versions

_DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"


def export_acceptance(project_id, *, root=None, results_dir=None, performance=None, now=None):
    project = store.load_project(project_id, root=root)
    results = Path(results_dir) if results_dir else _DEFAULT_RESULTS
    results.mkdir(parents=True, exist_ok=True)

    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    project_dir = store.project_dir(project_id, root)
    events_path = project_dir / "events" / "events.csv"
    rows = _read_events(events_path)

    by_result = Counter(row.get("launchResult") or "UNKNOWN" for row in rows)
    by_type = Counter(row.get("ruleType") or "UNKNOWN" for row in rows)
    active = _active_version(project, root)

    report_path = results / f"{project_id}_{stamp}.md"
    report_path.write_text(
        _render(project, active, rows, by_result, by_type, performance, now or datetime.now()),
        encoding="utf-8",
    )

    archived = None
    if rows:
        archived = results / f"{project_id}_events_{stamp}.csv"
        shutil.copyfile(events_path, archived)

    return {
        "reportPath": str(report_path),
        "eventsPath": str(archived) if archived else None,
        "events": {"total": len(rows), "byResult": dict(by_result), "byType": dict(by_type)},
        "performance": performance or {},
    }


def _read_events(path):
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _active_version(project, root):
    version_id = project["activeVersion"]
    if version_id is None:
        return None
    try:
        return versions.load_version(project["projectId"], version_id, root=root)
    except store.ProjectError:
        return None


def _dependency_versions():
    items = [("Python", platform.python_version())]
    for label, package in (("TensorFlow", "tensorflow"), ("NumPy", "numpy"), ("OpenCV", "opencv-python")):
        try:
            items.append((label, version(package)))
        except PackageNotFoundError:
            items.append((label, "未安装"))
    return items


def _render(project, active, rows, by_result, by_type, performance, now):
    lines = [
        f"# 验收记录：{project['name']}",
        "",
        f"- 项目 ID：`{project['projectId']}`",
        f"- 导出时间：{now.astimezone().isoformat(timespec='seconds')}",
        f"- 计算设备：{platform.node()}（{platform.platform()}）",
    ]
    if active is None:
        lines.append("- 有效版本：未启用")
    else:
        metrics = active.get("metrics") or {}
        lines.append(
            f"- 有效版本：`{active['versionId']}`，{len(active['classIds'])} 类，"
            + (f"验证损失 {metrics['valLoss']:.4f}，验证准确率 {metrics['valAccuracy']:.2%}"
               if metrics.get("valLoss") is not None and metrics.get("valAccuracy") is not None
               else "未提供独立验证指标")
        )
        if metrics.get("trainSeconds") is not None:
            lines.append(f"- 分类头训练耗时：{metrics['trainSeconds']} 秒")
    lines.append(
        "- 依赖：" + " / ".join(f"{name} {value}" for name, value in _dependency_versions())
    )

    lines += ["", "## 事件统计（项目全部会话）", ""]
    if not rows:
        lines.append("暂无事件。")
    else:
        lines += ["| 启动结果 | 数量 |", "| --- | --- |"]
        lines += [f"| {name} | {count} |" for name, count in sorted(by_result.items())]
        lines += ["", "| 规则类型 | 数量 |", "| --- | --- |"]
        lines += [f"| {name} | {count} |" for name, count in sorted(by_type.items())]
        lines.append(f"\n事件总数：{len(rows)}")

    lines += ["", "## 性能", ""]
    if not performance:
        lines.append("未提供性能数据（可在控制会话中调用 get_performance 后传入）。")
    else:
        if performance.get("sessionId"):
            lines.append(f"会话 {performance['sessionId']} · {performance['source']} / "
                         f"{performance['mode']} · {performance['versionId']}\n")
        lines += ["| 指标 | 数值 |", "| --- | --- |"]
        lines += [
            f"| 有效推理帧数 | {performance.get('count', 0)} |",
            f"| 首帧加载耗时 | {performance.get('firstLoadMs', 0)} ms |",
            f"| 单帧 P50 | {performance.get('p50Ms', 0)} ms |",
            f"| 单帧 P95 | {performance.get('p95Ms', 0)} ms |",
            f"| 实际推理频率 | {performance.get('ratePerSec', 0)} 次/秒 |",
        ]
        launch = performance.get("launch") or {}
        feedback = performance.get("feedback") or {}
        for label, stats, key in [("启动请求 P95", launch, "p95Ms"),
                                  ("动作反馈 P50", feedback, "p50Ms"),
                                  ("动作反馈 P95", feedback, "p95Ms")]:
            value = f"{stats[key]} ms" if stats.get("count", 1) and key in stats else "未测量"
            lines.append(f"| {label} | {value} |")
        lines.append(f"| 实控反馈样本数 | {feedback.get('count', 0)} |")
        lines += ["", "动作反馈从命中动作最后一步的首个连续合格帧采集时间算到桌面事件反馈。"
                  "仅统计摄像头实控中成功启动或已在运行的动作。实际窗口可见性需单独核对。"]
        if feedback.get("count"):
            passed = feedback["p95Ms"] <= 850 and performance.get("ratePerSec", 0) >= 6
            lines.append("本会话性能目标（≥ 6 次/秒、反馈 P95 ≤ 850 ms）" + ("已达到。" if passed else "未达到。"))
        else:
            lines.append("没有实控反馈样本，无法判定反馈延迟是否达标。")

    if rows:
        lines += [
            "", "## 事件明细", "",
            "| 事件号 | 帧号 | 来源 | 时间 | 类别 | 规则 | 动作 | 结果 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            lines.append(
                f"| {row.get('eventId')} | {row.get('frameId')} | {row.get('source')} | "
                f"{row.get('tMs')} | {row.get('classId')} | {row.get('ruleType')} | "
                f"{row.get('actionId')} | {row.get('launchResult')} |"
            )
    return "\n".join(lines) + "\n"
