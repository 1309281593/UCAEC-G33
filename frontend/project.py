"""项目字典的只读视图助手。

丙的界面直接用乙的 ``project.json`` 字典（``backend.store`` 负责读写与校验），这里只放
显示与提交前自检用的小函数，不持有状态、也不落盘，避免与乙的实现重复。

字段约定见 ``backend/project.schema.json``：
``categories[{classId, name, isIdle}]``、``actions[{actionId, name, exePath?, overlay?, overlayPosition?}]``、
``rules[pose | state_change | sequence]``、``counters``、``activeVersion``。
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from backend.overlays import DEFAULT_POSITION, EFFECTS, effect_id, program_missing

RULE_TYPE_LABELS = {
    "pose": "单姿态",
    "state_change": "状态变化",
    "sequence": "有序步骤",
}

#: 与 backend.store 的校验保持一致，界面先做同样的限制。
MAX_PROJECT_NAME = 40
MAX_TEXT_NAME = 20
MIN_SEQUENCE_STEPS = 2
MAX_SEQUENCE_STEPS = 8
MIN_STEP_TIMEOUT_MS = 500
MAX_STEP_TIMEOUT_MS = 10000


def class_map(project: Optional[dict]) -> Dict[str, str]:
    """classId → 显示名称。"""
    if not project:
        return {}
    return {item["classId"]: item["name"] for item in project.get("categories", [])}


def class_name(project: Optional[dict], class_id: Optional[str]) -> str:
    if not class_id:
        return "UNCERTAIN"
    return class_map(project).get(class_id, class_id)


def idle_class_id(project: Optional[dict]) -> Optional[str]:
    if not project:
        return None
    for item in project.get("categories", []):
        if item.get("isIdle"):
            return item["classId"]
    return None


def trainable_classes(project: Optional[dict]) -> List[dict]:
    """可绑定姿态规则的类别（非空闲）。"""
    if not project:
        return []
    return [item for item in project.get("categories", []) if not item.get("isIdle")]


def action_map(project: Optional[dict]) -> Dict[str, dict]:
    if not project:
        return {}
    return {item["actionId"]: item for item in project.get("actions", [])}


def action_name(project: Optional[dict], action_id: Optional[str]) -> str:
    action = action_map(project).get(action_id)
    return action["name"] if action else (action_id or "—")


def missing_action_ids(project: Optional[dict]) -> List[str]:
    """程序文件缺失的动作；换机器后界面据此提示重新选择。"""
    return [item["actionId"] for item in (project or {}).get("actions", []) if program_missing(item)]


def action_target(action):
    """动作列表和触发记录共用的反馈名称。"""
    effect = EFFECTS.get(effect_id(action))
    program = Path(action.get("exePath") or "").name
    return " + ".join(filter(None, (effect, program))) or "—"


def rule_summary(project: Optional[dict], rule: dict) -> str:
    """规则的一句话说明，用于列表展示。"""
    kind = rule.get("type")
    target = action_name(project, rule.get("actionId"))
    if kind == "pose":
        text = f"{class_name(project, rule.get('classId'))} 稳定确认 → {target}"
    elif kind == "state_change":
        source = class_name(project, rule.get("fromClassId"))
        goal = class_name(project, rule.get("toClassId"))
        text = f"{source} → {goal} → {target}"
    else:
        steps = " → ".join(class_name(project, item) for item in rule.get("classIds", []))
        text = f"{steps}（相邻步骤 ≤ {int(rule.get('stepTimeoutMs', 2000)) / 1000:g} 秒）→ {target}"
    if not rule.get("enabled", True):
        text += "（已停用）"
    return text


def rule_problem(rule: dict, project: Optional[dict]) -> Optional[str]:
    """界面提交前的自检；返回中文原因或 ``None``。"""
    if project is None:
        return "请先打开项目"
    classes = set(class_map(project))
    if rule.get("actionId") not in action_map(project):
        return "请选择命中后要启动的动作"
    kind = rule.get("type")
    if kind == "pose":
        class_id = rule.get("classId")
        if class_id not in classes:
            return "请选择要识别的手势类别"
        if class_id == idle_class_id(project):
            return "空闲类别不能单独绑定姿态触发"
    elif kind == "state_change":
        source, target = rule.get("fromClassId"), rule.get("toClassId")
        if source not in classes or target not in classes:
            return "请选择变化前后的两个类别"
        if source == target:
            return "变化前后的类别不能相同"
    elif kind == "sequence":
        steps = list(rule.get("classIds") or [])
        if not MIN_SEQUENCE_STEPS <= len(steps) <= MAX_SEQUENCE_STEPS:
            return f"有序步骤需要 {MIN_SEQUENCE_STEPS}~{MAX_SEQUENCE_STEPS} 个类别"
        if any(step not in classes for step in steps):
            return "步骤中引用了不存在的类别"
        if any(a == b for a, b in zip(steps, steps[1:])):
            return "相邻步骤不能是同一个类别"
        timeout = int(rule.get("stepTimeoutMs", 2000))
        if not MIN_STEP_TIMEOUT_MS <= timeout <= MAX_STEP_TIMEOUT_MS:
            return "相邻步骤时限需在 0.5~10 秒之间"
    else:
        return "请选择规则类型"
    return None


def sample_summary(clips: Iterable[dict]) -> dict:
    """汇总乙的 ``samples.list_clips()``：片段数、帧数与按类别的 train/val 计数。"""
    clip_count = frames = 0
    per_class: Dict[str, Dict[str, int]] = {}
    for clip in clips:
        clip_count += 1
        for frame in clip.get("frames", []):
            frames += 1
            bucket = per_class.setdefault(frame.get("label"), {"train": 0, "val": 0})
            split = frame.get("split")
            if split in bucket:
                bucket[split] += 1
    return {"clips": clip_count, "frames": frames, "perClass": per_class}


def prediction_text(project: Optional[dict], result: Optional[dict]) -> Tuple[str, bool, str]:
    """乙的单帧结果 → ``(主文本, 是否不确定, 详情)``。"""
    if not result:
        return "—", True, "等待识别"
    stable = result.get("stableClassId")
    top = result.get("top1ClassId")
    score = float(result.get("score") or 0.0)
    margin = float(result.get("margin") or 0.0)
    if result.get("uncertain"):
        return "UNCERTAIN", True, f"置信度不足（{score:.2f}），请调整取景"
    if stable:
        detail = f"稳定 · 当前帧 {class_name(project, top)} {score:.2f}（领先 {margin:.2f}）"
        return class_name(project, stable), False, detail
    candidate = result.get("candidateClassId")
    frames = int(result.get("candidateFrames") or 0)
    if candidate:
        detail = f"{class_name(project, candidate)} 确认中 {frames}/3 帧 · 当前 {score:.2f}"
        return "待确认", True, detail
    return "UNCERTAIN", True, f"置信度不足（{score:.2f}，领先 {margin:.2f}）"


def event_row(project: Optional[dict], event: dict) -> dict:
    """乙的事件字典 → 界面一行所需的字段。"""
    launch = event.get("launch") or {}
    return {
        "actionId": event.get("actionId") or launch.get("actionId"),
        "overlay": launch.get("overlay", "none"),
        "overlayPosition": launch.get("overlayPosition", DEFAULT_POSITION),
        "target": action_target({"exePath": launch.get("exePath"), "overlay": launch.get("overlay", "none")}),
        "eventId": event.get("eventId", ""),
        "source": event.get("source"),
        "tMs": event.get("tMs", 0),
        "classId": event.get("classId"),
        "className": class_name(project, event.get("classId")),
        "ruleType": RULE_TYPE_LABELS.get(event.get("type"), event.get("type") or "—"),
        "actionName": launch.get("name") or action_name(project, event.get("actionId")),
        "program": launch.get("exePath") or "",
        "result": launch.get("result", "—"),
        "reason": launch.get("reason", ""),
    }


def describe_launch(row: dict) -> str:
    """区分画面反馈和本机程序的实际执行结果。"""
    result = row.get("result")
    overlay = EFFECTS.get(row.get("overlay"))
    if result == "OVERLAY":
        return f"已触发{overlay or '画面反馈'}"
    if result == "PREVIEW" and overlay:
        return f"预览{overlay}" + ("（未启动程序）" if row.get("program") else "")
    if result == "STARTED":
        return f"已启动 {row.get('actionName')}"
    if result == "ALREADY_RUNNING":
        return "该程序已在运行"
    if result == "PREVIEW":
        return "预览（未启动程序）"
    if result == "FAILED":
        return f"启动失败：{row.get('reason') or '未知原因'}"
    return str(result)


def categories_with_note(project: Optional[dict]) -> List[Tuple[str, str]]:
    """下拉框用：``(classId, 显示文本)``，空闲类加注。"""
    if not project:
        return []
    return [(item["classId"], item["name"] + ("（空闲）" if item.get("isIdle") else ""))
            for item in project.get("categories", [])]


def class_ids_in_order(project: Optional[dict]) -> Sequence[str]:
    return [item["classId"] for item in (project or {}).get("categories", [])]


def sequence_rules(project: Optional[dict]) -> List[dict]:
    if not project:
        return []
    return [rule for rule in project.get("rules", [])
            if rule.get("type") == "sequence" and rule.get("enabled", True)]
