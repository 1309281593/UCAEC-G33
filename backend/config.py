"""项目配置的增量修改与状态查询。

所有修改都走“读取 → 修改 → 整体校验 → 原子保存”，由 store 统一校验引用与格式。
"""

from __future__ import annotations

import os
from pathlib import Path

from backend import store, versions

_ACTION_FIELDS = {"actionId", "name", "exePath"}
_RULE_FIELDS = {
    "pose": {"ruleId", "type", "actionId", "classId", "enabled"},
    "state_change": {"ruleId", "type", "actionId", "fromClassId", "toClassId", "enabled"},
    "sequence": {"ruleId", "type", "actionId", "classIds", "stepTimeoutMs", "enabled"},
}


def add_class(project_id, name, *, root=None):
    """新增类别并返回 ``{classId, name}``；ID 只增不复用。"""
    project = store.load_project(project_id, root=root)
    if not isinstance(name, str) or not name.strip():
        raise store.ProjectValidationError(["类别名称必须是非空字符串"])

    category = {
        "classId": _allocate(project, "category", "cls_"),
        "name": name.strip(),
    }
    project["categories"].append(category)
    store.save_project(project, root=root)
    return category


def save_action(project_id, action, *, root=None):
    """新增或更新动作，返回保存后的记录；更新时 ``actionId`` 不变。"""
    project = store.load_project(project_id, root=root)
    if not isinstance(action, dict):
        raise store.ProjectValidationError(["action 必须是对象"])
    extra = set(action) - _ACTION_FIELDS
    if extra:
        raise store.ProjectValidationError([f"动作包含未知字段：{sorted(extra)}"])

    name = action.get("name")
    if isinstance(name, str):
        name = name.strip()
    exe_path = action.get("exePath")
    if isinstance(exe_path, str) and exe_path.strip():
        exe_path = os.path.abspath(os.path.expanduser(exe_path.strip()))

    record = {"name": name, "exePath": exe_path}
    action_id = action.get("actionId")
    if action_id is None:
        record["actionId"] = _allocate(project, "action", "act_")
        project["actions"].append(record)
    else:
        for existing in project["actions"]:
            if existing.get("actionId") == action_id:
                existing.update(record)
                existing["actionId"] = action_id
                break
        else:
            raise store.ProjectValidationError([f"动作不存在：{action_id}"])
        record["actionId"] = action_id

    store.save_project(project, root=root)
    return record


def save_rule(project_id, rule, *, root=None):
    """新增或更新触发规则，返回保存后的记录；更新时 ``ruleId`` 不变。"""
    project = store.load_project(project_id, root=root)
    if not isinstance(rule, dict):
        raise store.ProjectValidationError(["rule 必须是对象"])

    kind = rule.get("type")
    if kind not in _RULE_FIELDS:
        raise store.ProjectValidationError([f"规则类型必须是 {sorted(_RULE_FIELDS)} 之一"])
    extra = set(rule) - _RULE_FIELDS[kind]
    if extra:
        raise store.ProjectValidationError([f"规则包含未知字段：{sorted(extra)}"])

    action_id = rule.get("actionId")
    if not any(item.get("actionId") == action_id for item in project["actions"]):
        raise store.ProjectValidationError([f"规则引用了不存在的动作：{action_id}"])

    record = {"type": kind, "actionId": action_id, "enabled": rule.get("enabled", True)}
    if kind == "pose":
        record["classId"] = rule.get("classId")
    elif kind == "state_change":
        record["fromClassId"] = rule.get("fromClassId")
        record["toClassId"] = rule.get("toClassId")
    else:
        record["classIds"] = rule.get("classIds")
        record["stepTimeoutMs"] = rule.get("stepTimeoutMs", 2000)

    rule_id = rule.get("ruleId")
    if rule_id is None:
        record["ruleId"] = _allocate(project, "rule", "rul_")
        project["rules"].append(record)
    else:
        for existing in project["rules"]:
            if existing.get("ruleId") == rule_id:
                existing.clear()
                existing.update(record)
                existing["ruleId"] = rule_id
                break
        else:
            raise store.ProjectValidationError([f"规则不存在：{rule_id}"])
        record["ruleId"] = rule_id

    store.save_project(project, root=root)
    return record


def get_status(project_id, *, session=None, root=None):
    """返回模型、会话与绑定程序的就绪状态。

    ``ready`` 表示模型已启用且所有绑定程序路径存在；``missingActionIds`` 供界面提示重新选择文件。
    """
    project = store.load_project(project_id, root=root)
    model = _model_status(project, root)
    actions = _action_status(project)
    missing = [item["actionId"] for item in actions if not item["ready"]]
    return {
        "projectId": project["projectId"],
        "name": project["name"],
        "ready": model["ready"] and not missing,
        "model": model,
        "session": session,
        "actions": actions,
        "missingActionIds": missing,
    }


def _model_status(project, root):
    version = project["activeVersion"]
    if version is None:
        return {"ready": False, "activeVersion": None, "reason": "尚未启用模型"}

    try:
        metadata = versions.load_version(project["projectId"], version, root=root)
    except store.ProjectError as exc:
        return {"ready": False, "activeVersion": version, "reason": str(exc)}

    class_ids = [item["classId"] for item in project["categories"]]
    if metadata["classIds"] != class_ids:
        return {"ready": False, "activeVersion": version, "reason": "版本类别与当前项目不一致"}

    weights = store.project_dir(project["projectId"], root) / "versions" / version / metadata["weightsFile"]
    if not weights.is_file():
        return {"ready": False, "activeVersion": version, "reason": "分类头文件缺失"}

    return {
        "ready": True,
        "activeVersion": version,
        "classIds": metadata["classIds"],
        "featureDim": metadata.get("featureDim"),
        "reason": None,
    }


def _action_status(project):
    items = []
    for action in project["actions"]:
        items.append({
            "actionId": action["actionId"],
            "name": action["name"],
            "exePath": action["exePath"],
            "ready": Path(action["exePath"]).is_file(),
        })
    return items


def _allocate(project, counter, prefix):
    sequence = project["counters"][counter]
    project["counters"][counter] = sequence + 1
    return f"{prefix}{sequence:04d}"
