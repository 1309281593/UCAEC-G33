"""项目配置的创建、读取与原子保存。

目录约定：
    projects/<projectId>/project.json
    projects/<projectId>/{samples,features,versions,events,events/keyframes}

所有写入先落到同目录临时文件再 ``os.replace``，避免半写文件。
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path

from backend.jsonio import write_json
from backend.overlays import ACTION_FIELDS, binding_errors

SCHEMA_VERSION = 1
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "projects"

_PROJECT_ID = re.compile(r"^prj_[0-9a-f]{12}$")
_CLASS_ID = re.compile(r"^cls_\d{4}$")
_ACTION_ID = re.compile(r"^act_\d{4}$")
_RULE_ID = re.compile(r"^rul_\d{4}$")
_VERSION_ID = re.compile(r"^ver_\d{4}$")

_TOP_KEYS = {
    "schemaVersion", "projectId", "name", "roi", "categories",
    "actions", "rules", "counters", "activeVersion", "createdAt", "updatedAt",
}
_CATEGORY_KEYS = {"classId", "name", "isIdle"}
_RULE_KEYS = {
    "pose": {"ruleId", "type", "actionId", "classId", "enabled"},
    "state_change": {
        "ruleId", "type", "actionId", "fromClassId", "toClassId", "enabled",
    },
    "sequence": {
        "ruleId", "type", "actionId", "classIds", "stepTimeoutMs", "enabled",
    },
}
_SUBDIRS = ("samples", "features", "versions", "events", "events/keyframes")

logger = logging.getLogger(__name__)


class ProjectError(Exception):
    """项目相关错误的基类。"""


class ProjectNotFound(ProjectError):
    """项目不存在，或 ID 不合法。"""


class ProjectValidationError(ProjectError):
    """项目字段不合法；``issues`` 保留全部问题。"""

    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__("；".join(self.issues))


class SchemaVersionError(ProjectError):
    """项目结构版本高于当前客户端支持的版本。"""


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _seq(value):
    return int(value.split("_")[1])


def resolve_root(root=None):
    return Path(root) if root is not None else DEFAULT_ROOT


def project_dir(project_id, root=None):
    if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
        raise ProjectNotFound(f"项目 ID 不合法：{project_id!r}")
    return resolve_root(root) / project_id


def create_project(settings=None, *, root=None, demo_dir=None):
    """创建空白项目并初始化目录，返回项目字典。

    空白项目自带一个空闲类别（``cls_0001``），保证分类头至少有一个可训练类别。
    """
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ProjectValidationError(["settings 必须是对象"])

    unknown = set(settings) - {"name", "roi"}
    if unknown:
        raise ProjectValidationError([f"create_project 不支持的字段：{sorted(unknown)}"])

    name = settings.get("name", "新项目")
    if isinstance(name, str):
        name = name.strip()
    roi = settings.get("roi", [0.0, 0.0, 1.0, 1.0])
    if isinstance(roi, list):
        roi = list(roi)

    directory = resolve_root(root)
    for _ in range(10):
        project_id = "prj_" + uuid.uuid4().hex[:12]
        if not (directory / project_id).exists():
            break
    else:  # pragma: no cover - 12 位随机 ID 连续碰撞几乎不可能
        raise ProjectError("无法分配项目 ID")

    now = _now()
    project = {
        "schemaVersion": SCHEMA_VERSION,
        "projectId": project_id,
        "name": name,
        "roi": roi,
        "categories": [{"classId": "cls_0001", "name": "空闲", "isIdle": True}],
        "actions": [],
        "rules": [],
        "counters": {"category": 2, "action": 1, "rule": 1, "version": 1},
        "activeVersion": None,
        "createdAt": now,
        "updatedAt": now,
    }
    if demo_dir is not None:
        template = json.loads(Path(__file__).with_name("sample_project.json").read_text(encoding="utf-8"))
        for key in ("categories", "rules", "actions", "counters"):
            project[key] = template[key]
        for action in project["actions"]:
            if action.get("exePath"):
                action["exePath"] = str(Path(demo_dir).resolve() / action["exePath"])
    _raise_for_issues(validate_project(project))

    target = directory / project_id
    for sub in _SUBDIRS:
        (target / sub).mkdir(parents=True, exist_ok=True)
    write_json(target / "project.json", project)
    return project


def list_projects(root=None):
    """列出有效项目摘要；损坏或非项目目录跳过并记录警告。"""
    directory = resolve_root(root)
    if not directory.is_dir():
        return []

    summaries = []
    for entry in sorted(directory.iterdir()):
        if not entry.is_dir() or not _PROJECT_ID.fullmatch(entry.name):
            continue
        try:
            project = load_project(entry.name, root=directory)
        except ProjectError as exc:
            logger.warning("跳过项目 %s：%s", entry.name, exc)
            continue
        summaries.append({
            "projectId": project["projectId"],
            "name": project["name"],
            "activeVersion": project["activeVersion"],
            "updatedAt": project["updatedAt"],
            "path": str(entry),
        })
    return summaries


def load_project(project_id, root=None):
    """读取并校验项目；结构版本过新时抛 SchemaVersionError。"""
    path = project_dir(project_id, root) / "project.json"
    if not path.is_file():
        raise ProjectNotFound(f"项目不存在：{project_id}")

    try:
        with open(path, "r", encoding="utf-8") as handle:
            project = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ProjectValidationError([f"project.json 不是合法 JSON：{exc}"]) from exc
    except OSError as exc:
        raise ProjectError(f"无法读取 {path}：{exc}") from exc

    _ensure_schema_version(project)
    _raise_for_issues(validate_project(project))
    return project


def save_project(project, *, root=None):
    """校验后原子写回 project.json，并刷新 updatedAt。"""
    _ensure_schema_version(project)
    _raise_for_issues(validate_project(project))

    project["updatedAt"] = _now()
    directory = project_dir(project["projectId"], root)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "project.json", project)
    return project


def validate_project(project):
    """返回全部字段与语义问题；空列表表示通过。"""
    if not isinstance(project, dict):
        return ["project 必须是对象"]

    issues = []
    unknown = set(project) - _TOP_KEYS
    if unknown:
        issues.append(f"未知字段：{sorted(unknown)}")

    if project.get("schemaVersion") != SCHEMA_VERSION:
        issues.append(f"schemaVersion 必须是 {SCHEMA_VERSION}")
    if not isinstance(project.get("projectId"), str) or not _PROJECT_ID.fullmatch(project["projectId"]):
        issues.append("projectId 格式应为 prj_ + 12 位小写十六进制")

    name = project.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
        issues.append("name 必须是 1~40 个字符")

    issues.extend(_check_roi(project.get("roi")))

    categories = project.get("categories")
    actions = project.get("actions")
    rules = project.get("rules")

    class_ids, idle_ids, category_issues = _check_categories(categories)
    issues.extend(category_issues)
    action_ids, action_issues = _check_actions(actions)
    issues.extend(action_issues)
    issues.extend(_check_rules(rules, class_ids, idle_ids, action_ids))
    issues.extend(_check_counters(project.get("counters"), class_ids, action_ids, rules))

    active = project.get("activeVersion")
    if active is not None and (not isinstance(active, str) or not _VERSION_ID.fullmatch(active)):
        issues.append("activeVersion 必须是 null 或 ver_ + 4 位数字")

    for key in ("createdAt", "updatedAt"):
        value = project.get(key)
        try:
            if not isinstance(value, str):
                raise ValueError
            datetime.fromisoformat(value)
        except ValueError:
            issues.append(f"{key} 必须是 ISO 8601 时间字符串")

    return issues


def _check_roi(roi):
    if not isinstance(roi, list) or len(roi) != 4:
        return ["roi 必须是 4 个归一化坐标"]
    if not all(_is_number(v) and 0 <= v <= 1 for v in roi):
        return ["roi 的每个值必须在 [0, 1] 内"]
    if not (roi[0] < roi[2] and roi[1] < roi[3]):
        return ["roi 必须满足 left < right 且 top < bottom"]
    return []


def _check_categories(categories):
    if not isinstance(categories, list) or not categories:
        return set(), set(), ["categories 至少包含一个类别"]

    issues, ids, idle = [], set(), set()
    for index, item in enumerate(categories):
        tag = f"categories[{index}]"
        if not isinstance(item, dict):
            issues.append(f"{tag} 必须是对象")
            continue
        extra = set(item) - _CATEGORY_KEYS
        if extra:
            issues.append(f"{tag} 未知字段：{sorted(extra)}")
        class_id = item.get("classId")
        if not isinstance(class_id, str) or not _CLASS_ID.fullmatch(class_id):
            issues.append(f"{tag}.classId 格式应为 cls_ + 4 位数字")
        elif class_id in ids:
            issues.append(f"classId 重复：{class_id}")
        else:
            ids.add(class_id)
        name = item.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 20:
            issues.append(f"{tag}.name 必须是 1~20 个字符")
        is_idle = item.get("isIdle", False)
        if not isinstance(is_idle, bool):
            issues.append(f"{tag}.isIdle 必须是布尔值")
        elif is_idle and isinstance(class_id, str):
            idle.add(class_id)

    if len(idle) != 1:
        issues.append("必须恰好有一个 isIdle=true 的类别")
    return ids, idle, issues


def _check_actions(actions):
    if not isinstance(actions, list):
        return set(), ["actions 必须是数组"]

    issues, ids = [], set()
    for index, item in enumerate(actions):
        tag = f"actions[{index}]"
        if not isinstance(item, dict):
            issues.append(f"{tag} 必须是对象")
            continue
        extra = set(item) - ACTION_FIELDS
        if extra:
            issues.append(f"{tag} 未知字段：{sorted(extra)}")
        action_id = item.get("actionId")
        if not isinstance(action_id, str) or not _ACTION_ID.fullmatch(action_id):
            issues.append(f"{tag}.actionId 格式应为 act_ + 4 位数字")
        elif action_id in ids:
            issues.append(f"actionId 重复：{action_id}")
        else:
            ids.add(action_id)
        name = item.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 20:
            issues.append(f"{tag}.name 必须是 1~20 个字符")
        issues.extend(f"{tag}.{issue}" for issue in binding_errors(item))
    return ids, issues


def _check_rules(rules, class_ids, idle_ids, action_ids):
    if not isinstance(rules, list):
        return ["rules 必须是数组"]

    issues, rule_ids = [], set()
    for index, item in enumerate(rules):
        tag = f"rules[{index}]"
        if not isinstance(item, dict):
            issues.append(f"{tag} 必须是对象")
            continue
        rule_id = item.get("ruleId")
        if not isinstance(rule_id, str) or not _RULE_ID.fullmatch(rule_id):
            issues.append(f"{tag}.ruleId 格式应为 rul_ + 4 位数字")
        elif rule_id in rule_ids:
            issues.append(f"ruleId 重复：{rule_id}")
        else:
            rule_ids.add(rule_id)

        kind = item.get("type")
        if kind not in _RULE_KEYS:
            issues.append(f"{tag}.type 必须是 {sorted(_RULE_KEYS)} 之一")
            continue
        extra = set(item) - _RULE_KEYS[kind]
        if extra:
            issues.append(f"{tag} 未知字段：{sorted(extra)}")

        if not isinstance(item.get("enabled"), bool):
            issues.append(f"{tag}.enabled 必须是布尔值")
        if item.get("actionId") not in action_ids:
            issues.append(f"{tag}.actionId 引用了不存在的动作")

        if kind == "pose":
            class_id = item.get("classId")
            if class_id not in class_ids:
                issues.append(f"{tag}.classId 引用了不存在的类别")
            elif class_id in idle_ids:
                issues.append(f"{tag}.classId 不能指向空闲类")
        elif kind == "state_change":
            source, target = item.get("fromClassId"), item.get("toClassId")
            if source not in class_ids or target not in class_ids:
                issues.append(f"{tag} 的状态引用了不存在的类别")
            elif source == target:
                issues.append(f"{tag} 的 fromClassId 与 toClassId 不能相同")
        else:
            sequence = item.get("classIds")
            if not isinstance(sequence, list) or not 2 <= len(sequence) <= 8:
                issues.append(f"{tag}.classIds 需要 2~8 个类别")
            else:
                if any(step not in class_ids for step in sequence):
                    issues.append(f"{tag}.classIds 引用了不存在的类别")
                if any(a == b for a, b in zip(sequence, sequence[1:])):
                    issues.append(f"{tag}.classIds 相邻步骤不能相同")
            timeout = item.get("stepTimeoutMs", 2000)
            if not _is_int(timeout) or not 500 <= timeout <= 10000:
                issues.append(f"{tag}.stepTimeoutMs 必须是 500~10000 的整数")
    return issues


def _check_counters(counters, class_ids, action_ids, rules):
    if not isinstance(counters, dict):
        return ["counters 必须是对象"]
    issues = []
    keys = {"category", "action", "rule", "version"}
    if set(counters) != keys:
        issues.append(f"counters 必须且只能包含 {sorted(keys)}")
    for key in keys:
        if key in counters and (not _is_int(counters[key]) or counters[key] < 1):
            issues.append(f"counters.{key} 必须是正整数")
    if issues:
        return issues

    if counters["category"] < 2 or (class_ids and counters["category"] <= max(map(_seq, class_ids))):
        issues.append("counters.category 必须大于现有最大类别序号")
    if action_ids and counters["action"] <= max(map(_seq, action_ids)):
        issues.append("counters.action 必须大于现有最大动作序号")
    if isinstance(rules, list):
        rule_ids = [r.get("ruleId") for r in rules if isinstance(r, dict) and isinstance(r.get("ruleId"), str)]
        if rule_ids and counters["rule"] <= max(map(_seq, rule_ids)):
            issues.append("counters.rule 必须大于现有最大规则序号")
    return issues


def _ensure_schema_version(project):
    if not isinstance(project, dict):
        raise ProjectValidationError(["project 必须是对象"])
    version = project.get("schemaVersion")
    if not _is_int(version):
        raise ProjectValidationError(["schemaVersion 必须是整数"])
    if version > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"项目结构版本 {version} 高于当前支持的 {SCHEMA_VERSION}，请升级客户端"
        )


def _raise_for_issues(issues):
    if issues:
        raise ProjectValidationError(issues)
