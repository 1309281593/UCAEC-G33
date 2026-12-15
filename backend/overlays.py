"""动作可选的画面反馈。配置和触发事件共用，无需加载 Qt。"""

from pathlib import Path

EFFECTS = {
    "lamp": "阅读台灯",
    "fan": "桌面风扇",
    "like": "点赞",
    "car": "迷你赛车",
    "arrow": "导航箭头",
}
DEFAULT_POSITION = (0.77, 0.55)
ACTION_FIELDS = {"actionId", "name", "exePath", "overlay", "overlayPosition"}


def effect_id(action):
    """兼容未保存反馈选项的两种示例程序，用户显式选择 none 时关闭。"""
    if "overlay" in action:
        return action["overlay"]
    filename = (action.get("exePath") or "").replace("\\", "/").split("/")[-1].lower()
    return {"bookopen.exe": "lamp", "thumbup.exe": "like"}.get(filename, "none")


def binding_errors(action):
    effect = action.get("overlay", "none")
    path = action.get("exePath", "")
    if not isinstance(effect, str) or (effect != "none" and effect not in EFFECTS):
        yield "overlay 不是已支持的 AR 组件"
    if not isinstance(path, str) or (not path.strip() and effect == "none"):
        yield "exePath 不能为空，除非选择了 AR 组件"
    if "overlayPosition" in action:
        point = action["overlayPosition"]
        if (effect == "none" or not isinstance(point, list) or len(point) != 2
                or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point)):
            yield "overlayPosition 需为 AR 组件在画面内的两个 0~1 坐标"


def program_missing(action):
    path = action.get("exePath")
    return not Path(path).is_file() if path else effect_id(action) == "none"
