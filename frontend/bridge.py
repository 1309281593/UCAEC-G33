"""丙与乙之间的接口层：把 ``backend/`` 的函数封装成界面可直接调用的对象。

乙的后端纯 Python、不依赖 Qt（README §5.4）。界面只经由本文件调用后端，好处是：

* 统一注入项目根目录与模型目录（发布目录与开发目录不同，见 ``frontend/paths.py``）；
* 把 ``ProjectError`` 系列异常集中在一处，界面只需捕获 ``BackendError``；
* 训练进度由 ``TrainingService`` 在后台线程回调，这里原样透传，由 ``DesktopService``
  转成 Qt 信号后再更新控件。
"""

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from backend import config, corrections, report, samples, store, versions
from backend.events import EventStore
from backend.sessions import SessionService
from backend.store import (ProjectError, ProjectNotFound, ProjectValidationError,
                           SchemaVersionError)
from backend.training_service import TrainingService

from . import paths

#: 乙的异常类型，界面按基类捕获即可。
BackendError = ProjectError

__all__ = [
    "BackendBridge",
    "BackendError",
    "ProjectError",
    "ProjectNotFound",
    "ProjectValidationError",
    "SchemaVersionError",
]


class BackendBridge:
    """按项目根目录与模型目录绑定后端模块。"""

    def __init__(self, root: Optional[Path] = None, model_dir: Optional[Path] = None):
        self.root = Path(root) if root is not None else paths.data_root()
        self.model_dir = Path(model_dir) if model_dir is not None else paths.models_dir()
        self.sessions = SessionService(root=self.root, model_dir=self.model_dir)
        self._events = EventStore()
        self._training: Optional[TrainingService] = None

    # ---------------------------------------------------------------- 项目
    def list_projects(self) -> List[dict]:
        return store.list_projects(self.root)

    def load_project(self, project_id: str) -> dict:
        return store.load_project(project_id, root=self.root)

    def create_project(self, name: str, roi: Sequence[float], *, preset=False) -> dict:
        return store.create_project({"name": name.strip(), "roi": [float(v) for v in roi]},
                                    root=self.root, demo_dir=paths.demo_programs_dir() if preset else None)

    def save_roi(self, project_id: str, roi: Sequence[float]) -> dict:
        project = self.load_project(project_id)
        project["roi"] = [float(v) for v in roi]
        return store.save_project(project, root=self.root)

    # ---------------------------------------------------------------- 类别 / 动作 / 规则
    def add_class(self, project_id: str, name: str) -> dict:
        return config.add_class(project_id, name.strip(), root=self.root)

    def save_action(self, project_id: str, action: dict) -> dict:
        return config.save_action(project_id, action, root=self.root)

    def save_rule(self, project_id: str, rule: dict) -> dict:
        return config.save_rule(project_id, rule, root=self.root)

    def set_rule_enabled(self, project_id: str, rule_id: str, enabled: bool) -> dict:
        """乙只提供增量保存，停用/启用沿用同一条规则记录（``enabled``）。"""
        project = self.load_project(project_id)
        rule = next((item for item in project["rules"] if item["ruleId"] == rule_id), None)
        if rule is None:
            raise ProjectValidationError([f"规则不存在：{rule_id}"])
        payload = {key: value for key, value in rule.items() if key != "ruleId"}
        payload["ruleId"] = rule_id
        payload["enabled"] = bool(enabled)
        return config.save_rule(project_id, payload, root=self.root)

    def get_status(self, project_id: str, session: Optional[dict] = None) -> dict:
        return config.get_status(project_id, session=session, root=self.root)

    # ---------------------------------------------------------------- 样本
    def import_clip(self, project_id: str, images: Iterable[Path], manifest) -> dict:
        return samples.import_clip(project_id, list(images), manifest, root=self.root)

    def list_clips(self, project_id: str) -> List[dict]:
        return samples.list_clips(project_id, root=self.root)

    # ---------------------------------------------------------------- 训练与版本
    def bind_training(self, listener: Callable[[dict], None]) -> None:
        """创建后台训练服务；``listener`` 在工作线程被调用。"""
        if self._training is None:
            self._training = TrainingService(listener=listener, root=self.root,
                                             model_dir=self.model_dir, allow_unvalidated=True)

    def start_training(self, project_id: str) -> str:
        """提交训练，立即返回任务 ID（``trn_0001``）。"""
        if self._training is None:
            raise BackendError("训练服务尚未初始化")
        return self._training.start_training(project_id)

    def training_task(self, task_id: str) -> dict:
        if self._training is None:
            raise BackendError("训练服务尚未初始化")
        return self._training.get_task(task_id)

    def wait_training(self, task_id: str, timeout: Optional[float] = None) -> dict:
        if self._training is None:
            raise BackendError("训练服务尚未初始化")
        return self._training.wait(task_id, timeout)

    def list_versions(self, project_id: str) -> List[dict]:
        return versions.list_versions(project_id, root=self.root)

    def activate_version(self, project_id: str, version_id: str) -> dict:
        return versions.activate_version(project_id, version_id, root=self.root,
                                         model_dir=self.model_dir)

    # ---------------------------------------------------------------- 会话
    def start_session(self, project_id: str, source: str, mode: str, *, version_id=None) -> str:
        return self.sessions.start_session(project_id, source, mode, version_id=version_id)

    def submit_frame(self, session_id: str, frame_id: int, t_ms: float, crop):
        return self.sessions.submit_frame(session_id, frame_id, t_ms, crop)

    def stop_session(self, session_id: str) -> dict:
        return self.sessions.stop_session(session_id)

    def session_info(self, session_id: str) -> dict:
        return self.sessions.get_session(session_id)

    def performance(self, session_id: Optional[str] = None) -> dict:
        return self.sessions.get_performance(session_id)

    # ---------------------------------------------------------------- 事件与纠正
    def get_event(self, project_id: str, event_id: str) -> dict:
        return self._events.get_event(project_id, event_id, root=self.root)

    def correct_frames(self, project_id: str, event_id: str,
                       labels_by_frame: Dict[int, Optional[str]]) -> dict:
        return corrections.correct_frames(project_id, event_id, labels_by_frame,
                                          root=self.root)

    # ---------------------------------------------------------------- 验收导出
    def compare_versions(self, project_id, candidate, manifest):
        from backend.evaluation import compare
        return compare(project_id, candidate, manifest, root=self.root, model_dir=self.model_dir,
                       results_dir=paths.results_dir())

    def export_report(self, project_id: str, *, results_dir: Optional[Path] = None,
                      performance: Optional[dict] = None) -> dict:
        return report.export_acceptance(project_id, root=self.root, results_dir=results_dir,
                                        performance=performance)
