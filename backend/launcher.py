"""启动绑定程序，保证同一程序只有一个由后端启动的活跃实例。"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from backend.overlays import DEFAULT_POSITION, EFFECTS, effect_id

logger = logging.getLogger(__name__)


class Launcher:
    def __init__(self, *, popen=None):
        self._popen = popen or subprocess.Popen
        self._processes = {}
        self._lock = threading.Lock()

    def launch(self, action, *, preview=False):
        """返回程序启动结果、仅画面反馈 OVERLAY 或预览 PREVIEW。"""
        summary = {
            "actionId": action.get("actionId"),
            "name": action.get("name"),
            "exePath": action.get("exePath"),
        }
        effect = effect_id(action)
        if effect in EFFECTS:
            summary.update(overlay=effect, overlayPosition=list(action.get("overlayPosition", DEFAULT_POSITION)))
        if preview:
            return {**summary, "result": "PREVIEW"}

        exe_path = action.get("exePath")
        if not exe_path and effect in EFFECTS:
            return {**summary, "result": "OVERLAY"}
        exe = Path(exe_path) if exe_path else None
        if exe is None or not exe.is_file():
            return {**summary, "result": "FAILED", "reason": f"程序文件缺失：{exe_path}"}

        key = os.path.normcase(str(exe.resolve()))
        with self._lock:
            process = self._processes.get(key)
            if process is not None and process.poll() is None:
                return {**summary, "result": "ALREADY_RUNNING"}
            started = time.perf_counter()
            try:
                process = self._popen([str(exe)], shell=False, cwd=str(exe.parent))
            except OSError as exc:
                logger.warning("启动 %s 失败：%s", exe, exc)
                return {**summary, "result": "FAILED", "reason": str(exc)}
            self._processes[key] = process

        return {
            **summary,
            "result": "STARTED",
            "acceptedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
            "durationMs": round((time.perf_counter() - started) * 1000, 2),
        }

    def close(self):
        """释放进程句柄，不主动结束已启动的程序。"""
        with self._lock:
            self._processes.clear()
