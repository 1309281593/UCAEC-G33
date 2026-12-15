"""性能指标：单帧推理与启动请求耗时统计（P50/P95）。

后端只记录原始毫秒数；端到端耗时由前端用同一单调时钟计算。
"""

from __future__ import annotations

import threading
import time


def percentile(values, ratio):
    """按线性插值计算分位数；空序列返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * ratio
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


class PerformanceRecorder:
    def __init__(self):
        self._lock = threading.Lock()
        self._sessions = {}
        self._launch = []

    def session_started(self, session_id, first_load_ms, *, now=None):
        with self._lock:
            self._sessions[session_id] = {
                "firstLoadMs": float(first_load_ms),
                "latencies": [],
                "timestamps": [],
                "launch": [],
                "feedback": [],
                "startedAt": time.perf_counter() if now is None else float(now),
            }

    def record_frame(self, session_id, latency_ms, *, now=None):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return
            session["latencies"].append(float(latency_ms))
            session["timestamps"].append(time.perf_counter() if now is None else float(now))

    def record_launch(self, duration_ms, session_id=None):
        with self._lock:
            self._launch.append(float(duration_ms))
            if session_id in self._sessions:
                self._sessions[session_id]["launch"].append(float(duration_ms))

    def record_feedback(self, session_id, duration_ms):
        with self._lock:
            if session_id in self._sessions and duration_ms >= 0:
                self._sessions[session_id]["feedback"].append(float(duration_ms))

    def session_summary(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            values = list(session["latencies"])
            stamps = list(session["timestamps"])
            first_load = session["firstLoadMs"]
            launches = list(session["launch"])
            feedback = list(session["feedback"])

        summary = summarize(values, stamps)
        summary["firstLoadMs"] = round(first_load, 2)
        summary["launch"] = summarize(launches)
        summary["feedback"] = summarize(feedback)
        return summary

    def summary(self):
        with self._lock:
            values = [value for session in self._sessions.values() for value in session["latencies"]]
            stamps = [stamp for session in self._sessions.values() for stamp in session["timestamps"]]
            first_loads = [session["firstLoadMs"] for session in self._sessions.values()]
            launches = list(self._launch)
            feedback = [v for session in self._sessions.values() for v in session["feedback"]]
            session_count = len(self._sessions)

        result = summarize(values, stamps)
        result["sessions"] = session_count
        result["firstLoadMs"] = round(max(first_loads), 2) if first_loads else 0.0
        result["launch"] = summarize(launches)
        result["feedback"] = summarize(feedback)
        return result


def summarize(values, timestamps=None):
    count = len(values)
    if count == 0:
        return {
            "count": 0, "meanMs": 0.0, "p50Ms": 0.0, "p95Ms": 0.0,
            "maxMs": 0.0, "ratePerSec": 0.0,
        }

    rate = 0.0
    if timestamps and len(timestamps) > 1:
        span = timestamps[-1] - timestamps[0]
        if span > 0:
            rate = (len(timestamps) - 1) / span

    return {
        "count": count,
        "meanMs": round(sum(values) / count, 2),
        "p50Ms": round(percentile(values, 0.50), 2),
        "p95Ms": round(percentile(values, 0.95), 2),
        "maxMs": round(max(values), 2),
        "ratePerSec": round(rate, 2),
    }
