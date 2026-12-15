"""动作规则裁决：姿态、状态变化与有序步骤（README §5.1）。

输入是每帧的稳定判定结果，输出零到多条动作事件；事件 ID 全进程唯一。
"""

from __future__ import annotations

import itertools
import threading

STATE_TIMEOUT_MS = 1500

_id_lock = threading.Lock()
_id_counter = itertools.count(1)


def _next_event_id():
    with _id_lock:
        return f"evt_{next(_id_counter):04d}"


class RuleEngine:
    def __init__(self, rules, *, idle_class_id, state_timeout_ms=STATE_TIMEOUT_MS,
                 event_id_start=1):
        self._idle = idle_class_id
        self._timeout = float(state_timeout_ms)
        self._ids = itertools.count(int(event_id_start))
        enabled = [dict(rule) for rule in rules if rule.get("enabled", True)]
        self._pose = [rule for rule in enabled if rule["type"] == "pose"]
        self._state = [rule for rule in enabled if rule["type"] == "state_change"]
        self._sequence = [rule for rule in enabled if rule["type"] == "sequence"]
        self.reset()

    def _next_event_id(self):
        with _id_lock:
            return f"evt_{next(self._ids):04d}"

    def reset(self):
        self._armed = {rule["ruleId"]: True for rule in self._pose}
        self._baseline = {rule["ruleId"]: None for rule in self._state}
        self._last_related = {rule["ruleId"]: None for rule in self._state}
        self._progress = {rule["ruleId"]: 0 for rule in self._sequence}
        self._step_ms = {rule["ruleId"]: None for rule in self._sequence}
        self._waiting_idle = {rule["ruleId"]: False for rule in self._sequence}
        self._step_hits = []

    def take_step_hits(self):
        """取出自上次调用以来确认的连续手势步骤（供关键帧缓存）。"""
        hits = self._step_hits
        self._step_hits = []
        return hits

    def update(self, t_ms, stable_class_id, *, stable_changed, uncertain=False):
        """按帧时间推进规则；``uncertain`` 仅作提示，稳定状态在低置信帧期间保持不变。"""
        t_ms = float(t_ms)
        if uncertain:
            stable_class_id, stable_changed = None, False
        events = []
        events.extend(self._update_pose(t_ms, stable_class_id, stable_changed))
        events.extend(self._update_state(t_ms, stable_class_id, stable_changed))
        events.extend(self._update_sequence(t_ms, stable_class_id, stable_changed))
        return events

    def _update_pose(self, t_ms, stable, changed):
        events = []
        if stable is None:
            return events
        for rule in self._pose:
            rule_id = rule["ruleId"]
            if changed and stable == rule["classId"] and self._armed[rule_id]:
                events.append(self._event(rule, t_ms, stable))
                self._armed[rule_id] = False
            if changed and stable == self._idle:
                self._armed[rule_id] = True
        return events

    def _update_state(self, t_ms, stable, changed):
        events = []
        for rule in self._state:
            rule_id = rule["ruleId"]
            from_id = rule["fromClassId"]
            to_id = rule["toClassId"]
            self._expire_state(rule_id, t_ms)
            baseline = self._baseline[rule_id]

            if stable is None:
                continue

            if stable in (from_id, to_id):
                self._last_related[rule_id] = t_ms
                if baseline is None:
                    self._baseline[rule_id] = stable
                elif changed and stable == to_id and baseline == from_id:
                    events.append(self._event(rule, t_ms, stable))
                    self._baseline[rule_id] = to_id
                elif changed:
                    self._baseline[rule_id] = stable
            elif changed and stable != self._idle:
                self._baseline[rule_id] = None
        return events

    def _expire_state(self, rule_id, t_ms):
        last = self._last_related[rule_id]
        if self._baseline[rule_id] is not None and last is not None and t_ms - last > self._timeout:
            self._baseline[rule_id] = None

    def _update_sequence(self, t_ms, stable, changed):
        events = []
        for rule in self._sequence:
            rule_id = rule["ruleId"]
            steps = rule["classIds"]
            timeout = float(rule.get("stepTimeoutMs", 2000))

            if self._waiting_idle[rule_id]:
                if changed and stable == self._idle:
                    self._waiting_idle[rule_id] = False
                continue

            progress = self._progress[rule_id]
            if progress > 0 and self._step_ms[rule_id] is not None and t_ms - self._step_ms[rule_id] > timeout:
                self._progress[rule_id] = 0
                self._step_ms[rule_id] = None
                progress = 0

            if progress == 0:
                if changed and stable == steps[0]:
                    self._step_hits.append({
                        "ruleId": rule_id,
                        "stepIndex": 0,
                        "classId": stable,
                        "tMs": t_ms,
                    })
                    self._progress[rule_id] = 1
                    self._step_ms[rule_id] = t_ms
                continue

            if stable is None or stable == self._idle or not changed:
                continue

            if stable == steps[progress]:
                self._step_hits.append({
                    "ruleId": rule_id,
                    "stepIndex": progress,
                    "classId": stable,
                    "tMs": t_ms,
                })
                progress += 1
                if progress == len(steps):
                    events.append(self._event(rule, t_ms, stable))
                    self._progress[rule_id] = 0
                    self._step_ms[rule_id] = None
                    self._waiting_idle[rule_id] = True
                else:
                    self._progress[rule_id] = progress
                    self._step_ms[rule_id] = t_ms
            elif stable == steps[0]:
                self._progress[rule_id] = 1
                self._step_ms[rule_id] = t_ms
            else:
                self._progress[rule_id] = 0
                self._step_ms[rule_id] = None
        return events

    def _event(self, rule, t_ms, class_id):
        return {
            "eventId": self._next_event_id(),
            "ruleId": rule["ruleId"],
            "type": rule["type"],
            "actionId": rule["actionId"],
            "classId": class_id,
            "tMs": t_ms,
        }
