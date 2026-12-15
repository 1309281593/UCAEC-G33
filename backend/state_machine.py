"""稳定判定状态机（README §5.1 起步规则）。

单帧需同时满足最高分门槛与领先幅度，才进入候选；同一候选连续 3 帧才确认稳定，
相邻提交间隔超过 250 ms 时重新计数。稳定状态在低置信帧期间保持不变。
"""

from __future__ import annotations

CONFIDENCE_THRESHOLD = 0.80
MARGIN_THRESHOLD = 0.15
STABLE_FRAMES = 3
MAX_GAP_MS = 250.0


class StabilityFilter:
    def __init__(self, *, confidence=CONFIDENCE_THRESHOLD, margin=MARGIN_THRESHOLD,
                 stable_frames=STABLE_FRAMES, max_gap_ms=MAX_GAP_MS):
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence 必须在 [0, 1] 内")
        if not 0.0 <= margin <= 1.0:
            raise ValueError("margin 必须在 [0, 1] 内")
        if not isinstance(stable_frames, int) or stable_frames < 1:
            raise ValueError("stable_frames 必须是正整数")
        if max_gap_ms <= 0:
            raise ValueError("max_gap_ms 必须为正数")

        self._confidence = float(confidence)
        self._margin = float(margin)
        self._stable_frames = stable_frames
        self._max_gap = float(max_gap_ms)
        self.reset()

    def reset(self):
        self._stable = None
        self._candidate = None
        self._count = 0
        self._last_ms = None
        self._since = None

    @property
    def stable_class_id(self):
        return self._stable

    def update(self, t_ms, class_id, score, margin):
        """输入一帧预测，返回 ``stableClassId``（None 表示 UNCERTAIN）等字段。"""
        t_ms = float(t_ms)
        score = float(score)
        margin = float(margin)
        previous = self._stable

        if class_id is not None and score >= self._confidence and margin >= self._margin:
            delta = None if self._last_ms is None else t_ms - self._last_ms
            if self._candidate == class_id and delta is not None and 0 <= delta <= self._max_gap:
                self._count += 1
            else:
                self._candidate = class_id
                self._count = 1
                self._since = t_ms
        else:
            self._candidate = None
            self._count = 0
            self._since = None

        self._last_ms = t_ms
        if self._candidate is not None and self._count >= self._stable_frames:
            self._stable = self._candidate

        return {
            "stableClassId": self._stable,
            "stableChanged": self._stable != previous,
            "candidateClassId": self._candidate,
            "candidateFrames": self._count,
            "candidateStartMs": self._since,
            "confirmed": self._count >= self._stable_frames,
            "uncertain": self._candidate is None,
        }
