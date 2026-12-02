"""One camera reader shared by preview, recording and inference."""

import math
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


FULL_FRAME = (0.0, 0.0, 1.0, 1.0)


def pixel_bounds(shape, roi=FULL_FRAME):
    """Convert normalized (left, top, right, bottom) to half-open pixel bounds."""
    left, top, right, bottom = roi
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("取景框必须在 [0, 1] 内，且宽高大于零")
    height, width = shape[:2]
    return (math.floor(left * width), math.floor(top * height),
            math.ceil(right * width), math.ceil(bottom * height))


def crop_frame(bgr, roi=FULL_FRAME):
    left, top, right, bottom = pixel_bounds(bgr.shape, roi)
    crop = bgr[top:bottom, left:right]
    crop.setflags(write=False)
    return crop


@dataclass(frozen=True)
class Frame:
    frame_id: int
    t_ms: int
    bgr: np.ndarray


class CameraStream:
    def __init__(self, device_id, *, mirror=False):
        self._mirror = mirror
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._latest = None
        self._error = None
        self._thread = threading.Thread(target=self._read, args=(device_id,),
                                        name="camera-capture", daemon=True)

    def _read(self, device_id):
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
        try:
            for backend in backends:
                if self._stop.is_set():
                    return
                capture = cv2.VideoCapture(device_id, backend)
                try:
                    if not capture.isOpened():
                        continue
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    frame_id = 0
                    while not self._stop.is_set():
                        ok, image = capture.read()
                        t_ms = time.monotonic_ns() // 1_000_000
                        if not ok or image is None:
                            if frame_id:
                                raise RuntimeError("摄像头取帧中断，请检查设备连接")
                            break
                        if self._mirror:
                            image = cv2.flip(image, 1)
                        image.setflags(write=False)
                        frame_id += 1
                        with self._changed:
                            self._latest = Frame(frame_id, t_ms, image)
                            self._changed.notify_all()
                finally:
                    capture.release()
            if not self._stop.is_set():
                raise RuntimeError(f"无法读取摄像头 {device_id}，请检查编号、相机权限和设备占用")
        except Exception as exc:
            with self._changed:
                self._error = exc
                self._changed.notify_all()

    def wait_for_frame(self, after_id=0, timeout=3.0):
        """Return the newest frame newer than after_id. Slow readers skip stale frames."""
        with self._changed:
            def ready():
                return (self._stop.is_set() or self._error is not None or
                        (self._latest is not None and self._latest.frame_id > after_id))

            if not self._changed.wait_for(ready, timeout):
                raise TimeoutError("等待新的摄像头画面超时")
            if self._error is not None:
                raise RuntimeError(str(self._error)) from self._error
            if self._stop.is_set():
                raise RuntimeError("摄像头已关闭")
            return self._latest

    def _close(self):
        self._stop.set()
        with self._changed:
            self._changed.notify_all()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise TimeoutError("驱动尚未释放摄像头，请稍后重试关闭")


_device_lock = threading.Lock()
_active = None


def open_camera(device_id=0, *, mirror=False):
    """Open one device and wait for a first valid frame. Call outside the UI thread."""
    global _active
    with _device_lock:
        if _active is not None:
            raise RuntimeError("摄像头已打开，请共用现有采集流，或先关闭再切换设备")
        stream = CameraStream(device_id, mirror=mirror)
        stream._thread.start()
        _active = stream
        try:
            stream.wait_for_frame(timeout=10)
        except BaseException:
            stream._close()
            _active = None
            raise
        return stream


def close_camera():
    global _active
    with _device_lock:
        if _active is not None:
            _active._close()
            _active = None
