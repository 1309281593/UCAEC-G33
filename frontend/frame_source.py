"""摄像头与录像两种帧源，向界面提供同一份 ``camera.Frame``。

摄像头直接复用丁的采集模块（一次采集共享给预览、录制和推理）。录像帧源按媒体
时间原速回放，帧号与时间戳满足 README §5.3 的约定，因此录制、裁剪和实时推理的
代码在两种来源上完全一致。
"""

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from camera import Frame, close_camera, open_camera


class SourceFinished(EOFError):
    """录像播放到片尾。"""


@dataclass(frozen=True)
class SourceInfo:
    kind: str
    label: str
    width: int
    height: int
    live: bool
    duration_ms: int = 0

    def describe(self) -> str:
        mode = "实时" if self.live else "录像回放"
        return f"{self.label} · {self.width}×{self.height} · {mode}"


class CameraSource:
    """丁的摄像头采集流的薄包装。"""

    kind = "camera"
    live = True

    def __init__(self, device_id: int = 0, *, mirror: bool = True):
        self.device_id = device_id
        self.mirror = mirror
        self._stream = None
        self._size = (0, 0)

    def start(self) -> "CameraSource":
        self._stream = open_camera(self.device_id, mirror=self.mirror)
        frame = self._stream.wait_for_frame()
        self._size = (frame.bgr.shape[1], frame.bgr.shape[0])
        return self

    def wait_for_frame(self, after_id: int = 0, timeout: float = 3.0) -> Frame:
        if self._stream is None:
            raise RuntimeError("摄像头尚未打开")
        return self._stream.wait_for_frame(after_id, timeout)

    def info(self) -> SourceInfo:
        return SourceInfo(self.kind, f"摄像头 {self.device_id}", *self._size, True)

    def close(self) -> None:
        if self._stream is not None:
            self._stream = None
            close_camera()


class VideoSource:
    """按媒体时间回放的录像帧源。

    接口与 ``camera.CameraStream`` 一致（``wait_for_frame(after_id)``），因此录制与
    推理代码无需区分来源。``t_ms`` 取解码帧在原视频中的媒体时间。
    """

    kind = "video"
    live = False

    def __init__(self, path: Path, *, speed: float = 1.0, flip: bool = False):
        self.path = Path(path)
        if speed <= 0:
            raise ValueError("回放速度必须大于零")
        self.speed = float(speed)
        self.flip = flip
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._latest: Optional[Frame] = None
        self._error: Optional[Exception] = None
        self._finished = False
        self._size = (0, 0)
        self._fps = 0.0
        self._duration_ms = 0
        self._thread = threading.Thread(target=self._read, name="video-source", daemon=True)

    # --- 生命周期 ---
    def start(self) -> "VideoSource":
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到录像：{self.path}")
        capture = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        try:
            if not capture.isOpened():
                raise OSError(f"无法解码录像 {self.path.name}")
            self._fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
            frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0.0
            self._duration_ms = int(round(frames * 1000.0 / self._fps)) if frames > 0 else 0
        finally:
            capture.release()
        self._thread.start()
        self.wait_for_frame(0, timeout=10)
        return self

    def _read(self) -> None:
        capture = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        try:
            if not capture.isOpened():
                raise OSError(f"无法解码录像 {self.path.name}")
            started = time.monotonic()
            index = 0
            fallback_ms = -1.0
            while not self._stop.is_set():
                ok, image = capture.read()
                if not ok or image is None:
                    break
                index += 1
                media_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if not math.isfinite(media_ms) or media_ms < 0 or media_ms <= fallback_ms:
                    media_ms = 0.0 if index == 1 else fallback_ms + 1000.0 / self._fps
                fallback_ms = media_ms
                if self.flip:
                    image = cv2.flip(image, 1)
                image.setflags(write=False)
                frame = Frame(index, int(round(media_ms)), image)
                # 按媒体时间配速，慢机器丢帧而不改变时间轴。
                target = started + (media_ms / 1000.0) / self.speed
                remaining = target - time.monotonic()
                if remaining > 0 and self._stop.wait(remaining):
                    return
                with self._changed:
                    self._latest = frame
                    if index == 1:
                        self._size = (image.shape[1], image.shape[0])
                    self._changed.notify_all()
            with self._changed:
                self._finished = not self._stop.is_set()
                self._changed.notify_all()
        except BaseException as exc:  # 线程内异常通过 wait_for_frame 抛给界面
            with self._changed:
                self._error = exc
                self._changed.notify_all()
        finally:
            capture.release()

    # --- 取帧 ---
    def wait_for_frame(self, after_id: int = 0, timeout: float = 3.0) -> Frame:
        with self._changed:
            def ready():
                return (self._stop.is_set() or self._error is not None or self._finished or
                        (self._latest is not None and self._latest.frame_id > after_id))

            if not self._changed.wait_for(ready, timeout):
                raise TimeoutError("等待录像下一帧超时")
            if self._error is not None:
                raise RuntimeError(str(self._error)) from self._error
            if self._latest is not None and self._latest.frame_id > after_id:
                return self._latest
            if self._finished:
                raise SourceFinished("录像已播放结束")
            if self._stop.is_set():
                raise RuntimeError("录像已关闭")
            return self._latest

    def info(self) -> SourceInfo:
        return SourceInfo(self.kind, self.path.name, *self._size, False, self._duration_ms)

    def close(self) -> None:
        self._stop.set()
        with self._changed:
            self._changed.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


def open_source(kind: str, *, device_id: int = 0, path: Optional[Path] = None,
                mirror: bool = True, speed: float = 1.0):
    """按开发入口的选择打开帧源。在调用方的工作线程里执行。"""
    if kind == "camera":
        return CameraSource(device_id, mirror=mirror).start()
    if kind == "video":
        if path is None:
            raise ValueError("请选择录像文件")
        return VideoSource(path, speed=speed).start()
    raise ValueError(f"未知的帧源类型：{kind}")
