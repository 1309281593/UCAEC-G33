"""Record on a media clock and export timestamped, cropped JPEG groups."""

import json
import math
import tempfile
from pathlib import Path

import cv2

from .stream import FULL_FRAME, crop_frame, pixel_bounds


BASE_LABELS = ("THUMB_UP", "BOOK_CLOSED", "BOOK_OPEN", "IDLE")
LABELS = BASE_LABELS + ("CUP_OPEN", "CUP_CLOSED", "GESTURE_6", "GESTURE_2", "GESTURE_1")
SPLITS = ("train", "val", "test")


def record_clip(stream, path, seconds=5.0, fps=30, on_frame=None, *, stop_event=None):
    """Record MJPEG AVI. For manual recording, pass seconds=None and set stop_event to save."""
    path = Path(path)
    if path.suffix.lower() != ".avi":
        raise ValueError("原始录像的输出扩展名应为 .avi")
    if seconds is None and stop_event is None:
        raise ValueError("手动录像需要提供停止事件")
    if (seconds is not None and (not math.isfinite(seconds) or seconds <= 0)
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError("录像时长和帧率必须为正数")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "recording.avi"
        # Start on a fresh capture even if the caller spent time selecting the ROI.
        first = stream.wait_for_frame()
        try:
            previous = stream.wait_for_frame(first.frame_id)
        except EOFError:
            previous = first
        height, width = previous.bgr.shape[:2]
        writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        try:
            if not writer.isOpened():
                raise OSError("无法创建 MJPEG 录像，请检查输出目录和 OpenCV 编码支持")
            start_ms = previous.t_ms
            total = None if seconds is None else math.ceil(seconds * fps)
            index = 0
            while total is None or index < total:
                if stop_event is not None and stop_event.is_set():
                    if index == 0:
                        writer.write(previous.bgr)
                    break
                if on_frame is not None:
                    on_frame(previous, (previous.t_ms - start_ms) / 1000)
                try:
                    current = stream.wait_for_frame(previous.frame_id)
                except EOFError:
                    # 文件源自然结束时保留最后一帧，并正常封装、登记已录制的片段。
                    writer.write(previous.bgr)
                    break
                if current.bgr.shape != previous.bgr.shape:
                    raise RuntimeError("摄像头帧尺寸发生变化，请重新录制")
                # Preserve elapsed time even when capture frequency differs from AVI fps.
                elapsed_ms = current.t_ms - start_ms
                next_index = math.ceil(elapsed_ms * fps / 1000)
                if total is not None:
                    next_index = min(next_index, total)
                while index < next_index:
                    writer.write(previous.bgr)
                    index += 1
                previous = current
        finally:
            writer.release()
        if path.exists():
            raise FileExistsError(path)
        pending.rename(path)
    return path


def export_clip(video, output, *, clip_id, label=None, split="train", roi=FULL_FRAME,
                start_ms=0, end_ms=None, sample_hz=6):
    """Export [start_ms, end_ms) in original media time to a new directory."""
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise ValueError("clipId 不能为空")
    if split not in SPLITS or (label not in LABELS and not (split == "test" and label is None)):
        raise ValueError("请指定有效的集合和类别；未标注的回放片段使用 test")
    if not math.isfinite(sample_hz) or sample_hz <= 0:
        raise ValueError("抽帧频率必须为正数")
    if not math.isfinite(start_ms) or start_ms < 0 or (
        end_ms is not None and (not math.isfinite(end_ms) or end_ms <= start_ms)
    ):
        raise ValueError("选段需要满足 0 ≤ 起点 < 终点")
    pixel_bounds((1, 1), roi)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise OSError(f"无法解码视频 {video}")
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            group = Path(tmp) / "group"
            group.mkdir()
            records = []
            index = -1
            next_sample = 0
            last_ms = -1.0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                index += 1
                t_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(t_ms) or t_ms < 0 or (index and t_ms <= last_ms):
                    raise ValueError(f"源帧 {index} 的媒体时间无效，请检查视频时间戳")
                last_ms = t_ms
                if end_ms is not None and t_ms >= end_ms - 1e-6:
                    break
                # Use slots anchored to the selected start. Skip missed slots without duplicating frames.
                slot = math.floor((t_ms - start_ms + 1e-6) * sample_hz / 1000)
                if slot < next_sample:
                    continue
                next_sample = slot + 1
                filename = f"{index:08d}.jpg"
                encoded, jpeg = cv2.imencode(".jpg", crop_frame(image, roi),
                                             [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not encoded:
                    raise OSError(f"源帧 {index} 的 JPEG 编码失败")
                (group / filename).write_bytes(jpeg.tobytes())
                records.append({"fileName": filename, "clipId": clip_id, "frameId": f"{clip_id}:{index}",
                                "tMs": round(t_ms, 3), "label": label, "split": split})
            if not records:
                raise ValueError("选段内没有可导出的帧，请检查视频和起止时间")
            (group / "manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
            group.rename(output)
    finally:
        capture.release()
    return output / "manifest.json"
