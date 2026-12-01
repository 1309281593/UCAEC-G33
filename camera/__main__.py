"""Standalone collection until the desktop UI is ready: python -m camera --help."""

import argparse
import json
import sys
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import FULL_FRAME, close_camera, export_clip, open_camera, record_clip
from .stream import pixel_bounds
from .video import BASE_LABELS, LABELS, SPLITS


WINDOW = "Teachable Reality - Camera"


class UserQuit(Exception):
    pass


def show(image, message):
    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(image, message, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, image)
    key = cv2.waitKey(10) & 0xff
    if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise UserQuit
    return key


def show_roi(frame, roi, message):
    image = frame.bgr.copy()
    left, top, right, bottom = pixel_bounds(image.shape, roi)
    cv2.rectangle(image, (left, top), (right - 1, bottom - 1), (45, 215, 100), 2)
    return show(image, message)


def prepare_take(stream, roi, take):
    frame_id = 0
    while True:
        frame = stream.wait_for_frame(frame_id)
        frame_id = frame.frame_id
        key = show_roi(frame, roi, f"{take}   SPACE record   R select ROI   ESC quit")
        if key == ord(" "):
            return roi
        if key == ord("r"):
            x, y, w, h = cv2.selectROI(WINDOW, frame.bgr, showCrosshair=True, fromCenter=False)
            if w and h:
                height, width = frame.bgr.shape[:2]
                roi = (x / width, y / height, (x + w) / width, (y + h) / height)
                print("原帧归一化取景框", *roi, flush=True)


def keep_take(manifest):
    records = json.loads(manifest.read_text(encoding="utf-8"))
    samples = [records[0], records[len(records) // 2], records[-1]]
    thumbnails = []
    for sample in samples:
        data = (manifest.parent / sample["fileName"]).read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        scale = min(200 / w, 160 / h)
        tile = np.zeros((160, 200, 3), np.uint8)
        resized = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))))
        tile[:resized.shape[0], :resized.shape[1]] = resized
        thumbnails.append(tile)
    sheet = cv2.copyMakeBorder(np.hstack(thumbnails), 32, 0, 0, 0, cv2.BORDER_CONSTANT)
    while True:
        key = show(sheet, f"{records[0]['label']}   ENTER save   R retake   ESC quit")
        if key in (10, 13):
            return True
        if key == ord("r"):
            return False


def collect(stream, args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    roi = tuple(args.roi)
    pixel_bounds((1, 1), roi)
    print("每类录两段，每段 5 秒。摆好姿势后按空格，全程保持，查看首、中、末三张后按回车保存。"
          "按 R 可框选原画面或在复核时重录，Esc 退出，已保存的片段可续录。", flush=True)
    for label in BASE_LABELS:
        for take in range(1, 3):
            name = f"{label}-{take:02}"
            target = root / name
            if target.exists():
                settings = json.loads((target / "clip.json").read_text(encoding="utf-8"))
                if settings["split"] != args.split or not (target / "images" / "manifest.json").is_file():
                    raise ValueError(f"{target} 与当前采集设置不符，请检查目录或更换输出位置")
                roi = settings["roi"]
                print(f"已有 {name}，继续下一段")
                continue
            clip_id = f"{name}-{uuid.uuid4().hex}"
            while True:
                roi = prepare_take(stream, roi, name)
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    folder = Path(temp) / "take"
                    folder.mkdir()
                    video = folder / f"{clip_id}.avi"

                    def preview(frame, elapsed):
                        show_roi(frame, roi, f"REC   {name}   {max(0, 5 - elapsed):.1f} s")

                    record_clip(stream, video, on_frame=preview)
                    manifest = export_clip(video, folder / "images", clip_id=clip_id,
                                           label=label, split=args.split, roi=roi)
                    if not keep_take(manifest):
                        continue
                    settings = {"video": video.name, "clipId": clip_id, "split": args.split, "roi": roi}
                    (folder / "clip.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
                    folder.rename(target)
                print(f"已保存 {target}", flush=True)
                break
    print(f"四类采集完成：{root.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="成员丁的采集与抽帧工具")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="打开摄像头并检查实际帧")
    guided = commands.add_parser("collect", help="按提示录制基础四类，每类两段")
    record = commands.add_parser("record", help="录一段原始 AVI，适合动作回放")
    export = commands.add_parser("export", help="从原视频按媒体时间选段，导出 JPEG 与清单")
    for sub in (check, guided, record):
        sub.add_argument("--device", type=int, default=0, help="摄像头编号（默认 0）")
    for sub in (guided, export):
        sub.add_argument("--roi", type=float, nargs=4, default=FULL_FRAME,
                         metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="原帧归一化取景框")
    guided.add_argument("--output", type=Path, default=Path("fixtures/local/quick-train"))
    guided.add_argument("--split", choices=("train", "val"), default="train")
    record.add_argument("path", type=Path)
    record.add_argument("--seconds", type=float, default=5.0)
    export.add_argument("video", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--clip-id", help="同一原视频的各选段须使用同一编号，默认取视频文件名主干")
    export.add_argument("--label", choices=LABELS)
    export.add_argument("--split", choices=SPLITS, default="train")
    export.add_argument("--start-ms", type=float, default=0)
    export.add_argument("--end-ms", type=float)
    export.add_argument("--sample-hz", type=float, default=6)
    args = parser.parse_args()
    try:
        if args.command == "export":
            manifest = export_clip(args.video, args.output, clip_id=args.clip_id or args.video.stem,
                                   label=args.label, split=args.split, roi=args.roi,
                                   start_ms=args.start_ms, end_ms=args.end_ms, sample_hz=args.sample_hz)
            print(manifest.resolve())
            return 0
        stream = open_camera(args.device)
        try:
            if args.command == "check":
                frame = stream.wait_for_frame()
                h, w = frame.bgr.shape[:2]
                print(f"摄像头 {args.device}：{w} x {h}，BGR {frame.bgr.dtype}，帧号 {frame.frame_id}")
            elif args.command == "record":
                print(record_clip(stream, args.path, args.seconds).resolve())
            else:
                try:
                    collect(stream, args)
                finally:
                    cv2.destroyAllWindows()
        finally:
            close_camera()
    except (UserQuit, KeyboardInterrupt):
        print("已结束采集。")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"采集失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
