"""离线回放：按媒体时间把录像裁剪帧送入预览会话，方便无摄像头联调。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from backend import evaluation, store
from backend.sessions import SessionService
from camera import crop_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description="无摄像头回放联调")
    parser.add_argument("--project", required=True, help="项目 ID")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", help="录像路径")
    inputs.add_argument("--compare", type=Path, help="带预期动作时间窗的独立录像清单")
    parser.add_argument("--version", help="仅预览指定版本，不修改已启用模型")
    parser.add_argument("--root", default="projects", help="项目根目录")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示全部")
    args = parser.parse_args(argv)
    if args.compare:
        if not args.version:
            parser.error("--compare 需要 --version 指定候选版本")
        try:
            report = evaluation.compare(args.project, args.version, args.compare, root=args.root)
        except (OSError, ValueError, store.ProjectError) as exc:
            print(f"复测失败：{exc}")
            return 2
        for version, info in report["versions"].items():
            print(version, info["totals"])
        print(report["reportPath"])
        return 0

    try:
        project = store.load_project(args.project, root=args.root)
    except store.ProjectError as exc:
        print(f"项目不可用：{exc}")
        return 2

    capture = cv2.VideoCapture(args.video, cv2.CAP_FFMPEG)
    if not capture.isOpened():
        print(f"无法打开录像：{args.video}")
        return 2

    names = {item["actionId"]: item["name"] for item in project["actions"]}
    service = SessionService(root=args.root)
    try:
        session_id = service.start_session(args.project, "replay", "preview", version_id=args.version)
    except store.ProjectError as exc:
        capture.release()
        print(f"无法开始会话：{exc}")
        return 2

    frames = 0
    events = 0
    try:
        frame_id = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            frame_id += 1
            frames += 1
            t_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            crop = crop_frame(bgr, project["roi"])
            result = service.submit_frame(session_id, frame_id, t_ms, crop)
            for event in result["events"]:
                events += 1
                action = names.get(event["actionId"], event["actionId"])
                print(f"[{frame_id}] {event['classId']} -> {action}: {event['launch']['result']}")
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        capture.release()
        service.stop_session(session_id)

    summary = service.get_performance(session_id)
    print(
        f"帧数 {summary['count']}，P50 {summary['p50Ms']} ms，P95 {summary['p95Ms']} ms，"
        f"约 {summary['ratePerSec']} 次/秒，事件 {events} 条"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
