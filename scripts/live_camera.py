"""实时摄像头识别预览：显示稳定类别、置信度与触发事件。

用法：
    .venv\\Scripts\\python.exe scripts\\live_camera.py --project prj_xxxxxxxxxxxx
默认 preview 模式，只记录事件不启动程序；加 --control 才会真正启动绑定的程序。
按 Esc 或 q 退出。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from backend import store
from backend.sessions import SessionService
from camera import close_camera, crop_frame, open_camera
from camera.stream import pixel_bounds

WINDOW = "Teachable Reality - Live"


def main(argv=None):
    parser = argparse.ArgumentParser(description="实时摄像头识别预览")
    parser.add_argument("--project", required=True, help="项目 ID")
    parser.add_argument("--device", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--control", action="store_true", help="实控模式，真正启动绑定程序")
    parser.add_argument("--root", type=Path, help="项目根目录")
    args = parser.parse_args(argv)

    project = store.load_project(args.project, root=args.root)
    names = {category["classId"]: category["name"] for category in project["categories"]}
    roi = tuple(project["roi"])

    service = SessionService(root=args.root)
    session_id = service.start_session(args.project, "camera", "control" if args.control else "preview")
    stream = open_camera(args.device)
    last_id = 0
    events = []
    print(f"已启动：{project['name']}，模式 {'control' if args.control else 'preview'}，按 Esc 退出", flush=True)
    try:
        while True:
            frame = stream.wait_for_frame(last_id, timeout=5)
            last_id = frame.frame_id
            result = service.submit_frame(
                session_id, frame.frame_id, frame.t_ms, crop_frame(frame.bgr, roi),
            )

            image = frame.bgr.copy()
            left, top, right, bottom = pixel_bounds(image.shape, roi)
            cv2.rectangle(image, (left, top), (right - 1, bottom - 1), (45, 215, 100), 2)
            stable = names.get(result["stableClassId"], "UNCERTAIN")
            top1 = names.get(result["top1ClassId"], "-")
            cv2.rectangle(image, (0, 0), (image.shape[1], 66), (20, 20, 20), -1)
            cv2.putText(image, f"{stable}   ({top1} {result['score']:.2f})", (8, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, f"candidate {result['candidateFrames']}   "
                               f"{result['latencyMs']:.0f} ms   ESC quit", (8, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            for event in result["events"]:
                events.append(event)
                label = names.get(event["classId"], event["classId"])
                print(f"[事件] {label}  {event['launch']['result']}  "
                      f"@ {event['tMs'] / 1000:.1f}s", flush=True)

            cv2.imshow(WINDOW, image)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        performance = service.get_performance(session_id)
    finally:
        service.stop_session(session_id)
        close_camera()
        cv2.destroyAllWindows()

    print("性能:", json.dumps(performance, ensure_ascii=False))
    print("事件数:", len(events))
    return 0


if __name__ == "__main__":
    sys.exit(main())
