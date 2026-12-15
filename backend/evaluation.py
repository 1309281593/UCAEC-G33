"""按同一组独立录像和期望时间窗对比两个版本，不切换项目、不写入回标事件。"""

import json
import math
from datetime import datetime
from pathlib import Path

import cv2

from backend import store
from backend.jsonio import write_json
from backend.sessions import SessionService
from camera import crop_frame


def match_events(expected, events):
    """按触发时刻，优先匹配最早结束的同动作时间窗。额外事件均计入误触。"""
    remaining = sorted(expected, key=lambda item: item["endMs"])
    hits, extras = [], []
    for event in sorted(events, key=lambda item: item["tMs"]):
        match = next((item for item in remaining
                      if item["actionId"] == event["actionId"]
                      and item["startMs"] <= event["tMs"] <= item["endMs"]), None)
        if match is None:
            extras.append(event)
        else:
            remaining.remove(match)
            hits.append(event)
    return {"expected": len(expected), "hits": len(hits), "falseTriggers": len(extras),
            "misses": len(remaining), "matched": hits, "unexpected": extras, "missed": remaining}


def _validate_cases(manifest, project):
    cases = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("复测清单应包含至少一条录像")
    actions = {item["actionId"] for item in project["actions"]}
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get("video"), str)
                or not isinstance(case.get("expected"), list)):
            raise ValueError("每条录像需要 video 和 expected，纯负例请填写空数组")
        path = manifest.parent / case["video"]
        if not path.is_file():
            raise ValueError(f"未找到复测录像：{path}")
        for item in case["expected"]:
            if not isinstance(item, dict) or item.get("actionId") not in actions:
                raise ValueError(f"动作 ID 无效：{item}")
            bounds = (item.get("startMs"), item.get("endMs"))
            if (not all(type(v) in (float, int) and math.isfinite(v) for v in bounds)
                    or not 0 <= bounds[0] < bounds[1]):
                raise ValueError(f"期望时间窗无效：{item}")
    return cases


def _replay(sessions, project, version, path, expected):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    sid, events, index, last_ms = None, [], 0, -100
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开录像：{path}")
        sid = sessions.start_session(project["projectId"], "replay", "preview", version_id=version)
        while True:
            ok, image = capture.read()
            if not ok:
                break
            index += 1
            ms = round(capture.get(cv2.CAP_PROP_POS_MSEC))
            if ms - last_ms < 100:
                continue
            last_ms = ms
            result = sessions.submit_frame(sid, index, ms, crop_frame(image, project["roi"]))
            events.extend({"actionId": e["actionId"], "tMs": e["tMs"], "frameId": index}
                          for e in result["events"])
        if index == 0 or index < int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"录像没有完整解码：{path}")
        if index > 1 and last_ms <= 0:
            raise ValueError(f"录像媒体时钟无效：{path}")
        if any(item["startMs"] > last_ms for item in expected):
            raise ValueError(f"期望动作超出回放范围：{path}")
        return {"lastSampleMs": last_ms, "frames": sessions.get_session(sid)["frames"],
                **match_events(expected, events)}
    finally:
        capture.release()
        if sid:
            sessions.stop_session(sid)


def compare(project_id, candidate, manifest, *, root=None, model_dir=None, results_dir=None):
    project = store.load_project(project_id, root=root)
    active = project["activeVersion"]
    if not active or not candidate or active == candidate:
        raise ValueError("请先启用基准模型，再选择另一个版本进行对比")
    manifest = Path(manifest).resolve()
    cases = _validate_cases(manifest, project)
    sessions = SessionService(root=root, model_dir=model_dir, evaluation=True)
    report = {"projectId": project_id, "baseline": active, "candidate": candidate,
              "roi": project["roi"], "rules": project["rules"], "versions": {}}
    for version in (active, candidate):
        clips = []
        for case in cases:
            outcome = _replay(sessions, project, version, manifest.parent / case["video"], case["expected"])
            if store.load_project(project_id, root=root) != project:
                raise store.ProjectError("项目已变化，请重新对比")
            clips.append({"video": case["video"], "windows": case["expected"], **outcome})
        totals = {key: sum(clip[key] for clip in clips)
                  for key in ("expected", "hits", "falseTriggers", "misses")}
        report["versions"][version] = {"totals": totals, "clips": clips}
    directory = Path(results_dir) if results_dir else Path(__file__).resolve().parents[1] / "results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{project_id}_compare_{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    write_json(path, report)
    return {"reportPath": str(path), **report}
