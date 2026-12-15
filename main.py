"""Teachable Reality 客户端统一入口。

从项目根目录运行::

    python main.py                     # 摄像头 0，自动连接
    python main.py --source video --video fixtures/test-videos/thumb-up-label.avi
    python main.py --check             # 只打印环境、依赖、模型与后端自检结果
    python main.py --no-connect        # 打开窗口但不自动连帧源

界面、采集和后端三个模块共用这一个入口（README §8）。
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_VIDEO = ROOT / "fixtures" / "test-videos" / "thumb-up-label.avi"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="现场自定义手势与动作控制系统")
    parser.add_argument("--source", choices=("camera", "video"), default="camera",
                        help="启动时使用的帧源：摄像头或录像文件")
    parser.add_argument("--video", type=Path, nargs="?", const=DEFAULT_VIDEO,
                        help="录像帧源的文件；--source video 且自动连接时省略则该用竖拇指测试片")
    parser.add_argument("--device", type=int, default=0, help="摄像头编号（默认 0）")
    parser.add_argument("--projects", type=Path,
                        help="项目根目录，默认仓库内 projects/ 或发布目录下 data/")
    parser.add_argument("--model-dir", type=Path,
                        help="SavedModel 目录，默认 models/mobilenetv3-small/")
    parser.add_argument("--no-connect", action="store_true", help="打开窗口后不自动连接帧源")
    parser.add_argument("--check", action="store_true", help="打印依赖、资源与后端自检结果")
    return parser.parse_args(argv)


def _version(module_name: str) -> str:
    try:
        module = __import__(module_name)
    except Exception as exc:
        return f"缺失（{type(exc).__name__}，{exc}）"
    return getattr(module, "__version__", "已安装")


def diagnostics(args: argparse.Namespace) -> int:
    from frontend.paths import app_dir, data_root, demo_programs_dir, models_dir, resource_root

    print("Teachable Reality 客户端自检")
    print(f"  解释器      : {sys.version.split()[0]} ({sys.executable})")
    dependencies = {name: _version(name) for name in ("PySide6", "cv2", "numpy", "tensorflow", "keras")}
    for name, version in dependencies.items():
        print(f"  {name:<12}: {version}")
    print(f"  资源根      : {resource_root()}")
    print(f"  运行根      : {app_dir()}")

    model_dir = Path(args.model_dir) if args.model_dir else models_dir()
    saved_model = model_dir / "saved_model.pb"
    state = "（saved_model.pb 存在）" if saved_model.is_file() else "（缺失 SavedModel）"
    print(f"  本地模型    : {model_dir} {state}")
    programs = sorted(path.name for path in demo_programs_dir().glob("*.exe")) \
        if demo_programs_dir().is_dir() else []
    print(f"  示例程序    : {', '.join(programs) if programs else '（请运行 scripts/build-demos.ps1）'}")
    print(f"  项目根目录  : {Path(args.projects) if args.projects else data_root()}")
    if any(version.startswith("缺失") for version in dependencies.values()):
        return 2
    try:
        import numpy as np
        from backend.features import Backbone, IMAGE_SIZE

        batch = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
        backbone = Backbone(model_dir)
        features = backbone(batch)
        if features.ndim != 2 or features.shape[0] != 1 or not np.isfinite(features).all():
            raise ValueError("特征输出异常")
        print(f"  骨干前向    : 通过，输出 {features.shape}")
    except Exception as exc:
        print(f"  骨干前向    : 失败（{exc}）")
        return 2

    if not args.projects and not args.model_dir:
        try:
            from backend.inference import InferenceEngine
            from frontend.startup import load_showcase

            source, demo = load_showcase()
            engine = InferenceEngine(demo["projectId"], demo["activeVersion"],
                                     root=source, backbone=backbone)
            try:
                engine.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
            finally:
                engine.close()
            print(f"  内置项目    : {demo['name']}  [{demo['activeVersion']}] "
                  f"{len(demo['rules'])} 条规则，推理通过")
        except Exception as exc:
            print(f"  内置项目    : 失败（{exc}）")
            return 2

    try:
        from frontend.service import DesktopService
    except Exception as exc:  # noqa: BLE001
        print(f"  界面模块    : 无法导入（{exc}）")
        return 2
    service = DesktopService(Path(args.projects) if args.projects else data_root(),
                             model_dir)
    projects = service.projects()
    print(f"  已有项目    : {len(projects)} 个")
    for item in projects[:5]:
        flag = item.get("activeVersion") or "未启用模型"
        print(f"      · {item['projectId']}  {item['name']}  [{flag}]")
    print(f"  帧源选择    : {args.source}" +
          (f" → {args.video}" if args.source == "video" else f" → 摄像头 {args.device}"))
    videos = ROOT / "fixtures" / "test-videos"
    clips = sorted(path.name for path in videos.glob("*")
                   if path.suffix.lower() in (".avi", ".mp4", ".mkv")) if videos.is_dir() else []
    print(f"  测试录像    : {len(clips)} 条（{videos}）")
    service.shutdown()
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.check:
        if getattr(sys, "frozen", False):
            # PyInstaller --windowed 没有终端，保留自检结果供现场排查。
            from contextlib import redirect_stdout, redirect_stderr
            from frontend.paths import app_dir

            with (app_dir() / "diagnostics.txt").open("w", encoding="utf-8") as log:
                with redirect_stdout(log), redirect_stderr(log):
                    return diagnostics(args)
        return diagnostics(args)

    try:
        from frontend.app import run
    except ImportError as exc:
        print(f"缺少界面依赖：{exc}\n请先执行：python -m pip install -r frontend/requirements.txt",
              file=sys.stderr)
        return 2

    video = args.video if args.source == "video" else None
    if args.source == "video" and video is None and not args.no_connect:
        video = DEFAULT_VIDEO  # --source video 省略 --video 时用竖拇指测试片
    if video is not None and not Path(video).is_file():
        print(f"找不到录像：{video}", file=sys.stderr)
        return 2
    return run(device_id=args.device, video=Path(video) if video else None,
               autoconnect=not args.no_connect, root=args.projects,
               model_dir=args.model_dir)


if __name__ == "__main__":
    sys.exit(main())
