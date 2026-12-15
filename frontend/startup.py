"""把随客户端提供的演示模型安装到可编辑的项目目录。"""

import shutil
import tempfile
from pathlib import Path

from backend import store, versions

from . import paths


SHOWCASE_ID = "prj_5bf02bf276b0"


def load_showcase():
    source = paths.resource_root() / "models" / "showcase"
    project = store.load_project(SHOWCASE_ID, root=source)
    versions.check_preview(project, project["activeVersion"], root=source,
                           model_dir=paths.models_dir())
    return source, project


def install_showcase(root: Path) -> None:
    """只在项目不存在时安装。用户保存的模型、规则、样本都保留。"""
    target = root / SHOWCASE_ID
    if target.exists():
        return

    source, _ = load_showcase()
    root.mkdir(parents=True, exist_ok=True)
    # 复制完成后一次性发布，防止中断或同时开两个窗口留下半个项目。
    with tempfile.TemporaryDirectory(dir=root, prefix=".showcase-") as tmp:
        staged = Path(tmp) / SHOWCASE_ID
        shutil.copytree(source / SHOWCASE_ID, staged)
        try:
            staged.rename(target)
        except FileExistsError:
            if not target.is_dir():
                raise
