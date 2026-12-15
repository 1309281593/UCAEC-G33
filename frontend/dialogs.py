"""界面用到的对话框：新建项目、动作、规则、选段标注与事件回标。

字段与限制和 ``backend.store`` 的校验一致：项目名 1~40 字、类别/动作名 1~20 字、
有序步骤 2~8 步且相邻不同、步骤时限 0.5~10 秒。界面先自检一遍，避免提交后被后端拒绝。
"""

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                              QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                              QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                              QScrollArea, QSlider, QStackedWidget, QVBoxLayout, QWidget, QSizePolicy)

from backend.overlays import DEFAULT_POSITION, EFFECTS, effect_id
from .overlays import PlacementPreview
from .clip import Clip, ClipReader
from .design import SelectBox, button, label as text_label
from .images import read_image
from .project import (MAX_PROJECT_NAME, MAX_SEQUENCE_STEPS, MAX_TEXT_NAME, MIN_SEQUENCE_STEPS,
                      MIN_STEP_TIMEOUT_MS, MAX_STEP_TIMEOUT_MS, RULE_TYPE_LABELS, class_name,
                      rule_problem, trainable_classes)

#: 纠正对话框里「不修改这一帧」的哨兵值。
SKIP = object()


def _localize(buttons: QDialogButtonBox, ok_text: str = "确定") -> QDialogButtonBox:
    """Qt 默认按钮是英文，统一改成本项目界面的中文文案。"""
    buttons.button(QDialogButtonBox.Ok).setText(ok_text)
    buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
    buttons.button(QDialogButtonBox.Cancel).setText("取消")
    return buttons


def _pixmap_from_bgr(bgr, width: int, height: int) -> QPixmap:
    image = QImage(bgr.data, bgr.shape[1], bgr.shape[0], bgr.strides[0],
                   QImage.Format_BGR888).copy()
    return QPixmap.fromImage(image).scaled(width, height, Qt.KeepAspectRatio,
                                           Qt.SmoothTransformation)


class NewProjectDialog(QDialog):
    def __init__(self, roi, parent=None, *, preset=True):
        super().__init__(parent)
        self.setWindowTitle("新建项目")
        self.setMinimumWidth(440)
        self._roi = tuple(roi)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(25, 24, 25, 22)
        layout.setSpacing(14)
        layout.addWidget(text_label("给项目起个名字", "title"))
        self.name = QLineEdit("课堂演示" if preset else "我的手势")
        self.name.setMaxLength(MAX_PROJECT_NAME)
        self.name.setPlaceholderText("项目名称")
        self.name.selectAll()
        layout.addWidget(self.name)
        self.preset = QCheckBox("课堂预设（翻开书本、竖起大拇指）")
        self.preset.setChecked(preset)
        layout.addWidget(self.preset)
        hint = text_label("", wrap=True)
        layout.addWidget(hint)

        def explain(active):
            hint.setText("已配好 AR 台灯、点赞和示例程序。请录制空闲、竖拇指、书合上和书摊开四类画面。" if active
                         else "项目自带空闲类别。你可以添加手势，再选择 AR 组件或本机程序。")
        self.preset.toggled.connect(explain)
        explain(preset)
        buttons = _localize(QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel),
                            "创建项目")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept(self) -> None:
        if not self.name.text().strip():
            QMessageBox.warning(self, "新建项目", "请填写项目名称")
            return
        self.accept()

    def payload(self) -> dict:
        return {"name": self.name.text().strip(), "roi": self._roi, "preset": self.preset.isChecked()}


class ActionDialog(QDialog):
    """选择画面反馈和可选的本机程序。"""

    def __init__(self, action: Optional[dict] = None, demo_dir: Optional[Path] = None, parent=None,
                 *, image=None):
        super().__init__(parent)
        self.setWindowTitle("响应动作")
        self.setMinimumWidth(540)
        action = action or {}
        self._action_id = action.get("actionId")
        self._demo_dir = demo_dir
        form = QFormLayout(self)
        form.setContentsMargins(22, 18, 22, 18)
        form.setVerticalSpacing(10)
        self.name = QLineEdit(action.get("name", ""))
        self.name.setMaxLength(MAX_TEXT_NAME)
        form.addRow("动作名称", self.name)

        self.overlay = SelectBox()
        self.overlay.addItem("不叠加，仅启动本机程序", "none")
        for key, name in EFFECTS.items():
            self.overlay.addItem(name, key)
        self.overlay.setCurrentIndex(self.overlay.findData(effect_id(action)))
        form.addRow("AR 组件", self.overlay)
        self.stage = PlacementPreview(image, action.get("overlayPosition", DEFAULT_POSITION))
        form.addRow(self.stage)
        self.instructions = text_label("", wrap=True)
        form.addRow(self.instructions)

        row = QHBoxLayout()
        self.program = QLineEdit(action.get("exePath", ""))
        self.program.setClearButtonEnabled(True)
        browse = QPushButton("浏览…")
        browse.clicked.connect(self._browse)
        row.addWidget(self.program, 1)
        row.addWidget(browse)
        form.addRow("本机程序", row)
        form.addRow(text_label("录像和摄像头预览均可显示 AR 组件。只有实控时才会启动程序。", wrap=True))
        buttons = _localize(QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel),
                            "保存动作")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.overlay.currentIndexChanged.connect(self._select_effect)
        self._select_effect()

    def _select_effect(self):
        center = self.frameGeometry().center()
        kind = self.overlay.currentData()
        active = kind in EFFECTS
        self.stage.select(kind)
        self.stage.setVisible(active)
        self.instructions.setVisible(active)
        self.instructions.setText("点击或拖动调整停车位置，赛车会停留片刻再驶离。" if kind == "car" else
                                  "点击或拖动调整位置。命中规则后启动，切换类别后恢复待机。" if kind in ("lamp", "fan") else
                                  "点击或拖动调整位置。命中规则后显示，切换类别后消失。")
        self.name.setPlaceholderText(EFFECTS.get(kind, "为动作起个名字"))
        self.program.setPlaceholderText("可选，留空只显示 AR 组件" if active else "选择本机程序")
        self.adjustSize()
        if self.isVisible():
            frame = self.frameGeometry()
            frame.moveCenter(center)
            screen = self.screen().availableGeometry()
            frame.moveTop(max(screen.top(), min(frame.top(), screen.bottom() - frame.height() + 1)))
            self.move(frame.topLeft())

    def _browse(self) -> None:
        start = self.program.text().strip()
        directory = str(Path(start).parent) if start else str(self._demo_dir or Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "选择要启动的程序", directory,
                                              "Windows 程序 (*.exe);;所有文件 (*)")
        if path:
            self.program.setText(path)
            if not self._action_id and self.overlay.currentData() == "none":
                self.overlay.setCurrentIndex(self.overlay.findData(effect_id({"exePath": path})))

    def _accept(self) -> None:
        payload = self.payload()
        program = payload["exePath"]
        if not program and payload["overlay"] == "none":
            QMessageBox.warning(self, "响应动作", "请选择一个 AR 组件或本机程序")
            return
        if not payload["name"]:
            QMessageBox.warning(self, "响应动作", "请填写动作名称")
            return
        if program and not Path(program).is_file():
            answer = QMessageBox.question(
                self, "响应动作", "该文件当前不存在，仍要保存这个绑定吗？")
            if answer != QMessageBox.Yes:
                return
        self.accept()

    def payload(self) -> dict:
        kind = self.overlay.currentData()
        payload = {"name": self.name.text().strip() or EFFECTS.get(kind, ""),
                   "exePath": self.program.text().strip(), "overlay": kind}
        if kind in EFFECTS:
            payload["overlayPosition"] = list(self.stage.position)
        if self._action_id:
            payload["actionId"] = self._action_id
        return payload


class RuleDialog(QDialog):
    """把类别（序列）绑定到动作，形成触发规则（README §1、§5.1）。"""

    def __init__(self, project: dict, rule: Optional[dict] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("触发规则")
        self.setMinimumSize(640, 480)
        self.project = project
        self._rule = rule
        self._original_id = (rule or {}).get("ruleId")

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.kind = SelectBox()
        for key, label in (("pose", "单姿态"), ("state_change", "状态变化"),
                           ("sequence", "有序步骤")):
            self.kind.addItem(label, key)
        if rule is not None:
            index = self.kind.findData(rule.get("type"))
            if index >= 0:
                self.kind.setCurrentIndex(index)
        self.kind.currentIndexChanged.connect(self._on_kind_changed)
        form.addRow("规则类型", self.kind)
        layout.addLayout(form)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_pose_page())
        self.stack.addWidget(self._build_state_page())
        self.stack.addWidget(self._build_sequence_page())
        layout.addWidget(self.stack, 1)

        tail = QFormLayout()
        self.action = SelectBox()
        for item in project.get("actions", []):
            self.action.addItem(item["name"], item["actionId"])
        if rule is not None:
            index = self.action.findData(rule.get("actionId"))
            if index >= 0:
                self.action.setCurrentIndex(index)
        tail.addRow("命中后执行", self.action)
        self.enabled = QCheckBox("启用这条规则")
        self.enabled.setChecked((rule or {}).get("enabled", True))
        tail.addRow(self.enabled)
        layout.addLayout(tail)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#5a6b73")
        layout.addWidget(self.hint)

        buttons = _localize(QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel),
                            "保存规则")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        if rule is not None:
            self._load_rule(rule)
        self._on_kind_changed()

    # --- 各类型页面 ---
    def _build_pose_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.pose_class = SelectBox()
        for item in trainable_classes(self.project):
            self.pose_class.addItem(item["name"], item["classId"])
        form.addRow("识别类别", self.pose_class)
        note = QLabel("稳定确认该姿态后触发一次；回到空闲后才能再次触发。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#5a6b73")
        form.addRow(note)
        return page

    def _build_state_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.state_from = SelectBox()
        self.state_to = SelectBox()
        for item in self.project.get("categories", []):
            label = item["name"] + ("（空闲）" if item.get("isIdle") else "")
            self.state_from.addItem(label, item["classId"])
            self.state_to.addItem(label, item["classId"])
        if self.state_to.count() > 1:
            self.state_to.setCurrentIndex(1)
        form.addRow("起始状态", self.state_from)
        form.addRow("目标状态", self.state_to)
        note = QLabel("首次稳定见到起始状态只建立基线；确认变为目标状态时触发一次。"
                      "短时遮挡保留基线，超过 1.5 秒未确认则清除。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#5a6b73")
        form.addRow(note)
        return page

    def _build_sequence_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        columns = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("项目类别"))
        self.available = QListWidget()
        for item in self.project.get("categories", []):
            entry = QListWidgetItem(item["name"] + ("（空闲）" if item.get("isIdle") else ""))
            entry.setData(Qt.UserRole, item["classId"])
            self.available.addItem(entry)
        left.addWidget(self.available)
        add = QPushButton("加入步骤 →")
        add.clicked.connect(self._add_step)
        left.addWidget(add)
        columns.addLayout(left)

        middle = QVBoxLayout()
        middle.addWidget(QLabel("步骤顺序"))
        self.steps = QListWidget()
        middle.addWidget(self.steps)
        row = QHBoxLayout()
        up = QPushButton("上移")
        down = QPushButton("下移")
        remove = QPushButton("移除")
        up.clicked.connect(lambda: self._move_step(-1))
        down.clicked.connect(lambda: self._move_step(1))
        remove.clicked.connect(self._remove_step)
        for button in (up, down, remove):
            row.addWidget(button)
        middle.addLayout(row)
        columns.addLayout(middle)
        layout.addLayout(columns)

        form = QFormLayout()
        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(MIN_STEP_TIMEOUT_MS / 1000, MAX_STEP_TIMEOUT_MS / 1000)
        self.timeout.setSingleStep(0.5)
        self.timeout.setSuffix(" 秒")
        self.timeout.setValue(2.0)
        form.addRow("相邻步骤时限", self.timeout)
        layout.addLayout(form)
        note = QLabel("按顺序确认全部步骤才触发；顺序不符或超时重置，"
                      "回到首个步骤后可以再试。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#5a6b73")
        layout.addWidget(note)
        return page

    # --- 交互 ---
    def _on_kind_changed(self) -> None:
        kind = self.kind.currentData()
        self.stack.setCurrentIndex({"pose": 0, "state_change": 1, "sequence": 2}[kind])
        self.hint.setText({
            "pose": "稳定确认单个姿态后触发一次。",
            "state_change": "从起始状态变为目标状态时触发，首次入镜只建立基线。",
            "sequence": f"按顺序确认 {MIN_SEQUENCE_STEPS}~{MAX_SEQUENCE_STEPS} 个姿态后触发一次。",
        }[kind])

    def _add_step(self) -> None:
        item = self.available.currentItem()
        if item is None:
            return
        entry = QListWidgetItem(item.text())
        entry.setData(Qt.UserRole, item.data(Qt.UserRole))
        self.steps.addItem(entry)

    def _remove_step(self) -> None:
        row = self.steps.currentRow()
        if row >= 0:
            self.steps.takeItem(row)

    def _move_step(self, offset: int) -> None:
        row = self.steps.currentRow()
        target = row + offset
        if row < 0 or not 0 <= target < self.steps.count():
            return
        item = self.steps.takeItem(row)
        self.steps.insertItem(target, item)
        self.steps.setCurrentRow(target)

    def _load_rule(self, rule: dict) -> None:
        kind = rule.get("type")
        if kind == "pose":
            index = self.pose_class.findData(rule.get("classId"))
            if index >= 0:
                self.pose_class.setCurrentIndex(index)
        elif kind == "state_change":
            index = self.state_from.findData(rule.get("fromClassId"))
            if index >= 0:
                self.state_from.setCurrentIndex(index)
            index = self.state_to.findData(rule.get("toClassId"))
            if index >= 0:
                self.state_to.setCurrentIndex(index)
        elif kind == "sequence":
            for class_id in rule.get("classIds", []):
                entry = QListWidgetItem(class_name(self.project, class_id))
                entry.setData(Qt.UserRole, class_id)
                self.steps.addItem(entry)
            self.timeout.setValue(int(rule.get("stepTimeoutMs", 2000)) / 1000)

    # --- 提交 ---
    def payload(self) -> dict:
        kind = self.kind.currentData()
        payload = {"type": kind, "actionId": self.action.currentData(),
                   "enabled": self.enabled.isChecked()}
        if kind == "pose":
            payload["classId"] = self.pose_class.currentData()
        elif kind == "state_change":
            payload["fromClassId"] = self.state_from.currentData()
            payload["toClassId"] = self.state_to.currentData()
        else:
            payload["classIds"] = [self.steps.item(row).data(Qt.UserRole)
                                   for row in range(self.steps.count())]
            payload["stepTimeoutMs"] = int(round(self.timeout.value() * 1000))
        if self._original_id:
            payload["ruleId"] = self._original_id
        return payload

    def _accept(self) -> None:
        if self.action.count() == 0:
            QMessageBox.warning(self, "触发规则", "项目还没有响应动作，请先在「响应动作」里添加")
            return
        problem = rule_problem(self.payload(), self.project)
        if problem:
            QMessageBox.warning(self, "触发规则", problem)
            return
        self.accept()


class SegmentDialog(QDialog):
    """回看原片、选择稳定片段并绑定标签。"""

    def __init__(self, clip: Clip, project: dict, project_dir: Path,
                 create_class, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"选段与标注 · {clip.clip_id}")
        self.setMinimumSize(720, 455)
        self.resize(858, 526)
        self.clip = clip
        self.project = project
        self._create_class = create_class
        self.reader = ClipReader(clip.path(project_dir))
        self._duration = max(1, self.reader.duration_ms or clip.duration_ms or 1)
        self._timer = QTimer(self)
        self._timer.setInterval(66)
        self._timer.timeout.connect(self._advance)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.view.setMinimumSize(240, 150)
        self.view.setStyleSheet("background:#142038;color:#e8f1f5;border-radius:10px")
        left.addWidget(self.view, 1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, int(self._duration))
        self.slider.valueChanged.connect(self._seek)
        self.slider.setAccessibleName("录像位置")
        left.addWidget(self.slider)
        info = QHBoxLayout()
        self.play = QPushButton("播放")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle_play)
        self.time_label = text_label("")
        info.addWidget(self.play)
        info.addStretch(1)
        info.addWidget(self.time_label)
        left.addLayout(info)
        layout.addLayout(left, 1)
        controls = QWidget()
        controls.setFixedWidth(310)
        layout.addWidget(controls)
        side = QVBoxLayout(controls)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(9)
        side.addWidget(text_label("确认示范片段", "title"))
        side.addWidget(text_label("默认使用整段录像。拖动进度条，可只保留动作清晰的部分。", wrap=True))
        self.start = QDoubleSpinBox()
        self.end = QDoubleSpinBox()
        self.end.setAccessibleName("终点")
        self.start.setAccessibleName("起点")
        for box, caption in ((self.start, "设为起点"), (self.end, "设为终点")):
            box.setRange(0.0, self._duration / 1000.0)
            box.setDecimals(3)
            box.setSingleStep(0.1)
            box.setSuffix(" 秒")
            marker = button(caption, lambda checked=False, b=box: b.setValue(self.slider.value() / 1000.0))
            marker.setAutoDefault(False)
            bounds = QHBoxLayout()
            bounds.addWidget(box, 1)
            bounds.addWidget(marker)
            side.addLayout(bounds)
        self.end.setValue(self._duration / 1000.0)
        side.addWidget(text_label("这段画面是什么？", "strong"))
        self.label = SelectBox()
        self.label.setSizeAdjustPolicy(SelectBox.AdjustToMinimumContentsLengthWithIcon)
        self.label.setMinimumContentsLength(5)
        self._reload_labels()
        names = QHBoxLayout()
        names.addWidget(self.label, 1)
        names.addWidget(button("新建标签", self._new_class))
        side.addLayout(names)
        self.split = SelectBox()
        self.split.addItem("用于训练", "train")
        self.split.addItem("用于验证", "val")
        self.sample = QDoubleSpinBox()
        self.sample.setRange(0.5, 30.0)
        self.sample.setValue(6.0)
        self.sample.setSuffix(" 帧/秒")
        self.advanced = button("样本设置", self._toggle_options, "settings", "link")
        side.addWidget(self.advanced, 0, Qt.AlignLeft)
        self.options = QWidget()
        options = QHBoxLayout(self.options)
        options.setContentsMargins(0, 0, 0, 0)
        options.addWidget(self.split, 1)
        options.addWidget(self.sample)
        side.addWidget(self.options)
        self.options.hide()
        self.notice = text_label("", "fine", wrap=True)
        side.addWidget(self.notice)
        self.start.valueChanged.connect(self._describe)
        self.end.valueChanged.connect(self._describe)
        self.split.currentIndexChanged.connect(self._describe)
        self.sample.valueChanged.connect(self._describe)
        self._describe()
        side.addStretch()
        buttons = _localize(QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel), "保存标注")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        side.addWidget(buttons)
        self._seek(0)

    def lock_split(self, split):
        if split in ("train", "val"):
            self.split.setCurrentIndex(self.split.findData(split))
            self.split.setEnabled(False)
            self.split.setToolTip("同一条原片的所有选段需使用相同的样本集合。")
            self._describe()

    def _toggle_options(self):
        self.options.setVisible(self.options.isHidden())

    def _describe(self):
        seconds = self.end.value() - self.start.value()
        self.notice.setText(f"{seconds:.2f} 秒  ·  {self.split.currentText()}  ·  {self.sample.value():g} 帧/秒"
                            if seconds > 0 else "终点必须晚于起点，请调整选段。")

    def showEvent(self, event):
        super().showEvent(event)
        self._seek(self.slider.value())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible() and hasattr(self, "slider"):
            self._seek(self.slider.value())

    # --- 预览 ---
    def _reload_labels(self) -> None:
        current = self.label.currentData() if self.label.count() else None
        self.label.clear()
        for item in self.project.get("categories", []):
            text = item["name"]
            self.label.addItem(text, item["classId"])
        if current:
            index = self.label.findData(current)
            if index >= 0:
                self.label.setCurrentIndex(index)

    def _seek(self, ms: int) -> None:
        self.time_label.setText(f"{ms / 1000:.2f} 秒 / {self._duration / 1000:.2f} 秒")
        bgr = self.reader.frame_at(ms)
        if bgr is None:
            self.view.setText("该时间点没有可解码的画面")
            return
        self.view.setPixmap(_pixmap_from_bgr(bgr, self.view.width() - 4, self.view.height() - 4))

    def _toggle_play(self, playing: bool) -> None:
        self.play.setText("暂停" if playing else "播放")
        if playing:
            if self.slider.value() >= self._duration:
                self.slider.setValue(0)
            self._timer.start()
        else:
            self._timer.stop()

    def _advance(self) -> None:
        position = self.slider.value() + self._timer.interval()
        if position >= self._duration:
            position = self._duration
            self._timer.stop()
            self.play.setChecked(False)
        self.slider.setValue(int(position))

    def _new_class(self) -> None:
        name, ok = QInputDialog.getText(self, "新建标签", "标签名称（例如 OK、杯盖打开）")
        if not ok or not name.strip():
            return
        item = self._create_class(name.strip())
        if item is None:
            return
        categories = list(self.project.get("categories", [])) + [item]
        self.project = {**self.project, "categories": categories}
        self.label.addItem(item["name"], item["classId"])
        self.label.setCurrentIndex(self.label.count() - 1)

    def _accept(self) -> None:
        if self.label.count() == 0:
            QMessageBox.warning(self, "选段与标注", "请先新建或选择标签")
            return
        if self.end.value() <= self.start.value():
            QMessageBox.warning(self, "选段与标注", "终点必须晚于起点")
            return
        self._timer.stop()
        self.accept()

    def payload(self) -> dict:
        return {"start_ms": self.start.value() * 1000.0, "end_ms": self.end.value() * 1000.0,
                "class_id": self.label.currentData(),
                "class_name": self.label.currentText(),
                "split": self.split.currentData(),
                "sample_hz": self.sample.value()}

    def done(self, result) -> None:
        self._timer.stop()
        self.reader.close()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.reader.close()
        super().closeEvent(event)


class CorrectionDialog(QDialog):
    """事件回标：按帧修正标签或舍弃信息不足的帧（README §4.4）。"""

    def __init__(self, event: dict, project: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("纠正这次触发")
        self.setMinimumSize(690, 430)
        self.resize(790, 540)
        self.project = project
        self._rows: List[dict] = []
        self._frames = _unique_keyframes(event.get("keyframes") or [])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)
        headline = QHBoxLayout()
        title = class_name(project, event.get("classId")) if event.get("classId") else "动作"
        headline.addWidget(text_label(f"纠正「{title}」的识别结果", "title"), 1)
        self.jump = button("定位触发帧", self._jump_to_trigger, "focus", "link")
        headline.addWidget(self.jump)
        self.trigger = None
        layout.addLayout(headline)

        if not self._frames:
            note = QLabel(event.get("message") or "该事件没有可回看的关键帧，请重新演示后再回标。")
            note.setWordWrap(True)
            note.setStyleSheet("color:#a05000")
            layout.addWidget(note)
        else:
            layout.addWidget(text_label("为清晰的画面选择正确类别，模糊画面可舍弃。触发帧默认沿用原标签。", wrap=True))
            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(True)
            content = QWidget()
            self.scroll.setWidget(content)
            rows = QVBoxLayout(content)
            rows.setContentsMargins(0, 0, 8, 0)
            for frame in self._frames:
                holder = self._build_row(frame, event)
                rows.addWidget(holder)
                if frame.get("stage") == "trigger":
                    self.trigger = holder
                    holder.setObjectName("trigger")
                    holder.setStyleSheet("QWidget#trigger {background:#e5ecff;border-radius:9px;}")
            rows.addStretch()
            layout.addWidget(self.scroll, 1)
        self.jump.setVisible(self.trigger is not None)

        buttons = _localize(QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel),
                            "提交修正")
        buttons.button(QDialogButtonBox.Ok).setEnabled(bool(self._frames))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self, self._jump_to_trigger)

    def _jump_to_trigger(self):
        if self.trigger is not None:
            self.scroll.ensureWidgetVisible(self.trigger, 0, 72)

    def _build_row(self, frame: dict, event: dict) -> QWidget:
        row = QHBoxLayout()
        thumb = QLabel()
        thumb.setFixedSize(148, 111)
        thumb.setAlignment(Qt.AlignCenter)
        thumb.setStyleSheet("background:#101820")
        image = read_image(Path(frame["path"])) if frame.get("path") else None
        if image is not None:
            thumb.setPixmap(_pixmap_from_bgr(image, 148, 111))
        row.addWidget(thumb)

        caption = f"{_stage_label(frame.get('stage'))} · 帧 {frame.get('frameId', '?')}"
        if frame.get("tMs") is not None:
            caption += " · " + _seconds(frame["tMs"])
        if frame.get("top1ClassId") and frame.get("score") is not None:
            caption += f"\n预测 {class_name(self.project, frame['top1ClassId'])}  {frame['score']:.1%}"
        row.addWidget(text_label(caption, "muted", wrap=True), 2)

        combo = SelectBox()
        combo.setMinimumWidth(142)
        combo.setSizeAdjustPolicy(SelectBox.AdjustToMinimumContentsLengthWithIcon)
        combo.addItem("不修改", SKIP)
        combo.addItem("舍弃这一帧", None)
        for item in self.project.get("categories", []):
            combo.addItem(item["name"], item["classId"])
        default = event.get("classId") if frame.get("stage") == "trigger" else SKIP
        index = combo.findData(default)
        combo.setCurrentIndex(index if index >= 0 else 0)
        row.addWidget(combo, 1)

        holder = QWidget()
        holder.setLayout(row)
        self._rows.append({"frameId": frame.get("frameId"), "combo": combo})
        return holder

    def labels_by_frame(self) -> Dict[int, Optional[str]]:
        result: Dict[int, Optional[str]] = {}
        for row in self._rows:
            value = row["combo"].currentData()
            if value is SKIP or row["frameId"] is None:
                continue
            result[int(row["frameId"])] = value
        return result


def _unique_keyframes(frames: List[dict]) -> List[dict]:
    """同一帧号可能同时有触发帧与前后帧，优先保留触发帧。"""
    by_frame = {}
    for item in frames:
        frame_id = item.get("frameId")
        if frame_id is None:
            continue
        if frame_id not in by_frame or item.get("stage") == "trigger":
            by_frame[frame_id] = item
    order = {"before": 0, "trigger": 1, "after": 3}
    return sorted(by_frame.values(),
                  key=lambda item: (order.get(item.get("stage"), 2), item.get("frameId") or 0))


def _stage_label(stage: Optional[str]) -> str:
    if stage == "trigger":
        return "触发"
    if stage == "before":
        return "之前"
    if stage == "after":
        return "之后"
    if stage and stage.startswith("step"):
        return f"步骤 {stage[4:]}"
    return str(stage or "关键帧")


def _seconds(value) -> str:
    try:
        return f"{float(value) / 1000:.2f} 秒"
    except (TypeError, ValueError):
        return "—"
