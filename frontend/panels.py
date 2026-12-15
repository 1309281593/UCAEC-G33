"""右侧功能面板：示教、规则与动作、训练、控制。

面板只调用 ``DesktopService`` 的方法，需要对话框的操作以信号交给主窗口，
保持「面板负责展示、主窗口负责流程」的分工。
"""

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QDialog,
                              QHBoxLayout, QHeaderView, QInputDialog, QProgressBar,
                              QScrollArea, QTableWidget,
                              QTableWidgetItem, QVBoxLayout, QWidget)

from .clip import Clip
from .design import SelectBox, BLUE, button, icon, label, restyle
from .project import (RULE_TYPE_LABELS, class_map, missing_action_ids, prediction_text,
                      rule_summary, sample_summary, describe_launch, action_target)


def _wrap(text):
    return label(text, wrap=True)


def _panel(parent):
    """在紧凑窗口中滚动面板，保持预览和停止按钮可见。"""
    outer = QVBoxLayout(parent)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setFrameShape(QScrollArea.NoFrame)
    outer.addWidget(scroll)
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setSpacing(10)
    layout.setContentsMargins(2, 11, 4, 2)
    scroll.setWidget(content)
    return layout


def _row(*items):
    layout = QHBoxLayout()
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def _table(headers: List[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.horizontalHeader().setStretchLastSection(False)
    table.setShowGrid(False)
    table.verticalHeader().setDefaultSectionSize(35)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    table.setTextElideMode(Qt.ElideRight)
    return table


def _fit_rows(table: QTableWidget, minimum: int, maximum: int) -> None:
    """按行数给表格一个确定高度，避免多个表在同一面板里互相挤压。"""
    height = (0 if table.horizontalHeader().isHidden() else table.horizontalHeader().sizeHint().height()) + 5
    for row in range(table.rowCount()):
        height += table.rowHeight(row)
    table.setFixedHeight(max(minimum, min(height, maximum)))


def _columns(table: QTableWidget, stretch: int, widths: dict) -> None:
    """固定窄列、让内容列自适应；``stretch`` 指定吸收剩余宽度的列。"""
    header = table.horizontalHeader()
    for index, width in widths.items():
        header.setSectionResizeMode(index, QHeaderView.Fixed)
        table.setColumnWidth(index, width)
    header.setSectionResizeMode(stretch, QHeaderView.Stretch)


class TeachPanel(QWidget):
    """录制示教、回看选段、把选段绑定到标签。"""

    segmentRequested = Signal(object)
    importRequested = Signal()

    nextRequested = Signal()
    addRequested = Signal()

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self._clips = []
        self._samples = []
        self._project = None
        self._summary = sample_summary([])
        self._clock = QElapsedTimer()
        self._elapsed = QTimer(self)
        self._elapsed.setInterval(250)
        self._elapsed.timeout.connect(self._tick)
        self._record_target = None
        self._saving = False
        self._busy = False
        self._ended = False
        self.ready = False
        layout = _panel(self)
        self.count = label("", "accent")
        layout.addLayout(_row(label("准备示范", "title"), None, self.count))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.hint = _wrap("选择一个类别，录制或导入一段示范。")
        layout.addWidget(self.hint)

        self.targets = _table(["要识别的画面", "训练样本"])
        self.targets.horizontalHeader().hide()
        self.targets.verticalHeader().setDefaultSectionSize(40)
        _columns(self.targets, 0, {1: 105})
        self.targets.currentCellChanged.connect(self._update_buttons)
        layout.addWidget(self.targets)
        self.add = button("新增类别", self.addRequested.emit, "plus", "link")
        self.details = button("样本明细", self._details, role="link")
        layout.addLayout(_row(self.add, None, self.details))

        self.record_button = button("开始录制", self._toggle_record, "record", "primary")
        self.import_button = button("导入录像", self.importRequested.emit, "import")
        actions = QHBoxLayout()
        actions.addWidget(self.record_button, 1)
        actions.addWidget(self.import_button)
        self.import_button.setMinimumHeight(39)
        layout.addLayout(actions)
        self.tip = _wrap("")
        layout.addWidget(self.tip)

        self.library = QWidget()
        clips = QVBoxLayout(self.library)
        clips.setContentsMargins(0, 5, 0, 0)
        clips.addWidget(label("已保存的录像", "strong"))
        self.clips = SelectBox()
        self.clips.setSizeAdjustPolicy(SelectBox.AdjustToMinimumContentsLengthWithIcon)
        self.clips.setMinimumContentsLength(7)
        self.segment = button("继续标注", self._request_segment)
        line = QHBoxLayout()
        line.addWidget(self.clips, 1)
        line.addWidget(self.segment)
        clips.addLayout(line)
        layout.addWidget(self.library)
        self.next_step = button("前往训练", self.nextRequested.emit, "right", "primary")
        layout.addWidget(self.next_step)
        layout.addStretch()

    @property
    def target(self):
        cell = self.targets.item(self.targets.currentRow(), 0)
        return cell.data(Qt.UserRole) if cell else None

    def refresh(self, project):
        changed = (project or {}).get("projectId") != (self._project or {}).get("projectId")
        self._project = project
        self._reload_clips(reset=changed)
        self.reload_samples(project, advance=changed)

    def _reload_clips(self, reset=False):
        selected = None if reset else self.clips.currentData()
        self._clips = list(reversed(self.service.clips()))
        self.clips.clear()
        for clip in self._clips:
            name = Path(clip.file).stem if clip.source == "file" else clip.clip_id
            self.clips.addItem(f"{name}  ·  {clip.duration_ms / 1000:.1f} 秒", clip.clip_id)
        self.clips.setCurrentIndex(max(0, self.clips.findData(selected)))
        self.library.setVisible(bool(self._clips))

    def reload_samples(self, project, advance=True):
        self._samples = self.service.sample_clips()
        self._summary = sample_summary(self._samples)
        categories = (project or {}).get("categories", [])
        previous = self.target
        self.targets.blockSignals(True)
        self.targets.setRowCount(len(categories))
        missing, keep = [], 0
        for row, entry in enumerate(categories):
            key = entry["classId"]
            total = self._summary["perClass"].get(key, {}).get("train", 0)
            if not total:
                missing.append(row)
            if key == previous:
                keep = row
            title = QTableWidgetItem(icon("done", "#168373") if total else icon("empty", "#9caac1"),
                                     entry["name"])
            title.setData(Qt.UserRole, key)
            title.setToolTip(entry["name"])
            count = QTableWidgetItem(f"{total} 帧" if total else "待录制")
            count.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.targets.setItem(row, 0, title)
            self.targets.setItem(row, 1, count)
        if categories:
            self.targets.setCurrentCell(missing[0] if advance and missing else keep, 0)
        self.targets.blockSignals(False)
        _fit_rows(self.targets, 52, 224)
        total = len(categories)
        done = total - len(missing)
        self.ready = total >= 2 and not missing
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        self.count.setText(f"{done} / {total} 类已标注")
        self.hint.setText("样本已齐，可以训练了。也可以选择类别继续补充。" if self.ready
                          else "先添加想识别的手势，再分别录制它和空闲画面。" if total < 2
                          else "选中一类画面，录制或导入示范。每类至少标注一段。")
        self._update_buttons()

    def split_for(self, clip_id):
        for clip in self._samples:
            if clip.get("clipId") == clip_id and clip.get("frames"):
                return clip["frames"][0].get("split")
        return None

    def _details(self):
        view = QDialog(self)
        view.setWindowTitle("样本明细")
        view.resize(680, 400)
        layout = QVBoxLayout(view)
        names = class_map(self._project)
        table = _table(["录像", "用途", "帧数", "类别分布"])
        _columns(table, 3, {0: 190, 1: 68, 2: 60})
        table.setRowCount(len(self._samples))
        for row, clip in enumerate(self._samples):
            summary = sample_summary([clip])
            counts = summary["perClass"]
            values = (clip["clipId"], "验证" if any(c["val"] for c in counts.values()) else "训练",
                      str(summary["frames"]),
                      "、".join(f"{names.get(k, k)} {sum(v.values())}" for k, v in counts.items()))
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                table.setItem(row, column, cell)
        layout.addWidget(table)
        layout.addWidget(button("关闭", view.accept))
        view.exec()

    def selected_clip(self):
        row = self.clips.currentIndex()
        return self._clips[row] if 0 <= row < len(self._clips) else None

    def update_state(self, busy, ended):
        self._busy = busy
        self._ended = ended
        self._update_buttons()

    def _update_buttons(self):
        recording = self._elapsed.isActive()
        available = self._project is not None and not (self._busy or recording or self._saving)
        self.targets.setEnabled(available)
        self.add.setEnabled(available)
        self.clips.setEnabled(available)
        self.details.setVisible(bool(self._samples))
        self.segment.setEnabled(available and self.selected_clip() is not None)
        self.import_button.setEnabled(available)
        self.next_step.setVisible(self.ready and not recording)
        self.next_step.setEnabled(available)
        if recording:
            self.record_button.setEnabled(not self._saving)
            return
        ready = self.service.source is not None and not self._ended
        self.record_button.setEnabled(available and ready and bool(self.target))
        name = class_map(self._project).get(self.target, "")
        self.record_button.setText("开始录制" if not ready or not name else f"录制 · {name[:8]}" + ("…" if len(name) > 8 else ""))
        restyle(self.record_button, "tall" if self.ready or not ready else "primary")
        self.record_button.setIcon(icon("record", "#c13d50" if self.ready or not ready else "white"))
        restyle(self.import_button, "primary" if not ready and not self.ready else "tall")
        self.import_button.setIcon(icon("import", "white" if not ready and not self.ready else BLUE))
        if not ready:
            self.tip.setText("录像已结束，可重新连接或导入原片。" if self._ended else
                             "连接摄像头即可录制，也可以直接导入已有录像。")
        elif name:
            idle = any(c.get("isIdle") and c["classId"] == self.target for c in self._project["categories"])
            self.tip.setText("录下空桌或放下手的画面，帮助减少误触。" if idle
                             else f"让「{name}」保持清晰约 5 秒，录完后确认标签。")

    def _request_segment(self):
        clip = self.selected_clip()
        if clip:
            self.segmentRequested.emit(clip)

    def _toggle_record(self):
        if self.service.is_recording:
            self._saving = True
            self.record_button.setEnabled(False)
            self.record_button.setText("正在保存…")
            self.service.stop_recording()
        elif not self._saving:
            self._record_target = self.target
            self.service.start_recording()
            if not self._elapsed.isActive():
                self._record_target = None

    def on_recording_started(self, clip_id):
        self._clock.start()
        self._elapsed.start()
        restyle(self.record_button, "danger")
        self.record_button.setIcon(icon("stop", "white"))
        self.tip.setText("保持画面稳定，完成后点击「停止并保存」。")
        self._tick()
        self._update_buttons()

    def on_recording_finished(self, clip=None):
        self._elapsed.stop()
        self._saving = False
        selected, self._record_target = self._record_target, None
        self._reload_clips(reset=True)
        self._update_buttons()
        if clip and selected and any(c.clip_id == clip.clip_id for c in self._clips):
            self.segmentRequested.emit(clip)

    def on_recording_failed(self, message):
        self.on_recording_finished()
        self.tip.setText(message)

    def _tick(self):
        if not self._saving:
            seconds = self._clock.elapsed() // 1000
            self.record_button.setText(f"停止并保存   {seconds // 60:02d}:{seconds % 60:02d}")


class RulesPanel(QWidget):
    """类别、响应动作与触发规则（后端 categories / actions / rules）。"""

    classAdded = Signal(str)
    actionRequested = Signal(object)
    ruleRequested = Signal(object)
    ruleEnabledChanged = Signal(str, bool)

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        layout = _panel(self)
        layout.addWidget(label("规则与动作", "title"))
        self.guidance = _wrap("")
        layout.addWidget(self.guidance)
        self.add_class = button("新增类别", self._add_class, "plus", "link")
        self.add_action = button("新增动作", lambda: self.actionRequested.emit(None), "plus", "link")
        self.edit_action = button("修改绑定", self._edit_action)
        self.add_rule = button("新增规则", lambda: self.ruleRequested.emit(None), "plus", "link")
        self.edit_rule = button("修改规则", self._edit_rule)
        self.toggle_rule = button("启用 / 停用", self._toggle_rule)
        self.classes = _table(["识别类别"])
        _columns(self.classes, 0, {})
        self.classes.horizontalHeader().hide()
        self.actions = _table(["动作", "组件 / 程序", "状态"])
        _columns(self.actions, 1, {0: 104, 2: 60})
        self.actions.doubleClicked.connect(self._edit_action)
        self.rules = _table(["类型", "条件与动作", "状态"])
        _columns(self.rules, 1, {0: 82, 2: 60})
        self.rules.doubleClicked.connect(self._edit_rule)
        for title, add, table in (("触发规则", self.add_rule, self.rules),
                                  ("响应动作", self.add_action, self.actions),
                                  ("识别类别", self.add_class, self.classes)):
            layout.addLayout(_row(label(title, "strong"), None, add))
            layout.addWidget(table)
            if table is self.rules:
                layout.addLayout(_row(self.edit_rule, self.toggle_rule, None))
            elif table is self.actions:
                layout.addLayout(_row(self.edit_action, None))
        layout.addStretch()
        self.actions.itemSelectionChanged.connect(self._enable_edits)
        self.rules.itemSelectionChanged.connect(self._enable_edits)
        self._project: Optional[dict] = None

    def refresh(self, project: Optional[dict]) -> None:
        self._project = project
        enabled = project is not None
        for button in (self.add_class, self.add_action, self.add_rule):
            button.setEnabled(enabled)
        self.classes.setRowCount(0)
        self.actions.setRowCount(0)
        self.rules.setRowCount(0)
        if project is None:
            return

        categories = project.get("categories", [])
        self.classes.setRowCount(len(categories))
        for row, item in enumerate(categories):
            cell = QTableWidgetItem(item["name"])
            cell.setToolTip(item["classId"])
            self.classes.setItem(row, 0, cell)

        missing = set(missing_action_ids(project))
        actions = project.get("actions", [])
        self.actions.setRowCount(len(actions))
        for row, item in enumerate(actions):
            name_cell = QTableWidgetItem(item["name"])
            name_cell.setToolTip(item["name"] + " · " + item["actionId"])
            path_cell = QTableWidgetItem(action_target(item))
            path_cell.setToolTip((path_cell.text() + "\n" + item.get("exePath", "")).strip())
            self.actions.setItem(row, 0, name_cell)
            self.actions.setItem(row, 1, path_cell)
            cell = QTableWidgetItem("缺失" if item["actionId"] in missing else "就绪")
            if item["actionId"] in missing:
                cell.setForeground(Qt.darkRed)
            self.actions.setItem(row, 2, cell)

        rules = project.get("rules", [])
        self.rules.setRowCount(len(rules))
        for row, item in enumerate(rules):
            kind = RULE_TYPE_LABELS.get(item.get("type"), item.get("type", "—"))
            self.rules.setItem(row, 0, QTableWidgetItem(kind))
            desc = QTableWidgetItem(rule_summary(project, item))
            desc.setToolTip(desc.text())
            self.rules.setItem(row, 1, desc)
            self.rules.setItem(row, 2, QTableWidgetItem(
                "启用" if item.get("enabled", True) else "停用"))

        self.guidance.setText("先添加一个手势类别。" if len(categories) < 2 else
                              "点击「新增动作」，选择 AR 组件或本机程序。" if not actions else
                              "点击「新增规则」，把识别条件与动作关联起来。" if not rules else
                              "部分程序已找不到，请在「响应动作」中修改绑定。" if missing else
                              "选择动作后点「修改绑定」，可试用 AR 组件或更换程序。")
        self.add_rule.setEnabled(bool(actions) and len(categories) > 1)
        for table in (self.classes, self.actions, self.rules):
            _fit_rows(table, 40, 176)
            table.setVisible(bool(table.rowCount()))
            if table.rowCount():
                table.setCurrentCell(0, 0)
        self._enable_edits()

    def _enable_edits(self):
        self.edit_action.setVisible(bool(self.actions.rowCount()))
        self.edit_action.setEnabled(bool(self.actions.selectedItems()))
        for action in (self.edit_rule, self.toggle_rule):
            action.setVisible(bool(self.rules.rowCount()))
            action.setEnabled(bool(self.rules.selectedItems()))

    def _selected_rule(self) -> Optional[dict]:
        if self._project is None:
            return None
        row = self.rules.currentRow()
        rules = self._project.get("rules", [])
        if 0 <= row < len(rules):
            return rules[row]
        return None

    def _add_class(self) -> None:
        if self._project is None:
            return
        name, ok = QInputDialog.getText(self, "新增类别", "类别名称（例如 OK、握拳、杯盖打开）")
        if ok and name.strip():
            self.classAdded.emit(name.strip())

    def _edit_action(self) -> None:
        if self._project is None:
            return
        row = self.actions.currentRow()
        actions = self._project.get("actions", [])
        self.actionRequested.emit(actions[row] if 0 <= row < len(actions) else None)

    def _edit_rule(self) -> None:
        rule = self._selected_rule()
        if rule is not None:
            self.ruleRequested.emit(rule)

    def _toggle_rule(self) -> None:
        rule = self._selected_rule()
        if rule is not None:
            self.ruleEnabledChanged.emit(rule["ruleId"], not rule.get("enabled", True))


class TrainingPanel(QWidget):
    """训练候选分类头、启用或回退模型版本。"""

    trainRequested = Signal()
    activateRequested = Signal(str)
    previewRequested = Signal(str)
    compareRequested = Signal(str)
    refreshRequested = Signal()
    teachRequested = Signal()

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self._project = None
        self._versions = []
        self._chosen = None
        self._trained = None
        self._busy = False
        self._ready = False
        layout = _panel(self)
        self.version_label = label("", "accent")
        layout.addLayout(_row(label("训练模型", "title"), None, self.version_label))
        self.samples_label = _wrap("")
        layout.addWidget(self.samples_label)
        self.back = button("去补充示范", self.teachRequested.emit, "back", "primary")
        self.train = button("开始训练", self.trainRequested.emit, "spark", "primary")
        layout.addWidget(self.back)
        layout.addWidget(self.train)
        self.stage = _wrap("")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.stage)
        layout.addWidget(self.progress)
        self.models = QWidget()
        group = QVBoxLayout(self.models)
        group.setContentsMargins(0, 4, 0, 0)
        group.setSpacing(12)
        group.addLayout(_row(label("模型版本", "strong"), None,
                             button("刷新", self.refreshRequested.emit, role="link")))
        self.versions = _table(["版本", "验证准确率", "训练时间", "状态"])
        _columns(self.versions, 2, {0: 70, 1: 88, 3: 66})
        self.versions.currentCellChanged.connect(self._selection)
        group.addWidget(self.versions)
        self.preview_version = button("预览所选版本", self._preview, "play", "primary")
        self.activate = button("启用所选版本", self._activate)
        self.compare = button("对比独立录像", self._compare)
        group.addWidget(self.preview_version)
        group.addLayout(_row(self.activate, self.compare))
        self.selection_hint = _wrap("")
        group.addWidget(self.selection_hint)
        layout.addWidget(self.models)
        layout.addStretch()

    def refresh(self, project, versions=None):
        if (project or {}).get("projectId") != (self._project or {}).get("projectId"):
            self._chosen = self._trained = None
            self.progress.hide()
            self.stage.setText("")
        self._project = project
        if not project:
            self._ready = False
            self.set_versions([])
            return
        summary = self.service.sample_summary()["perClass"]
        categories = project["categories"]
        missing = [c["name"] for c in categories if not summary.get(c["classId"], {}).get("train")]
        self._ready = len(categories) > 1 and not missing
        self.back.setVisible(not self._ready)
        self.train.setVisible(self._ready)
        self.version_label.setText("已启用 " + project["activeVersion"] if project.get("activeVersion")
                                   else "尚未启用")
        if self._ready:
            train = sum(b["train"] for b in summary.values())
            val = sum(b["val"] for b in summary.values())
            self.samples_label.setText(f"{len(categories)} 个类别  ·  {train} 帧训练样本  ·  "
                                       + (f"{val} 帧验证样本" if val else "无独立验证样本"))
        else:
            self.samples_label.setText("先在示教页添加一个手势类别。" if len(categories) < 2 else
                                       "还需要标注 " + "、".join(missing))
        if versions is not None:
            self.set_versions(versions)

    @property
    def selected(self):
        row = self.versions.currentRow()
        return self._versions[row] if 0 <= row < len(self._versions) else None

    def set_versions(self, versions):
        self._versions = sorted(versions, key=lambda v: v["versionId"], reverse=True)
        self.models.setVisible(bool(versions))
        self.versions.blockSignals(True)
        self.versions.setRowCount(len(versions))
        index = 0
        for row, item in enumerate(self._versions):
            vid = item["versionId"]
            if vid == (self._trained or self._chosen):
                index = row
                if self._trained:
                    self._chosen, self._trained = self._trained, None
            accuracy = (item.get("metrics") or {}).get("valAccuracy")
            created = (item.get("createdAt") or "").replace("T", " ")
            for col, value in enumerate((vid.replace("ver_", "v"),
                                         f"{accuracy:.1%}" if accuracy is not None else "未验证",
                                         created[5:16], "已启用" if item.get("active") else "候选")):
                cell = QTableWidgetItem(value)
                cell.setToolTip(vid + "  " + created)
                self.versions.setItem(row, col, cell)
        _fit_rows(self.versions, 71, 192)
        if versions:
            self.versions.setCurrentCell(index, 0)
        self.versions.blockSignals(False)
        self._selection()
        restyle(self.train, "" if versions else "primary")
        self.train.setIcon(icon("spark", BLUE if versions else "white"))

    def _selection(self):
        item = self.selected or {}
        self._chosen = item.get("versionId")
        active = (self._project or {}).get("activeVersion")
        compatible = not item.get("classIds") or item["classIds"] == [
            c["classId"] for c in (self._project or {}).get("categories", [])]
        enabled = bool(item) and compatible and not self._busy
        self.preview_version.setEnabled(enabled and self.service.source is not None)
        self.activate.setEnabled(enabled and not item.get("active"))
        self.compare.setVisible(bool(active))
        self.compare.setEnabled(enabled and bool(active) and not item.get("active"))
        text = ("类别已变化，请重新训练。" if not compatible else
                "连接摄像头或录像，即可预览。" if self.service.source is None else
                "已启用此版本。可前往控制页试用。" if item.get("active") else
                "先预览，确认效果后再启用。预览可显示 AR 组件。")
        self.selection_hint.setText(text)

    def update_state(self, busy):
        self._busy = busy
        self.train.setEnabled(self._ready and not busy)
        self._selection()

    def on_event(self, event: dict) -> None:
        kind = event.get("type")
        self.progress.setVisible(kind not in ("finished", "failed"))
        if kind in ("started", "stage"):
            self.progress.setRange(0, 0)
            self.stage.setText({"validating": "正在检查样本…", "extracting": "正在处理示范画面…",
                                "training": "正在训练模型…"}.get(event.get("stage"), "正在准备训练…"))
        elif kind == "epoch":
            epoch, total = int(event.get("epoch", 0)), int(event.get("epochs", 0) or 0)
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(epoch)
            self.stage.setText(f"训练中   {epoch} / {total} 轮")
        elif kind == "finished":
            self._trained = (event.get("result") or {}).get("versionId")
            self.stage.setText("训练完成，已为你选中新版本。")
        elif kind == "failed":
            self.stage.setText(event.get("reason") or "训练失败，请检查样本。")

    def _preview(self) -> None:
        row = self.versions.currentRow()
        if 0 <= row < len(self._versions):
            self.previewRequested.emit(self._versions[row]["versionId"])
        else:
            self.stage.setText("请先在版本列表中选择要预览的模型")

    def _compare(self):
        row = self.versions.currentRow()
        if 0 <= row < len(self._versions) and not self._versions[row].get("active"):
            self.compareRequested.emit(self._versions[row]["versionId"])
        else:
            self.stage.setText("请先选择一个候选版本与已启用的版本对比")

    def _activate(self) -> None:
        row = self.versions.currentRow()
        if 0 <= row < len(self._versions):
            self.activateRequested.emit(self._versions[row]["versionId"])


class ControlPanel(QWidget):
    """开启实控、显示当前预测、有序步骤提示与性能。"""

    startRequested = Signal()
    previewRequested = Signal()
    stopRequested = Signal()

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        layout = _panel(self)
        self.model_label = label("", "accent")
        layout.addLayout(_row(label("识别与控制", "title"), None, self.model_label))
        self.mode_label = _wrap("")
        layout.addWidget(self.mode_label)
        self.preview = button("识别预览", self.previewRequested.emit, "play", "primary")
        self.start = button("开始控制", self.startRequested.emit, "focus", "live")
        self.stop = button("停止识别 / 控制", self.stopRequested.emit, "stop", "danger")
        self.go_train = button("前往训练", self.trainRequested.emit, "back")
        self.enable_trial = button("启用刚预览的版本", self.usePreview.emit, "done", "primary")
        self.enable_trial.hide()
        self.bind = button("设置规则与动作", self.rulesRequested.emit, "settings")
        self.bind.hide()
        for item in (self.preview, self.start, self.stop, self.enable_trial, self.go_train, self.bind):
            layout.addWidget(item)
        self.current = label("", "title", True)
        self.detail = _wrap("")
        self.sequence = label("", "accent", True)
        self.rate = label("")
        self.stats = button("查看性能", self._toggle_performance, role="link")
        self.performance = _wrap("")
        self.performance.hide()
        self.last = _wrap("")
        for item in (self.current, self.detail, self.sequence, self.last):
            layout.addWidget(item)
        layout.addStretch()
        layout.addLayout(_row(self.rate, None, self.stats))
        layout.addWidget(self.performance)
        self.set_running(False, live=False)

    trainRequested = Signal()
    rulesRequested = Signal()
    usePreview = Signal()

    def _toggle_performance(self):
        self.performance.setVisible(self.performance.isHidden())
        self.stats.setText("查看性能" if self.performance.isHidden() else "收起性能")

    def set_running(self, running: bool, *, live: bool, session_id: str = ""):
        self.model_label.setVisible(not running)
        for item in (self.preview, self.start):
            item.setVisible(not running)
        for item in (self.stop, self.current, self.detail, self.stats, self.rate):
            item.setVisible(running)
        for item in (self.go_train, self.enable_trial, self.bind):
            item.hide()
        self.stop.setEnabled(running)
        self.stop.setText("停止控制" if live else "停止预览")
        self.current.setText("等待识别…")
        self.detail.clear()
        self.sequence.clear()
        self.last.clear()
        self.rate.clear()
        self.performance.clear()
        self.performance.hide()
        self.stats.setText("查看性能")
        if running:
            mode = "实控中，已启用动作" if live else "预览中，不启动程序"
            self.mode_label.setText(f"{mode}  ·  {session_id.split(' · ')[-1]}")
        else:
            self.mode_label.setText("未开始")

    def set_start_enabled(self, enabled: bool, reason: str = ""):
        if self.stop.isEnabled():
            return
        live = bool(getattr(self.service.source, "live", False))
        self.preview.setEnabled(enabled)
        self.start.setEnabled(enabled and live)
        self.start.setVisible(enabled and live)
        self.preview.setVisible(enabled)
        if not enabled and reason:
            self.mode_label.setText(reason)
            self.go_train.setVisible(bool(self.service.project))

    def on_result(self, project: Optional[dict], result: dict, hint: str) -> None:
        text, _uncertain, detail = prediction_text(project, result)
        self.current.setText("暂未识别" if text == "UNCERTAIN" else text)
        score = float(result.get("score") or 0)
        self.detail.setText(detail if _uncertain else f"识别置信度  {score:.0%}")
        self.detail.setToolTip(detail)
        self.sequence.setText(hint or "")

    def on_event(self, row: dict) -> None:
        program = Path(row.get("program") or "").name or row.get("actionName", "")
        result = describe_launch(row)
        if row.get("result") == "PREVIEW" and row.get("program"):
            result = ("画面反馈 · " if row.get("overlay") != "none" else "") + "预计打开 " + program
        self.last.setText(f"{row.get('className', '')}  ·  {result}")

    def on_rate(self, rate: float) -> None:
        self.rate.setText(f"推理频率：{rate:.1f} 次/秒")

    def on_performance(self, summary: dict) -> None:
        if not summary:
            return
        self.performance.setText(
            f"本会话 {summary.get('count', 0)} 帧 · 单帧 · P50 {summary.get('p50Ms', 0)} ms · "
            f"P95 {summary.get('p95Ms', 0)} ms · 约 {summary.get('ratePerSec', 0)} 次/秒")
        feedback = summary.get("feedback") or {}
        if feedback.get("count"):
            self.performance.setText(self.performance.text() + f" · 反馈 P95 {feedback['p95Ms']} ms")
