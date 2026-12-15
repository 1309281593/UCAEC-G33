"""主窗口：预览 + 示教/规则/训练/控制面板 + 事件记录。

README §2 的用户流程在这里串起来：连接帧源 → 录制示教 → 选段标签 → 绑定动作与规则 →
训练并启用 → 开始控制 → 回看事件并纠正。窗口只在主线程操作控件；采集、训练、建立会话
等耗时操作通过 ``DesktopService`` 的 Qt 信号回到这里。
"""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSettings, QSize, QTime, QTimer, Qt
from PySide6.QtGui import QAction, QCloseEvent, QShortcut, QKeySequence
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
                              QLabel, QLineEdit, QMainWindow, QMessageBox, QMenu, QSizePolicy,
                              QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
                              QTabBar, QTabWidget, QVBoxLayout, QWidget)

from .dialogs import (ActionDialog, CorrectionDialog, NewProjectDialog, RuleDialog,
                      SegmentDialog)
from .design import SelectBox, STYLE, Welcome, button, icon, label, paper
from .geometry import FULL_FRAME
from .panels import ControlPanel, RulesPanel, TeachPanel, TrainingPanel
from .paths import demo_programs_dir
from .preview import PreviewWidget
from .project import describe_launch, effect_id, prediction_text
from .service import DesktopService
from .startup import SHOWCASE_ID

PREVIEW_INTERVAL_MS = 33
PERFORMANCE_INTERVAL_MS = 1000


class StepBar(QTabBar):
    def tabSizeHint(self, index):
        return QSize(88, 39)


class MainWindow(QMainWindow):
    def __init__(self, service: DesktopService, *, device_id: int = 0,
                 video_path: Optional[Path] = None, autoconnect: bool = False):
        super().__init__()
        self.service = service
        self.settings = QSettings("UCAEC", "TeachableReality")
        self._default_key = f"defaultProject/{service.root.resolve().as_posix()}"
        self._default_id = self.settings.value(self._default_key, SHOWCASE_ID, type=str)
        self._frame_id = 0
        self._project: Optional[dict] = None
        self._status: dict = {}
        self._versions = []
        self._autoconnect_video = video_path
        self._device_id = max(0, device_id)

        self._autostart = autoconnect
        self._opening = False
        self._ended = False
        self._importing = False
        self._trial = None
        self._requested_version = None
        self._activating_version = None
        self._recording = False
        self.setWindowTitle("Teachable Reality")
        self.setWindowIcon(icon("brand", size=48))
        self.setMinimumSize(900, 560)
        area = self.screen().availableGeometry()
        self.resize(min(1240, area.width() - 32), min(800, area.height() - 56))
        self.setStyleSheet(STYLE)
        self.preview = PreviewWidget()
        self.preview.roiEdited.connect(self._on_roi_edited)

        self.teach = TeachPanel(service)
        self.rules = RulesPanel(service)
        self.training = TrainingPanel(service)
        self.control = ControlPanel(service)
        self.tabs = QTabWidget()
        self.tabs.setTabBar(StepBar())
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setExpanding(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.addTab(self.teach, "示教")
        self.tabs.addTab(self.rules, "规则与动作")
        self.tabs.addTab(self.training, "训练")
        self.tabs.addTab(self.control, "控制")

        central = QWidget()
        central.setObjectName("canvas")
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._build_menu()
        outer.addWidget(self._build_header())
        self.pages = QStackedWidget()
        self.welcome = Welcome()
        self.welcome.create.connect(self._new_project)
        self.pages.addWidget(self.welcome)
        self.workspace = self._build_workspace()
        self.pages.addWidget(self.workspace)
        outer.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setFixedHeight(24)
        self.statusBar().messageChanged.connect(self.statusBar().setToolTip)
        QShortcut(QKeySequence("Esc"), self, activated=self._stop_activity)
        QShortcut(QKeySequence.New, self, activated=self.new_button.click)
        self.timer = QTimer(self)
        self.timer.setInterval(PREVIEW_INTERVAL_MS)
        self.timer.timeout.connect(self._pull_frame)
        self.performance_timer = QTimer(self)
        self.performance_timer.setInterval(PERFORMANCE_INTERVAL_MS)
        self.performance_timer.timeout.connect(self.service.refresh_performance)

        self._connect_signals()
        self.tabs.currentChanged.connect(self._update_quick_stop)
        self._restore_projects()
        self._apply_source_controls()
        self._refresh_start_button()

    def _build_header(self):
        bar = QFrame()
        bar.setObjectName("header")
        row = QHBoxLayout(bar)
        row.setContentsMargins(22, 12, 22, 12)
        row.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(icon("brand", size=34).pixmap(34, 34))
        row.addWidget(logo)
        row.addWidget(label("Teachable Reality", "brand"))
        row.addSpacing(16)
        self.project_box = SelectBox()
        self.project_box.setAccessibleName("切换项目")
        self.project_box.setSizeAdjustPolicy(SelectBox.AdjustToMinimumContentsLengthWithIcon)
        self.project_box.setMinimumContentsLength(9)
        self.project_box.setMaximumWidth(255)
        self.project_box.currentIndexChanged.connect(self._project_selected)
        row.addWidget(self.project_box, 2)
        self.new_button = button("新建项目", lambda: self._new_project(), "plus")
        self.new_button.setToolTip("新建项目  Ctrl+N")
        row.addWidget(self.new_button)
        row.addStretch(1)
        self.activity = label("", "accent")
        self.activity.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        row.addWidget(self.activity)
        self.quick_stop = button("停止", self._stop_activity, "stop", "danger")
        self.quick_stop.setToolTip("随时停止  Esc")
        row.addWidget(self.quick_stop)
        self.files = button("文件", lambda: None, "folder", "menu")
        self.files.setMenu(self.file_menu)
        row.addWidget(self.files)
        help_button = button("帮助", lambda: None, "help", "menu")
        help_button.setMenu(self.help_menu)
        row.addWidget(help_button)
        return bar

    def _build_workspace(self):
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(16)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        video = paper()
        body = QVBoxLayout(video)
        body.setContentsMargins(14, 12, 14, 8)
        body.setSpacing(10)
        body.addWidget(self._build_toolbar())
        body.addWidget(self.preview, 1)
        controls = QHBoxLayout()
        self.roi_label = label("取景框 · 全画面")
        controls.addWidget(self.roi_label)
        controls.addStretch()
        self.reset_roi = button("重置取景", self._reset_roi, "focus", "link")
        controls.addWidget(self.reset_roi)
        body.addLayout(controls)
        column.addWidget(video, 1)
        column.addWidget(self._build_events())
        splitter.addWidget(left)
        pane = paper()
        pane.setMinimumWidth(392)
        right = QVBoxLayout(pane)
        right.setContentsMargins(16, 16, 16, 14)
        right.addWidget(self.tabs)
        splitter.addWidget(pane)
        splitter.setSizes([702, 470])
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(18, 16, 18, 0)
        layout.addWidget(splitter)
        return holder

    def _build_toolbar(self):
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.source_box = SelectBox()
        self.source_box.setAccessibleName("画面来源")
        self.source_box.addItem(icon("camera"), "摄像头", "camera")
        self.source_box.addItem(icon("play"), "录像文件", "video")
        self.source_box.currentIndexChanged.connect(self._source_selected)
        row.addWidget(self.source_box)
        self.device = SelectBox()
        for index in range(max(10, self._device_id + 1)):
            self.device.addItem(f"设备 {index}", index)
        self.device.setCurrentIndex(self._device_id)
        self.device.setToolTip("摄像头编号。切换设备前请先断开连接。")
        self.device.setAccessibleName("摄像头编号")
        row.addWidget(self.device)
        self.video_path = QLineEdit()
        self.video_path.setPlaceholderText("选择录像")
        self.video_path.setMinimumWidth(40)
        row.addWidget(self.video_path, 1)
        self.browse = button("浏览", self._browse_video)
        row.addWidget(self.browse)
        self.video_name = label("", "muted")
        self.video_name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.insertWidget(3, self.video_name, 1)
        self.status_source = label("", "fine")
        self.status_source.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_source.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.status_source, 1)
        self.connect_button = button("连接", self._toggle_source)
        row.addWidget(self.connect_button)
        return bar

    def _build_events(self) -> QWidget:
        box = paper()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(12, 10, 12, 10)
        header = QHBoxLayout()
        self.history = button("动作事件  0", self._toggle_history, "history", "link")
        self.history.setEnabled(False)
        header.addWidget(self.history)
        self.event_hint = label("预览或控制时，触发的动作会出现在这里。", "fine")
        self.event_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header.addWidget(self.event_hint, 1)
        self.correct_button = button("纠正这次触发", self._correct_event)
        self.correct_button.hide()
        header.addWidget(self.correct_button)
        layout.addLayout(header)

        self.events = QTableWidget(0, 7)
        self.events.setHorizontalHeaderLabels(
            ["时间", "事件号", "稳定类别", "规则", "动作", "组件 / 程序", "结果"])
        self.events.verticalHeader().setVisible(False)
        self.events.setEditTriggers(QTableWidget.NoEditTriggers)
        self.events.setSelectionBehavior(QTableWidget.SelectRows)
        self.events.setSelectionMode(QTableWidget.SingleSelection)
        self.events.setShowGrid(False)
        self.events.verticalHeader().setDefaultSectionSize(34)
        self.events.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.events.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        for index in (1, 3, 4):
            self.events.hideColumn(index)
        self.events.setFixedHeight(130)
        self.events.hide()
        self.events.itemSelectionChanged.connect(self._event_selection)
        self.events.doubleClicked.connect(self._correct_event)
        layout.addWidget(self.events)
        return box

    def _toggle_history(self):
        self.events.setVisible(self.events.isHidden())
        self._event_selection()
        if not self.events.isHidden():
            self.events.scrollToBottom()

    def _event_selection(self):
        total = self.events.rowCount()
        self.history.setEnabled(total > 0)
        self.history.setText(("展开记录" if self.events.isHidden() else "收起记录")
                             + f"  {total}" if total else "动作事件")
        row = self.events.currentRow()
        self.correct_button.setVisible(row >= 0 and total > 0)
        if row >= 0 and self.events.item(row, 6):
            text = self.events.item(row, 2).text() + " · " + self.events.item(row, 6).text()
            self.event_hint.setText(self.event_hint.fontMetrics().elidedText(text, Qt.ElideRight,
                                                                            self.event_hint.width()))
            self.event_hint.setToolTip(text)
        else:
            self.event_hint.setText("预览或控制时，触发的动作会出现在这里。")
            self.event_hint.setToolTip("")

    def _build_menu(self) -> None:
        file_menu = self.file_menu = QMenu(self)
        new_project = QAction("新建项目…", self)
        new_project.triggered.connect(lambda: self._new_project())
        self.new_action = new_project
        file_menu.addAction(new_project)
        self.default_action = file_menu.addAction("设为默认项目")
        self.default_action.triggered.connect(self._toggle_default_project)
        export_report = QAction("导出验收记录", self)
        export_report.triggered.connect(lambda: self.service.export_report())
        file_menu.addAction(export_report)
        open_data = QAction("打开数据目录", self)
        open_data.triggered.connect(self._open_data_dir)
        file_menu.addAction(open_data)
        file_menu.addSeparator()
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.help_menu = QMenu(self)
        guide = QAction("操作步骤", self)
        guide.triggered.connect(self._show_guide)
        help_menu.addAction(guide)
        about = QAction("后端状态", self)
        about.triggered.connect(self._show_backend_status)
        help_menu.addAction(about)

    def _connect_signals(self) -> None:
        service = self.service
        service.projectsChanged.connect(self._reload_projects)
        service.projectChanged.connect(self._on_project_changed)
        service.statusChanged.connect(self._on_status)
        service.sourceChanged.connect(self._on_source_changed)
        service.sourceFailed.connect(self._on_source_failed)
        service.sourceFinished.connect(self._on_source_finished)
        service.recordingStarted.connect(self._record_started)
        service.recordingFinished.connect(self._record_finished)
        service.recordingFailed.connect(self._record_failed)
        service.importFinished.connect(self._on_import_finished)
        service.importFailed.connect(self._import_failed)
        service.busyChanged.connect(self._refresh_start_button)
        service.predictionReady.connect(self._on_prediction)
        service.eventRaised.connect(self._on_event)
        service.trainingEvent.connect(self._on_training_event)
        service.versionsChanged.connect(self._on_versions)
        service.sessionChanged.connect(self._on_session_changed)
        service.sessionFailed.connect(self._on_session_failed)
        service.performanceUpdated.connect(self.control.on_performance)
        service.reportExported.connect(self._on_report)
        service.notice.connect(lambda text: self.statusBar().showMessage(text, 6000))
        service.error.connect(self._on_error)
        service.inferenceRate.connect(self._on_rate)

        self.teach.segmentRequested.connect(self._open_segment)
        self.teach.addRequested.connect(self.rules._add_class)
        self.teach.nextRequested.connect(lambda: self.tabs.setCurrentWidget(self.training))
        self.training.teachRequested.connect(lambda: self.tabs.setCurrentWidget(self.teach))
        self.control.trainRequested.connect(lambda: self.tabs.setCurrentWidget(self.training))
        self.control.rulesRequested.connect(lambda: self.tabs.setCurrentWidget(self.rules))
        self.control.usePreview.connect(lambda: self._activate_version(self._trial))
        self.teach.importRequested.connect(self._import_clip)
        self.rules.classAdded.connect(self._add_class)
        self.rules.actionRequested.connect(self._edit_action)
        self.rules.ruleRequested.connect(self._edit_rule)
        self.rules.ruleEnabledChanged.connect(self.service.set_rule_enabled)
        self.training.trainRequested.connect(self._start_training)
        self.training.activateRequested.connect(self._activate_version)
        self.training.previewRequested.connect(self._start_preview)
        self.training.compareRequested.connect(self._compare_versions)
        self.control.previewRequested.connect(self._start_preview)
        self.training.refreshRequested.connect(self.service.refresh_versions)
        self.control.startRequested.connect(self._start_control)
        self.control.stopRequested.connect(self._stop_control)

    # ------------------------------------------------------------ 项目
    def _restore_projects(self) -> None:
        self._reload_projects()
        index = self.project_box.findData(self._default_id) if self._default_id else -1
        if index < 0:
            last = self.settings.value("lastProject", "", type=str)
            index = max(0, self.project_box.findData(last))
        self.project_box.blockSignals(True)
        self.project_box.setCurrentIndex(index)
        self.project_box.blockSignals(False)
        self._project_selected(index)
        if (self._project and self._project["projectId"] == self._default_id
                and self._status.get("model", {}).get("ready")):
            self.service.preload_model()

    def _toggle_default_project(self) -> None:
        if not self._project:
            return
        pid = self._project["projectId"]
        self._default_id = "" if self._default_id == pid else pid
        self.settings.setValue(self._default_key, self._default_id)
        self._update_default_action()
        message = (f"以后启动时将打开「{self._project['name']}」" if self._default_id
                   else "已取消默认项目，以后启动时将打开上次使用的项目")
        self.statusBar().showMessage(message, 6000)

    def _update_default_action(self):
        pinned = self._project and self._project["projectId"] == self._default_id
        self.default_action.setText("取消默认项目" if pinned else "设为默认项目")

    def _reload_projects(self) -> None:
        projects = self.service.projects()
        current = (self.service.project or {}).get("projectId")
        self.project_box.blockSignals(True)
        try:
            self.project_box.clear()
            for item in projects:
                self.project_box.addItem(item["name"], item["projectId"])
            if not projects:
                self.project_box.addItem("（还没有项目，点「新建…」）", None)
            if current:
                self.project_box.setCurrentIndex(self.project_box.findData(current))
        finally:
            self.project_box.blockSignals(False)

    def _project_selected(self, index: int) -> None:
        project_id = self.project_box.itemData(index)
        if project_id:
            self.service.open_project(project_id)

    def _on_project_changed(self, project: Optional[dict]) -> None:
        if (self._project or {}).get("projectId") != (project or {}).get("projectId"):
            self.preview.reset_effects()
            self.events.setRowCount(0)
            self.events.hide()
            self._event_selection()
            self._versions = []
            self._trial = self._requested_version = self._activating_version = None
            self.tabs.setCurrentWidget(self.control if (project or {}).get("activeVersion") else self.teach)
            if project:
                self.settings.setValue("lastProject", project["projectId"])
        if (project or {}).get("categories") != (self._project or {}).get("categories"):
            self._trial = None
        self._project = project
        self._update_default_action()
        self.preview.set_roi(tuple(project["roi"]) if project else FULL_FRAME)
        self._roi_text()
        if project and self._activating_version == project.get("activeVersion") and self._activating_version:
            self._trial = self._activating_version = None
            self.tabs.setCurrentWidget(self.control)
        if self._autostart and project:
            self._autostart = False
            QTimer.singleShot(120, self._autoconnect)
        self.teach.refresh(project)
        self.rules.refresh(project)
        self.training.refresh(project, self._versions)
        if project is not None:
            self.service.refresh_versions()
        self._refresh_start_button()

    def _new_project(self, preset=True) -> None:
        roi = self.preview.roi() if self.preview.has_frame else FULL_FRAME
        self.service.stop_control()
        dialog = NewProjectDialog(roi, self, preset=preset)
        base = dialog.name.text()
        suffix = 2
        while self.project_box.findText(dialog.name.text()) >= 0:
            dialog.name.setText(f"{base} {suffix}")
            suffix += 1
        dialog.name.selectAll()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        payload = dialog.payload()
        self.service.create_project(**payload)

    def _add_class(self, name: str) -> None:
        if self.service.add_class(name) is not None:
            self.statusBar().showMessage(f"已新增类别「{name}」", 5000)

    def _edit_action(self, action: Optional[dict]) -> None:
        if self._project is None:
            return
        self.service.stop_control()
        dialog = ActionDialog(action, demo_programs_dir(), self, image=self.preview.snapshot())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.service.save_action(dialog.payload())

    def _edit_rule(self, rule: Optional[dict]) -> None:
        if self._project is None:
            return
        if not self._project.get("categories"):
            QMessageBox.information(self, "触发规则", "项目还没有类别")
            return
        if not self._project.get("actions"):
            QMessageBox.information(self, "触发规则", "请先在「响应动作」里添加 AR 组件或本机程序")
            return
        self.service.stop_control()
        dialog = RuleDialog(self._project, rule, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.service.save_rule(dialog.payload())

    # ------------------------------------------------------------ 帧源
    def _apply_source_controls(self):
        video = self.source_box.currentData() == "video"
        connected = video and self.service.source is not None
        self.video_path.setVisible(video and not connected and bool(self.video_path.text()))
        self.video_name.setVisible(connected)
        if connected:
            self.video_name.setText(Path(self.video_path.text()).name)
            self.video_name.setToolTip(self.video_path.text())
        self.browse.setVisible(video and bool(self.video_path.text()))
        self.browse.setText("更换录像" if connected else "浏览")
        self.device.setVisible(not video)
        self.status_source.setVisible(not video or not self.video_path.text())
        self.device.setEnabled(not self._opening and self.service.source is None)
        self.video_path.setReadOnly(self._opening or self.service.source is not None)
        self.source_box.setEnabled(not self._opening and not self._recording)
        self.browse.setEnabled(not self._opening and not self._recording)
        self.connect_button.setEnabled(not self._opening and not self._recording)
        self.connect_button.setText("连接中…" if self._opening else
                                    "断开" if self.service.source is not None else
                                    "选择录像" if video and not self.video_path.text() else "连接")

    def _source_selected(self):
        if self.service.source is not None:
            self.service.disconnect_source()
        self._apply_source_controls()
        if self.source_box.currentData() == "video":
            self.preview.clear_frame("请选择要回放的录像")
        else:
            self.preview.clear_frame("连接摄像头查看画面")

    def _browse_video(self):
        start = self.video_path.text().strip() or str(Path.cwd() / "fixtures" / "test-videos")
        path, _ = QFileDialog.getOpenFileName(self, "选择回放录像", start,
                                              "视频 (*.avi *.mp4 *.mkv);;所有文件 (*)")
        if path:
            self.video_path.setText(path)
            self.video_path.setToolTip(path)
            self._connect()

    def _toggle_source(self):
        if self.service.source is not None:
            self.service.disconnect_source()
        else:
            self._connect()

    def _connect(self):
        kind = self.source_box.currentData()
        if kind == "video":
            if not self.video_path.text().strip():
                self._browse_video()
                return
            path = Path(self.video_path.text().strip())
            if not path.is_file():
                self._on_error("请先选择一个存在的录像文件")
                return
        self._opening = True
        self._apply_source_controls()
        if kind == "camera":
            self.service.connect_source("camera", device_id=self.device.currentData())
        else:
            self.service.connect_source("video", path=path)

    def _autoconnect(self):
        if self.service.source or self._opening or self.service.is_recording:
            return
        if self._autoconnect_video is not None:
            self.source_box.setCurrentIndex(1)
            self.video_path.setText(str(self._autoconnect_video))
        elif self.source_box.currentData() != "camera":
            return
        self._connect()

    def _on_source_changed(self, info):
        self._ended = False
        if info is None:
            self.timer.stop()
            self.status_source.setText("")
            self.preview.clear_frame("正在连接…" if self._opening else "请连接摄像头或选择录像")
            self.preview.set_badge("仅预览", active=False)
        else:
            self._opening = False
            self.status_source.setText("已连接")
            self.status_source.setToolTip(info.describe())
            self._frame_id = 0
            self.preview.clear_frame("等待画面…")
            self.preview.set_badge("仅预览", active=False)
            self.timer.start()
        self._refresh_start_button()

    def _on_source_failed(self, message):
        self._opening = False
        self.timer.stop()
        if self.service.source is not None:
            self.service.disconnect_source()
        self.preview.clear_frame("连接失败，请检查设备或选择录像")
        self._on_error(message)
        self._refresh_start_button()

    def _on_source_finished(self) -> None:
        self.timer.stop()
        if self.service.loading:
            return
        self._ended = True
        self.statusBar().showMessage("录像播放结束，再次预览会从片头开始。", 7000)
        self.preview.set_badge("回放结束", active=False)
        self._refresh_start_button()

    def _pull_frame(self) -> None:
        frame = self.service.pull_frame(self._frame_id)
        if frame is None:
            if self.preview.effects.items:
                self.preview.update()
            return
        self._frame_id = frame.frame_id
        self.preview.set_frame(frame.bgr)

    def _on_roi_edited(self, roi) -> None:
        self.preview.set_roi(roi)
        self._roi_text()
        self.service.set_roi(roi)

    def _roi_text(self):
        full = self.preview.roi() == FULL_FRAME
        self.roi_label.setText("拖动框选识别区域 · 双击恢复全画面" if full else "已设置取景框 · 仅识别框内画面")
        self.roi_label.setToolTip(self.preview.roi_text())
        self.reset_roi.setVisible(not full)

    def _reset_roi(self) -> None:
        self.preview.set_roi(FULL_FRAME)
        self._on_roi_edited(FULL_FRAME)

    # ------------------------------------------------------------ 示教
    def _record_started(self, clip_id):
        self._recording = True
        self.teach.on_recording_started(clip_id)
        self.preview.set_badge("录制中", active=True)
        self._refresh_start_button()

    def _record_finished(self, clip):
        self._recording = False
        self.preview.set_badge("仅预览", active=False)
        self._refresh_start_button()
        self.teach.on_recording_finished(clip)

    def _record_failed(self, message):
        self._recording = False
        self.preview.set_badge("仅预览", active=False)
        self.teach.on_recording_failed(message)
        self._on_error(message)
        self._refresh_start_button()

    def _open_segment(self, clip):
        if self._project is None or self.service.project_dir is None or self._importing:
            return
        self.service.stop_control()
        try:
            dialog = SegmentDialog(clip, self._project, self.service.project_dir,
                                   self.service.add_class, self)
        except (ValueError, RuntimeError, OSError) as exc:
            self._on_error(f"无法打开录像，请检查原片是否还在原位置。{exc}")
            return
        target = dialog.label.findData(self.teach.target)
        if target >= 0:
            dialog.label.setCurrentIndex(target)
        dialog.lock_split(self.teach.split_for(clip.clip_id))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        payload = dialog.payload()
        self._project = self.service.project
        self._importing = True
        self._refresh_start_button()
        self.service.export_selection(clip, payload["start_ms"], payload["end_ms"],
                                      payload["class_id"], payload["split"], payload["sample_hz"])

    def _import_clip(self) -> None:
        start = str(Path.cwd() / "fixtures" / "test-videos")
        path, _ = QFileDialog.getOpenFileName(self, "导入示教原片", start,
                                              "视频 (*.avi *.mp4 *.mkv);;所有文件 (*)")
        if path:
            clip = self.service.register_clip(Path(path))
            if clip:
                self.teach._reload_clips(reset=True)
                self._open_segment(clip)

    def _import_failed(self, message):
        self._importing = False
        self._refresh_start_button()
        self._on_error(message)

    def _on_import_finished(self, summary: dict) -> None:
        self._importing = False
        result = summary.get("result") or {}
        if summary.get("correction"):
            self.statusBar().showMessage(
                f"纠正样本已入库：新增 {result.get('added', 0)}，"
                f"更新 {result.get('updated', 0)}", 8000)
        else:
            self.statusBar().showMessage(
                f"已接收 {result.get('acceptedCount', 0)} 帧"
                f"（此前已导入 {result.get('existingCount', 0)}）", 8000)
        self.teach.reload_samples(self._project)
        self.training.refresh(self._project, self._versions)
        self._refresh_start_button()
        if summary.get("correction"):
            self.tabs.setCurrentWidget(self.training)

    # ------------------------------------------------------------ 训练
    def _start_training(self) -> None:
        if self.service.session_id:
            self._stop_control()
        self.service.start_training()

    def _on_training_event(self, event: dict) -> None:
        self.training.on_event(event)
        if event.get("type") in ("finished", "failed"):
            self.training.refresh(self._project)
            self._trial = None

    def _activate_version(self, version_id):
        if version_id:
            self._activating_version = version_id
            self.service.activate_version(version_id)

    def _on_versions(self, versions) -> None:
        self._versions = list(versions or [])
        self.training.set_versions(self._versions)
        self._refresh_start_button()

    # ------------------------------------------------------------ 控制
    def _refresh_start_button(self):
        project = self._project
        self.pages.setCurrentWidget(self.workspace if project else self.welcome)
        pending = "正在保存样本" if self._importing else self.service.pending_operation
        busy = bool(pending or self._recording)
        running = bool(self.service.session_id or self.service.loading)
        for item in (self.new_button, self.files, self.project_box):
            item.setVisible(bool(project))
        for item in (self.rules, self.correct_button, self.preview, self.reset_roi):
            item.setEnabled(not busy)
        self.activity.setText(pending)
        self.activity.setVisible(bool(pending))
        for item in (self.new_button, self.new_action, self.project_box):
            item.setEnabled(not busy and not running)
        self._update_quick_stop()
        self.quick_stop.setText("停止并保存" if self._recording else
                                "停止控制" if self.service.session_mode == "control" else "停止预览")
        self._apply_source_controls()
        if not project:
            self.control.set_start_enabled(False, "请先创建项目")
            return
        self.teach.update_state(bool(pending or running), self._ended)
        self.training.update_state(busy or running)
        if running:
            return
        self.control.set_running(False, live=False)
        model = self._status.get("model") or {}
        trial = any(v["versionId"] == self._trial and not v["active"] for v in self._versions)
        if busy:
            self.control.set_start_enabled(False, pending or "请先停止录制")
            self.control.go_train.hide()
        elif not model.get("ready"):
            self.control.set_start_enabled(False, model.get("reason") or "尚未启用模型")
        elif self.service.source is None:
            self.control.set_start_enabled(False, "请连接摄像头或选择一条录像。")
            self.control.go_train.hide()
        else:
            self.control.set_start_enabled(True)
            enabled = any(r.get("enabled", True) for r in project.get("rules", []))
            live = self.service.source.live
            self.control.start.setVisible(bool(live and enabled))
            self.control.bind.setVisible(not enabled or bool(self._status.get("missingActionIds")))
            self.control.mode_label.setText(
                "还没有启用的规则。添加动作并设置触发条件后，就能查看反馈。" if not enabled else
                "有绑定程序缺失，请检查应用路径。" if self._status.get("missingActionIds") else
                "预览可显示 AR 组件。开始控制后还会启动绑定的程序。" if live else
                "录像从片头开始预览，可显示 AR 组件，不启动程序。")
        if trial and not busy:
            self.control.enable_trial.show()
            self.control.enable_trial.setText(f"启用刚预览的版本  {self._trial}")
            if model.get("ready"):
                self.control.mode_label.setText(f"当前启用 {project['activeVersion']}，刚才预览的是 {self._trial}。")
                self.control.start.setText("使用当前版本开始控制")
            else:
                self.control.mode_label.setText("预览结束。确认效果后可启用，或返回训练页。")
        else:
            self.control.start.setText("开始控制")

    def _update_quick_stop(self):
        recording_elsewhere = self._recording and self.tabs.currentWidget() is not self.teach
        recognizing_elsewhere = ((self.service.session_id or self.service.loading)
                                 and self.tabs.currentWidget() is not self.control)
        self.quick_stop.setVisible(bool(recording_elsewhere or recognizing_elsewhere))

    def _stop_activity(self):
        if self._recording:
            if self.service.is_recording:
                self.teach._toggle_record()
        elif self.service.session_id or self.service.loading:
            self._stop_control()

    def _start_preview(self, version_id=None):
        if self.service.start_preview(version_id):
            self._requested_version = version_id
            self.tabs.setCurrentWidget(self.control)
            self._show_loading()

    def _show_loading(self):
        self.control.set_running(True, live=False)
        self.control.mode_label.setText("正在加载模型，可停止")
        self.preview.set_badge("加载模型…", active=False)
        self._refresh_start_button()

    def _start_control(self) -> None:
        if not self.service.start_control():
            return
        self._show_loading()

    def _stop_control(self) -> None:
        self.performance_timer.stop()
        self.service.stop_control()
        self.control.set_running(False, live=False)
        self.preview.set_badge("仅预览", active=False)
        self.preview.set_prediction("")
        self._refresh_start_button()

    def _on_session_changed(self, session_id: str) -> None:
        self.preview.reset_effects(self._project if session_id else None)
        if session_id:
            live = self.service.session_mode == "control"
            self._trial = None if live else self._requested_version
            self._requested_version = None
            version = self.service.bridge.session_info(session_id)["versionId"]
            self.control.set_running(True, live=live, session_id=f"{session_id} · {version}")
            self.preview.set_badge("已开启触发" if live else "仅预览", active=live)
            self.performance_timer.start()
            self._refresh_start_button()
        else:
            self.control.set_running(False, live=False)
            self.preview.set_badge("仅预览", active=False)
            self.preview.set_prediction("")
            self.performance_timer.stop()
            self._refresh_start_button()

    def _on_session_failed(self, message: str) -> None:
        self._on_error(message)
        if self.service.session_id:
            self._stop_control()
        else:
            self.performance_timer.stop()
            self.control.set_running(False, live=False)
            self.preview.set_badge("仅预览", active=False)
            self._refresh_start_button()

    def _on_prediction(self, result: dict) -> None:
        self.preview.effects.observe(result)
        hint = self.service.sequence_hint(result.get("tMs", 0), result)
        self.control.on_result(self._project, result, hint)
        text, uncertain, _detail = prediction_text(self._project, result)
        self.preview.set_prediction("暂未识别" if text == "UNCERTAIN" else text, uncertain=uncertain)

    def _on_rate(self, rate: float) -> None:
        self.control.on_rate(rate)


    def _on_event(self, row: dict) -> None:
        if row.get("projectId") != (self._project or {}).get("projectId"):
            return
        self.preview.effects.trigger(row)
        self.preview.update()
        self.control.on_event(row)
        self._append_event(row)

    def _append_event(self, row: dict) -> None:
        index = self.events.rowCount()
        self.events.insertRow(index)
        values = [
            QTime.currentTime().toString("HH:mm:ss") if row.get("source") == "camera"
            else f"{float(row.get('tMs') or 0) / 1000:.2f} 秒",
            str(row.get("eventId", "—")),
            str(row.get("className", "—")),
            str(row.get("ruleType", "—")),
            str(row.get("actionName", "—")),
            row.get("target") or Path(str(row.get("program") or "")).name or "—",
            describe_launch(row),
        ]
        for column, text in enumerate(values):
            cell = QTableWidgetItem(text)
            if column == 1:
                cell.setData(Qt.UserRole, row.get("eventId"))
            if column == 6 and row.get("result") == "FAILED":
                cell.setForeground(Qt.darkRed)
            cell.setToolTip(" · ".join(values[1:]))
            self.events.setItem(index, column, cell)
        if self.events.isHidden() or self.events.currentRow() < 0:
            self.events.setCurrentCell(index, 0)
            self.events.scrollToBottom()
        self._event_selection()

    def _correct_event(self) -> None:
        index = self.events.currentRow()
        if index < 0 or self._project is None:
            return
        cell = self.events.item(index, 1)
        event_id = cell.data(Qt.UserRole) if cell else None
        if not event_id:
            return
        event = self.service.get_event(str(event_id))
        if event is None:
            event = {"eventId": event_id, "message": "后端没有返回该事件的记录。"}
        self.service.stop_control()
        dialog = CorrectionDialog(event, self._project, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        mapping = dialog.labels_by_frame()
        if not mapping:
            self.statusBar().showMessage("没有修改任何帧", 5000)
            return
        self._importing = True
        self._refresh_start_button()
        self.service.correct_frames(str(event_id), mapping)

    # ------------------------------------------------------------ 杂项
    def _on_status(self, status: dict) -> None:
        self._status = status or {}
        model = self._status.get("model") or {}
        text = ""
        if model.get("ready"):
            text = model["activeVersion"]
            count = sum(effect_id(a) != "none" for a in self._status.get("actions", []))
            if count:
                text += f"  ·  {count} 个 AR 绑定"
        self.control.model_label.setText(text)
        self._refresh_start_button()

    def _on_error(self, message: str) -> None:
        self.statusBar().showMessage(message, 10000)

    def _compare_versions(self, version_id):
        self.service.stop_control()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择复测清单（含动作 ID 和预期时间窗）", str(Path.cwd() / "fixtures"), "JSON (*.json)")
        if path:
            self.service.compare_versions(version_id, Path(path))

    def _on_report(self, exported: dict) -> None:
        path = exported.get("reportPath") if isinstance(exported, dict) else None
        self.statusBar().showMessage(f"验收记录已导出：{path}", 12000)
        if path:
            lines = []
            for version, result in exported.get("versions", {}).items():
                stats = result["totals"]
                lines.append(f"{version}  命中 {stats['hits']}/{stats['expected']}，"
                             f"误触 {stats['falseTriggers']}，漏触 {stats['misses']}")
            lines.append(f"已写入：\n{path}")
            QMessageBox.information(self, "验收记录", "\n".join(lines))

    def _open_data_dir(self) -> None:
        path = self.service.root.resolve()
        path.mkdir(parents=True, exist_ok=True)
        if not _reveal(path):
            QMessageBox.information(self, "数据目录", str(path))

    def _show_guide(self) -> None:
        QMessageBox.information(self, "操作步骤", (
            "内置项目可直接在「控制」页点击「识别预览」，试试竖拇指、打开水杯或依次做出 6、2、1。\n"
            "切换项目后，可在「文件」中将它设为默认项目。\n\n"
            "要自己训练模型，请按以下步骤操作。\n"
            "1. 新建项目。课堂预设已配好阅读台灯、点赞和示例程序。\n"
            "2. 在示教页选中类别，录制或导入示范。每类都要有样本，别忘了空闲。\n"
            "3. 确认画面和标签，保存标注。可点「继续标注」重复使用同一条录像。\n"
            "4. 自定义项目需要在规则与动作页选择 AR 组件或程序，再设置触发条件。\n"
            "5. 训练后先预览，满意再启用。录像只能预览，摄像头可开始控制。\n"
            "6. 按 Esc 停止。误触时可展开记录，选中要纠正的动作。"
        ))

    def _show_backend_status(self) -> None:
        status = self._status or {}
        model = status.get("model") or {}
        missing = status.get("missingActionIds") or []
        QMessageBox.information(self, "后端状态", (
            f"项目：{status.get('name') or '—'}\n"
            f"模型：{'已启用 ' + str(model.get('activeVersion')) if model.get('ready') else '未就绪（' + str(model.get('reason') or '未启用') + '）'}\n"
            f"绑定程序缺失：{', '.join(missing) if missing else '无'}\n"
            f"数据目录：{self.service.root}\n"
            f"模型目录：{self.service.bridge.model_dir}"
        ))

    def closeEvent(self, event: QCloseEvent) -> None:
        self.timer.stop()
        self.performance_timer.stop()
        self.service.shutdown()
        super().closeEvent(event)


def _reveal(path: Path) -> bool:
    """在资源管理器中打开目录；无桌面环境时返回 False。"""
    try:
        import subprocess
        import sys

        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return True
    except Exception:  # noqa: BLE001
        return False
