"""预览控件：显示原图、绘制取景框、拖拽框选。

预览只绘制在控件上，不改动送入推理的画面（README §4.1）。窗口坐标经
``frontend.geometry`` 换算回原帧归一化坐标，并计入缩放与留白。
"""

from typing import Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .design import icon
from .overlays import OverlayScene
from .geometry import (FULL_FRAME, Roi, describe_roi, roi_from_drag, to_widget_rect)

BACKGROUND = QColor("#172239")
FRAME_ROI = QColor("#2fd48a")
DIMMER = QColor(8, 14, 18, 150)
TEXT = QColor("#e8f1f5")


class PreviewWidget(QWidget):
    """等比显示一帧 BGR 图像，并支持在画面上重新框选取景框。"""

    roiEdited = Signal(tuple)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(290, 130)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.CrossCursor)
        self.effects = OverlayScene()
        self._image: Optional[QImage] = None
        self._frame_size: Tuple[int, int] = (0, 0)
        self._roi: Roi = FULL_FRAME
        self._placeholder = "连接摄像头查看画面"
        self._empty_icon = icon("camera", "#d7e2ff", 36)
        self._badge = "仅预览"
        self._badge_active = False
        self._prediction = ""
        self._prediction_uncertain = False
        self._drag_start: Optional[QPointF] = None
        self._drag_now: Optional[QPointF] = None

    # ------------------------------------------------------------- 数据
    def set_frame(self, bgr) -> None:
        height, width = bgr.shape[:2]
        image = QImage(bgr.data, width, height, bgr.strides[0], QImage.Format_BGR888)
        self._image = image.copy()  # 拷贝一份，脱离 numpy 缓冲区的生命周期
        self._frame_size = (width, height)
        self.update()

    def snapshot(self):
        return QImage(self._image) if self._image is not None else None

    def reset_effects(self, project=None):
        self.effects.prepare(project or {})
        self.update()

    def clear_frame(self, placeholder: str = "连接摄像头查看画面") -> None:
        self.reset_effects()
        self._drag_start = self._drag_now = None
        self._image = None
        self._frame_size = (0, 0)
        self._placeholder = placeholder
        self._prediction = ""
        self.update()

    def set_roi(self, roi: Roi) -> None:
        self._roi = tuple(roi)
        self.update()

    def roi(self) -> Roi:
        return self._roi

    def set_badge(self, text: str, *, active: bool) -> None:
        self._badge, self._badge_active = text, active
        self.update()

    def set_prediction(self, text: str, *, uncertain: bool = False) -> None:
        self._prediction, self._prediction_uncertain = text, uncertain
        self.update()

    @property
    def has_frame(self) -> bool:
        return self._image is not None

    # ------------------------------------------------------------- 交互
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._image is not None:
            self._drag_start = event.position()
            self._drag_now = event.position()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            self._drag_now = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_start is None or event.button() != Qt.LeftButton:
            return
        start, end = self._drag_start, event.position()
        self._drag_start = self._drag_now = None
        roi = roi_from_drag((start.x(), start.y()), (end.x(), end.y()),
                            self._frame_size, (self.width(), self.height()))
        self.update()
        if roi is not None and roi != self._roi:
            self._roi = roi
            self.roiEdited.emit(roi)

    def mouseDoubleClickEvent(self, event) -> None:
        """双击恢复整幅画面。"""
        if self._image is not None and self._roi != FULL_FRAME:
            self._roi = FULL_FRAME
            self.roiEdited.emit(FULL_FRAME)

    # ------------------------------------------------------------- 绘制
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(self.rect()), 10, 10)
        painter.setClipPath(outline)
        painter.fillRect(self.rect(), BACKGROUND)
        if self._image is None:
            self._paint_placeholder(painter)
        else:
            self._paint_frame(painter)
        painter.end()

    def _paint_placeholder(self, painter: QPainter) -> None:
        cx, cy = self.width() / 2, self.height() / 2
        painter.setPen(QPen(QColor("#293955"), 2, Qt.SolidLine, Qt.RoundCap))
        if self.height() > 195:
            for x in range(-7, 8):
                for y in range(-4, 5):
                    if x*x + 2*y*y > 9 and x*x + 2*y*y < 46:
                        painter.drawPoint(QPointF(cx + x*19, cy - 24 + y*18))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#2c3e62"))
        painter.drawEllipse(QPointF(cx, cy - 23), 34, 34)
        self._empty_icon.paint(painter, int(cx - 18), int(cy - 41), 36, 36)
        painter.setPen(TEXT)
        font = QFont(self.font())
        font.setPixelSize(15)
        painter.setFont(font)
        painter.drawText(QRectF(8, cy + 22, self.width()-16, 30), Qt.AlignCenter, self._placeholder)

    def _paint_frame(self, painter: QPainter) -> None:
        rect = self._display_rect()
        painter.drawImage(rect, self._image)
        self._paint_roi(painter, rect)
        self.effects.paint(painter, rect)
        self._paint_badge(painter)
        self._paint_prediction(painter)
        self._paint_drag(painter)

    def _display_rect(self) -> QRectF:
        frame_w, frame_h = self._frame_size
        widget_w, widget_h = self.width(), self.height()
        if min(frame_w, frame_h, widget_w, widget_h) <= 0:
            return QRectF(0, 0, 0, 0)
        scale = min(widget_w / frame_w, widget_h / frame_h)
        width, height = frame_w * scale, frame_h * scale
        return QRectF((widget_w - width) / 2, (widget_h - height) / 2, width, height)

    def _paint_roi(self, painter: QPainter, rect: QRectF) -> None:
        if self._roi == FULL_FRAME:
            return
        x, y, w, h = to_widget_rect(self._roi, self._frame_size, (self.width(), self.height()))
        box = QRectF(x, y, w, h)
        # 框外压暗，突出实际送入推理的区域（四条边带，避免整幅重绘透明）
        painter.setPen(Qt.NoPen)
        painter.setBrush(DIMMER)
        for band in (QRectF(rect.left(), rect.top(), rect.width(), max(0.0, box.top() - rect.top())),
                     QRectF(rect.left(), box.bottom(), rect.width(),
                            max(0.0, rect.bottom() - box.bottom())),
                     QRectF(rect.left(), box.top(), max(0.0, box.left() - rect.left()), box.height()),
                     QRectF(box.right(), box.top(), max(0.0, rect.right() - box.right()), box.height())):
            if band.width() > 0 and band.height() > 0:
                painter.drawRect(band)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(FRAME_ROI, 2))
        painter.drawRect(box)
        painter.setBrush(FRAME_ROI)
        for corner in (box.topLeft(), box.topRight(), box.bottomLeft(), box.bottomRight()):
            painter.drawRect(QRectF(corner.x() - 2.5, corner.y() - 2.5, 5, 5))
        painter.setBrush(Qt.NoBrush)

    def _paint_badge(self, painter: QPainter) -> None:
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text = self._badge
        width = metrics.horizontalAdvance(text) + 18
        box = QRectF(12, 12, width, metrics.height() + 8)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#b6362f") if self._badge_active else QColor(20, 32, 40, 210))
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(TEXT)
        painter.drawText(box, Qt.AlignCenter, text)
        painter.setBrush(Qt.NoBrush)

    def _paint_prediction(self, painter: QPainter) -> None:
        if not self._prediction:
            return
        font = QFont(self.font())
        font.setPointSize(13)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text = self._prediction
        width = metrics.horizontalAdvance(text) + 20
        box = QRectF(12, self.height() - metrics.height() - 20, min(width, self.width() - 24),
                     metrics.height() + 10)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(120, 96, 30, 220) if self._prediction_uncertain
                         else QColor(16, 84, 62, 220))
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(TEXT)
        painter.drawText(box, Qt.AlignCenter, text)
        painter.setBrush(Qt.NoBrush)

    def _paint_drag(self, painter: QPainter) -> None:
        if self._drag_start is None or self._drag_now is None:
            return
        box = QRectF(self._drag_start, self._drag_now).normalized()
        painter.setPen(QPen(FRAME_ROI, 1, Qt.DashLine))
        painter.setBrush(QColor(47, 212, 138, 40))
        painter.drawRect(box)
        painter.setBrush(Qt.NoBrush)

    # ------------------------------------------------------------- 辅助
    def roi_text(self) -> str:
        return describe_roi(self._roi)
