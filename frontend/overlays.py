"""在视频显示矩形内绘制反馈。坐标相对原片，所有时间均来自单调时钟。"""

import math
from dataclasses import dataclass
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPolygonF, QRadialGradient)
from PySide6.QtWidgets import QWidget

from backend.overlays import DEFAULT_POSITION, EFFECTS, effect_id

STANDBY = {"lamp", "fan"}
CAR_TIME = 3.6


@dataclass
class Item:
    kind: str
    position: tuple
    target: str = ""
    started: float | None = None


class OverlayScene:
    """只由真实规则事件激活。短暂的不确定帧不改变灯和风扇的状态。"""

    def __init__(self):
        self.items = {}

    def prepare(self, project):
        self.items.clear()
        enabled = {r["actionId"] for r in project.get("rules", []) if r.get("enabled", True)}
        for action in project.get("actions", []):
            kind = effect_id(action)
            if kind in STANDBY and action["actionId"] in enabled:
                self.items[action["actionId"]] = Item(kind, tuple(action.get("overlayPosition", DEFAULT_POSITION)))

    def trigger(self, row):
        kind = row.get("overlay")
        if kind not in EFFECTS or row.get("result") not in {"OVERLAY", "STARTED", "PREVIEW", "ALREADY_RUNNING"}:
            return
        key = row["actionId"]
        self.items[key] = Item(kind, tuple(row.get("overlayPosition", DEFAULT_POSITION)),
                               row["classId"], monotonic())

    def observe(self, result):
        if not result.get("confirmed"):
            return
        for key, item in list(self.items.items()):
            if item.started is None or item.target == result["stableClassId"] or item.kind == "car":
                continue
            if item.kind in STANDBY:
                item.started = None
            else:
                del self.items[key]

    def paint(self, p, rect):
        now = monotonic()
        # 优先显示已触发的组件。同一位置绑定多个动作时避免待机物体挡住动画。
        items = sorted(self.items.items(), key=lambda pair: pair[1].started or 0)
        visible = {}
        for key, item in items:
            elapsed = None if item.started is None else now - item.started
            if item.kind == "car" and elapsed >= CAR_TIME:
                del self.items[key]
                continue
            visible[item.position] = (item, elapsed)
        for item, elapsed in visible.values():
            draw_effect(p, rect, item.kind, item.position, elapsed)


def _gradient(x, y, x2, y2, *colors):
    grad = QLinearGradient(x, y, x2, y2)
    for i, color in enumerate(colors):
        grad.setColorAt(i / (len(colors) - 1), QColor(color))
    return grad


def _fill(p, brush):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(brush) if isinstance(brush, str) else brush)


def _stroke(p, color, width):
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))


def _oval(p, x, y, rx, ry, brush):
    _fill(p, brush)
    p.drawEllipse(QPointF(x, y), rx, ry)


def _box(p, x, y, w, h, r, brush):
    _fill(p, brush)
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def _poly(p, coords, brush):
    _fill(p, brush)
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in coords]))


def _glow(p, x, y, w, h, color, alpha):
    p.save()
    p.translate(x, y)
    p.scale(w, h)
    grad = QRadialGradient(0, 0, 1)
    tone = QColor(color)
    for pos, opacity in ((0, 1), (.48, .58), (1, 0)):
        tone.setAlpha(round(alpha * opacity))
        grad.setColorAt(pos, tone)
    _oval(p, 0, 0, 1, 1, grad)
    p.restore()


def _base(p, x):
    _glow(p, x, 82, 76, 14, "#12192e", 136)
    _oval(p, x, 76, 43, 11, "#122539")
    _oval(p, x, 72, 43, 11, _gradient(x-43, 72, x+43, 72, "#7d9aaa", "#365169", "#162d44"))
    _oval(p, x, 70, 39, 9, "#304963")
    _oval(p, x, 67, 13, 5, "#1d324a")


def _lamp(p, t):
    power = 0 if t is None else min(1., t * 4)
    _base(p, 42)
    arm = QPolygonF([QPointF(42, 67), QPointF(78, -12), QPointF(1, -80)])
    for shade, width in (("#0f1e33", 14), ("#496680", 10), ("#97b1be", 3)):
        _stroke(p, shade, width)
        p.drawPolyline(arm)
        p.translate(-1, -1)
    p.translate(3, 3)
    for x, y in ((42, 63), (77, -12), (1, -80)):
        _oval(p, x, y, 12, 12, "#172638")
        _oval(p, x-1, y-1, 9, 9, "#f5ad36")
        _oval(p, x-2, y-2, 4, 4, "#ffde87")
    if power:
        p.save()
        p.setOpacity(power)
        _glow(p, -68, 72, 117, 30, "#ffcd49", 190)
        _glow(p, -65, 69, 80, 19, "#fff7b3", 210)
        beam = _gradient(-38, -26, -63, 76, "#ebfff1ad", "#58ffe08a", "#10ffce45")
        _poly(p, [(-78, -45), (3, -22), (26, 75), (-159, 75)], beam)
        _glow(p, -45, -6, 104, 97, "#ffcd36", 118)
        p.restore()
    p.translate(-30, -52)
    p.rotate(18)
    _box(p, -13, -37, 26, 27, 8, "#173146")
    shell = QPainterPath(QPointF(-47, 20))
    shell.cubicTo(-37, -44, 35, -44, 47, 20)
    shell.closeSubpath()
    _fill(p, _gradient(-47, 0, 47, 0, "#cc520b", "#ffad22", "#ffdc67", "#ed730e"))
    p.drawPath(shell)
    _oval(p, 0, 20, 47, 10, "#b35c18")
    _oval(p, 0, 20, 43, 8, "#fff0a0" if power else "#704327")
    _oval(p, 0, 24, 15, 11, "#fffdda" if power else "#d0d1bf")
    if power:
        _glow(p, 0, 26, 63, 54, "#fff898", 189 * power)
        _oval(p, 0, 24, 14, 10, "#ffffef")


def _fan(p, t):
    _base(p, 0)
    _box(p, -9, -20, 18, 89, 7, _gradient(-9, 0, 9, 0, "#1f3347", "#92b0bd", "#213c54"))
    _oval(p, 0, -21, 76, 76, "#102438")
    _oval(p, 0, -24, 75, 75, _gradient(-74, -94, 74, 40, "#b9fff3", "#409c9c", "#19576d"))
    _oval(p, 0, -24, 68, 68, "#152f41")
    p.save()
    p.translate(0, -24)
    if t is not None:
        p.rotate(360 * (t - .25 * (1 - math.exp(-4*t))))
    blade = QPainterPath(QPointF(0, 0))
    blade.cubicTo(-5, -73, 54, -74, 40, -40)
    blade.cubicTo(33, -16, 16, -7, 0, 0)
    for _ in range(5):
        _fill(p, _gradient(0, 0, 35, -51, "#168495", "#52d9c4", "#baffeb"))
        p.drawPath(blade)
        p.rotate(72)
    p.restore()
    _stroke(p, "#8983adc1", 1.3)
    for rad in (31, 49, 63):
        p.drawEllipse(QPointF(0, -24), rad, rad)
    _oval(p, 0, -24, 17, 17, "#22405b")
    _oval(p, 0, -25, 12, 12, "#ffbb54" if t is not None else "#748ca5")
    if t is not None:
        for i in range(3):
            shift = (t*110+i*24) % 60
            _stroke(p, "#e0ffff", 3)
            p.drawLine(QPointF(-45-shift, -43+i*21), QPointF(-71-shift, -43+i*21))


def _like(p, t):
    _glow(p, 0, 72, 69, 12, "#152440", 100)
    p.translate(0, math.sin(3*t)*4)
    scale = 1 - math.exp(-7*t)*math.cos(13*t)
    p.scale(scale, scale)
    p.rotate(-9)
    hand = QPainterPath(QPointF(-40, -9))
    hand.cubicTo(-24, -16, -8, -45, -4, -71)
    hand.cubicTo(-2, -89, 30, -85, 23, -48)
    hand.lineTo(18, -27)
    hand.lineTo(59, -27)
    hand.cubicTo(78, -27, 76, -4, 65, 0)
    for i in range(3):
        x, y = 65-i*6, i*22
        hand.cubicTo(x+10, y+3, x+8, y+21, x-6, y+22)
    hand.lineTo(2, 66)
    hand.lineTo(-40, 56)
    hand.closeSubpath()
    _fill(p, _gradient(0, -74, 20, 65, "#ffed9d", "#ffcb50", "#ec8621"))
    p.setPen(QPen(QColor("#fff7d7"), 4))
    p.drawPath(hand)
    for i in range(3):
        _stroke(p, "#e49329", 3)
        p.drawLine(QPointF(42-i*5, i*22), QPointF(62-i*6, i*22))
    _box(p, -78, -14, 43, 80, 10, "#f3f7ff")
    _box(p, -74, -10, 35, 72, 8, _gradient(0, -10, 0, 62, "#63e1db", "#148989"))
    _oval(p, -56, 48, 5, 5, "#dcfffb")
    for i, (x, y) in enumerate([(-70, -60), (67, -65), (92, 31), (-15, -101)]):
        r = 11 + 5*math.sin(5*t+i*1.9)
        _poly(p, [(x-r, y), (x-3, y-3), (x, y-r*1.24), (x+3, y-3), (x+r, y), (x+3, y+3),
                 (x, y+r*1.24), (x-3, y+3)], "#fff3ab")


def _arrow(p, t):
    _glow(p, 0, 61, 86, 23, "#23fbe0", 160)
    for offset in (0, .5):
        v = (t*.85+offset) % 1
        _stroke(p, QColor(139, 255, 249, round(255*(1-v))), 3)
        p.drawEllipse(QPointF(0, 61), 25+56*v, 7+16*v)
    p.translate(0, math.sin(4*t)*9)
    _poly(p, [(-56, -25), (0, 42), (56, -25), (25, -25), (25, -85), (-25, -85), (-25, -25)], "#063d62")
    _poly(p, [(-56, -34), (0, 33), (56, -34), (25, -34), (25, -94), (-25, -94), (-25, -34)],
          _gradient(0, -94, 0, 31, "#c1ffff", "#37f1d1", "#0eabc1"))
    _poly(p, [(0, -94), (25, -94), (25, -34), (56, -34), (0, 33)], "#660d79bb")


def _car(p, t):
    # 在指定位置短暂停车，再驶离画面。
    _glow(p, 0, 36, 122, 16, "#122133", 174)
    for i in range(3):
        x = -100-(t*290+i*25)%60
        _stroke(p, "#cfffffff", 3)
        p.drawLine(QPointF(x, -7+i*12), QPointF(x-25-i*9, -7+i*12))
    _box(p, -94, -9, 188, 36, 13, _gradient(0, -9, 0, 27, "#ff9952", "#f94231", "#a61129"))
    _poly(p, [(-75, -7), (-41, -46), (16, -46), (61, -7)], "#ed352c")
    _poly(p, [(-61, -9), (-37, -40), (-20, -40), (-20, -9)], "#173250")
    _poly(p, [(-13, -9), (-13, -40), (12, -40), (48, -9)], _gradient(0, -40, 12, -7, "#b1edf7", "#204360"))
    _box(p, -44, 1, 82, 5, 2, "#fff9df")
    _box(p, 70, -3, 22, 9, 4, "#fff6be")
    _glow(p, 93, 1, 28, 14, "#ffdd5c", 165)
    for x in (-56, 55):
        _oval(p, x, 25, 22, 22, "#141f34")
        _oval(p, x, 25, 13, 13, "#d2e3ec")
        p.save()
        p.translate(x, 25)
        p.rotate(800*(min(t, 1.2)+max(t-2.4, 0)))
        _stroke(p, "#455773", 4)
        for _ in range(3):
            p.drawLine(QPointF(-9, 0), QPointF(9, 0))
            p.rotate(60)
        p.restore()
        _oval(p, x, 25, 4, 4, "#ffae37")


_RENDER = {"lamp": _lamp, "fan": _fan, "like": _like, "arrow": _arrow, "car": _car}


def draw_effect(p, rect, kind, position, t):
    if kind not in _RENDER or rect.isEmpty():
        return
    p.save()
    try:
        p.setClipRect(rect, Qt.IntersectClip)
        p.setRenderHint(QPainter.Antialiasing)
        unit = min(rect.width(), rect.height()) / 480
        margin = 112 * unit
        x = max(margin, min(rect.width()-margin, position[0]*rect.width()))
        y = max(margin, min(rect.height()-margin, position[1]*rect.height()))
        if kind == "car":
            if t < 1.2:
                x -= (x+margin)*(1-t/1.2)**2
            elif t > 2.4:
                x += (rect.width()-x+2*margin)*((t-2.4)/1.2)**2
        p.translate(rect.left()+x, rect.top()+y)
        p.scale(-unit if kind in STANDBY and position[0] < .5 else unit, unit)
        _RENDER[kind](p, t)
    finally:
        p.restore()

class PlacementPreview(QWidget):
    """从当前视频取一张干净的底图。点击或拖动时只修改动作的锚点。"""

    def __init__(self, image, position, parent=None):
        super().__init__(parent)
        self.image = image
        self.position = tuple(position)
        self.kind = "none"
        self.started = monotonic()
        self.setFixedHeight(218)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("AR 组件位置")
        self.setFocusPolicy(Qt.StrongFocus)
        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self.update)

    def select(self, kind):
        self.kind = kind
        self.started = monotonic()
        if kind in EFFECTS:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _bounds(self):
        box = QRectF(self.rect())
        if self.image and not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            box.setSize(size.toSizeF())
            box.moveCenter(QRectF(self.rect()).center())
        return box

    def _move(self, x, y):
        self.position = tuple(round(min(1., max(0., v)), 4) for v in (x, y))
        self.update()

    def mousePressEvent(self, event):
        r = self._bounds()
        if event.buttons() & Qt.LeftButton and r.contains(event.position()):
            self._move((event.position().x()-r.left())/r.width(),
                       (event.position().y()-r.top())/r.height())

    def mouseMoveEvent(self, event):
        self.mousePressEvent(event)

    def keyPressEvent(self, event):
        offsets = {Qt.Key_Left: (-.03, 0), Qt.Key_Right: (.03, 0),
                   Qt.Key_Up: (0, -.03), Qt.Key_Down: (0, .03)}
        if event.key() in offsets:
            dx, dy = offsets[event.key()]
            self._move(self.position[0]+dx, self.position[1]+dy)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        r = self._bounds()
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            path = QPainterPath()
            path.addRoundedRect(QRectF(self.rect()), 10, 10)
            p.setClipPath(path)
            p.fillRect(self.rect(), QColor("#111c30"))
            if self.image and not self.image.isNull():
                p.setRenderHint(QPainter.SmoothPixmapTransform)
                p.drawImage(r, self.image)
            else:
                p.fillRect(r, _gradient(0, 0, 0, r.height(), "#203652", "#101d33"))
                p.setPen(QPen(QColor("#415873"), 2, Qt.SolidLine, Qt.RoundCap))
                for x in range(12, self.width(), 20):
                    for y in range(9, self.height(), 20):
                        p.drawPoint(x, y)
            t = monotonic() - self.started
            draw_effect(p, r, self.kind, self.position, t % CAR_TIME if self.kind == "car" else t)
