"""客户端的主题、矢量图标和首次使用页。"""

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

BLUE = "#4356db"
INK = "#41506b"
MUTED = "#64748b"

STYLE = """
QMainWindow, QDialog, QWidget#canvas { background: #f3f5fa; }
QWidget { color: #1c2941; font: 14px "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"; }
QLabel { background: transparent; }
QFrame#paper { background: white; border-radius: 14px; border: 1px solid #e0e5f0; }
QFrame#header { background: white; border-bottom: 1px solid #e1e6ef; }
QLabel#brand { font: bold 19px "Segoe UI"; color: #172341; }
QLabel#title { font-size: 19px; font-weight: 600; }
QLabel#hero { font-size: 28px; font-weight: bold; }
QLabel#strong { font-size: 15px; font-weight: 600; }
QLabel#muted, QStatusBar, QStatusBar QLabel { color: #66758c; font-size: 13px; }
QLabel#accent { font-weight: 600; color: #4356db; }
QLabel#fine { font-size: 12px; color: #718099; }
QStatusBar { background: transparent; padding-left: 16px; }
QStatusBar::item { border: none; }
QPushButton, QToolButton {
    background: #fff; border: 1px solid #d8dfeb; border-radius: 8px;
    min-height: 32px; padding: 0 11px; color: #31405a; font-size: 13px; font-weight: 500;
}
QPushButton:hover, QToolButton:hover, QPushButton:checked {
    background: #f1f4ff; color: #3649c1; border-color: #98a7f7;
}
QPushButton:pressed, QToolButton:pressed { background: #e0e7ff; }
QPushButton#link, QToolButton#link { background: transparent; border-color: transparent; color: #4053c9; padding: 0 5px; }
QPushButton#link:hover, QToolButton#link:hover { background: #edf1ff; }
QPushButton#primary, QPushButton#danger, QPushButton#live {
    background: #4356db; color: white; border: 1px solid transparent;
    font-size: 14px; font-weight: 600; min-height: 39px;
}
QPushButton#primary:hover { background: #3447c9; }
QPushButton#primary:pressed { background: #2639b2; }
QPushButton#danger { background: #c13d50; }
QPushButton#danger:hover { background: #a42e41; }
QPushButton#live { background: #117569; }
QPushButton#live:hover { background: #0b6157; }
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#live:disabled,
QPushButton#danger:disabled, QPushButton#link:disabled {
    background: #eff2f7; border-color: transparent; color: #8996a9;
}
QPushButton#choice, QPushButton#choiceBlue { min-height: 80px; background: #fff; border: 1px solid #dae1ed; border-radius: 12px; padding: 0; }
QPushButton#choiceBlue { background: #f3f5ff; border-color: #c7d1ff; }
QPushButton#choice:hover, QPushButton#choiceBlue:hover { border-color: #5266e1; background: #edf1ff; }
QPushButton:focus, QPushButton#choice:focus, QPushButton#choiceBlue:focus { border-color: #576ee4; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    border: 1px solid #d9e1ed; border-radius: 7px; background: #ffffff;
    padding: 0 8px; min-height: 32px; selection-background-color: #465bdb;
}
QComboBox:hover, QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #7b8eeb; }
QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled { background: #f4f6fa; color: #74819a; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow { image: none; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 19px; }
QSlider::groove:horizontal { height: 5px; background: #d8def0; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #5367df; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; background: #4356db; margin: -5px 0; border-radius: 7px; }
QPushButton::menu-indicator { subcontrol-position: right center; right: 7px; }
QPushButton#menu { padding: 0 21px 0 10px; }
QPushButton#tall { min-height: 39px; }
QComboBox QAbstractItemView, QMenu, QListWidget {
    background: white; selection-background-color: #e9eeff; selection-color: #3245b3;
    border: 1px solid #dfe5ee; padding: 4px;
}
QMenu::item { padding: 8px 26px 8px 14px; }
QMenu::item:selected { background: #edf1ff; color: #3346af; border-radius: 5px; }
QMenu::separator { height: 1px; background: #edf0f6; margin: 5px 8px; }
QTabWidget::pane { border: none; background: white; }
QTabBar::tab { background: #f0f3f8; padding: 10px 3px; color: #627089; border-radius: 7px; }
QTabBar::tab:selected { color: white; background: #4356db; font-weight: 600; }
QTabBar::tab:hover:!selected { background: #e4e9f6; }
QTabBar { background: #f0f3f8; border-radius: 8px; }
QGroupBox { border: none; margin: 17px 0 0 0; padding: 10px 0 0 0; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 0; }
QScrollArea, QScrollArea > QWidget > QWidget { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #d0d8e6; border-radius: 4px; min-height: 32px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QTableWidget { background: #fff; border: 1px solid #e3e8f1; border-radius: 8px;
    selection-background-color: #ebefff; selection-color: #3246bc; font-size: 13px; outline: 0; }
QTableWidget::item { border-bottom: 1px solid #eef1f7; padding: 2px 4px; }
QTableWidget::item:hover:!selected { background: #f6f8fd; }
QHeaderView::section { background: #f4f6fa; color: #66748c; font-size: 12px; padding: 6px; border: none; }
QProgressBar { border: none; background: #e9edf6; border-radius: 4px; max-height: 8px; }
QProgressBar::chunk { background: #4b60de; border-radius: 4px; }
QSplitter::handle { background: transparent; }
QToolTip { background: #1d2a43; border: 0; padding: 6px; color: white; }
"""

_PATHS = {
    "plus": "M5 12h14M12 5v14",
    "right": "M5 12h14m-6-6 6 6-6 6",
    "back": "M19 12H5m6-6-6 6 6 6",
    "next": "M9 5l7 7-7 7",
    "down": "M5 9l7 7 7-7",
    "focus": "M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
    "camera": "M3 7h4l2-3h6l2 3h4v13H3zM8 13a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
    "play": "M7 4l13 8-13 8z",
    "stop": "M6 6h12v12H6z",
    "record": "M5 12a7 7 0 1 0 14 0 7 7 0 1 0-14 0",
    "import": "M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6",
    "done": "M4 13l5 5L20 6",
    "empty": "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0",
    "help": "M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M9 9a3 3 0 1 1 4 3q-1 .5-1 2m0 3v.1",
    "book": "M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14",
    "folder": "M2 5h8l2 3h10v12H2zM2 11h20",
    "history": "M3 5v5h5M3.5 10a9 9 0 1 1 1 7M12 7v5l4 2",
    "settings": "M3 6h9m4 0h5M3 12h2m4 0h12M3 18h10m4 0h4M14 4v4M7 10v4m8 2v4",
    "lock": "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 4v3",
    "spark": "M10 3c0 5 3 9 8 9-5 0-8 4-8 9 0-5-3-9-8-9 5 0 8-4 8-9M19 2v5m-2.5-2.5h5",
}


def svg(source):
    return QSvgRenderer(QByteArray(source.encode("utf-8")))


def icon(name, color=INK, size=18):
    if name == "brand":
        body = ('<rect width="24" height="24" rx="7" fill="#4356db"/>'
                '<circle cx="12" cy="12" r="3" fill="#a3f0df"/>'
                '<path d="M5 10V6h5m4 0h5v4m0 4v4h-5m-4 0H5v-4" stroke="white" '
                'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>')
    else:
        body = (f'<path d="{_PATHS[name]}" stroke="{color}" stroke-width="1.8" '
                'stroke-linecap="round" stroke-linejoin="round" fill="none"/>')
    pixels = QPixmap(2 * size, 2 * size)
    pixels.fill(Qt.transparent)
    painter = QPainter(pixels)
    svg(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>').render(painter)
    painter.end()
    pixels.setDevicePixelRatio(2)
    return QIcon(pixels)


class SelectBox(QComboBox):
    """下拉箭头在各 Windows 主题下保持可见，鼠标滚动不会误切项目或标签。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.arrow = icon("down", MUTED, 15)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        self.arrow.paint(painter, self.width() - 22, (self.height() - 15) // 2, 15, 15)
        painter.end()

    def wheelEvent(self, event):
        event.ignore()


def label(text, role="muted", wrap=False):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(role)
    if wrap:
        item.setWordWrap(True)
        item.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return item


def button(text, slot, glyph=None, role=""):
    item = QPushButton(text)
    item.setObjectName(role)
    item.setCursor(Qt.PointingHandCursor)
    if glyph:
        color = "white" if role in ("primary", "danger", "live") else BLUE if role == "link" else INK
        item.setIcon(icon(glyph, color))
        item.setIconSize(QSize(17, 17))
    item.clicked.connect(slot)
    return item


def restyle(item, name):
    if item.objectName() != name:
        item.setObjectName(name)
        item.style().unpolish(item)
        item.style().polish(item)
        item.update()


def paper():
    frame = QFrame()
    frame.setObjectName("paper")
    return frame

# The illustration scales with the available space and is independent of camera access.
_ART = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 440">
<circle cx="221" cy="218" r="181" fill="#e2e8ff"/>
<circle cx="221" cy="218" r="159" fill="none" stroke="#fbfcff" stroke-width="2" stroke-dasharray="4 8"/>
<g transform="rotate(-9 210 210)">
<rect x="68" y="86" width="286" height="261" rx="29" fill="#b8c6fb"/>
<rect x="68" y="77" width="286" height="260" rx="29" fill="#fff"/>
<rect x="80" y="89" width="262" height="236" rx="20" fill="#566ae9"/>
<path fill="#495ed9" d="M80 251q115 22 262-107v161a20 20 0 0 1-20 20H100a20 20 0 0 1-20-20z"/>
<path d="M106 146v-27h28m155 0h28v27m0 122v27h-28m-155 0h-28v-27" stroke="#c8d4ff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
<g transform="rotate(7 208 214)">
<path d="M165 209q18-8 35-33c9-14 9-43 15-48 8-7 24 0 25 19q1 14-6 36h40c23 0 24 25 8 28 13 8 9 24-3 27 8 9 4 21-7 24 6 14-4 24-18 24h-47q-17 0-42-8z" fill="#3548bf"/>
<path d="M165 199q18-8 35-33c9-14 9-43 15-48 8-7 24 0 25 19q1 14-6 36h40c23 0 24 25 8 28 13 8 9 24-3 27 8 9 4 21-7 24 6 14-4 24-18 24h-47q-17 0-42-8z" fill="#ffcf9a"/>
<path d="M165 199q18-8 35-33c9-14 9-43 15-48 6-5 15-2 18 3-7 1-11 7-13 22-5 31-23 57-55 69z" fill="#ffe2ba"/>
<path d="M280 201h-15m13 27h-17m8 24h-13m-22-79-6 15" stroke="#e99c6e" stroke-width="4" stroke-linecap="round"/>
<rect x="124" y="193" width="51" height="95" rx="12" fill="#69d4c6"/>
<rect x="124" y="187" width="47" height="95" rx="12" fill="#99f1df"/>
<circle cx="148" cy="264" r="5" fill="#198e90"/>
</g></g>
<g transform="rotate(11 336 314)">
<rect x="262" y="252" width="150" height="130" rx="25" fill="#adc1f7"/>
<rect x="262" y="244" width="150" height="130" rx="25" fill="#fff"/>
<path d="M279 285h115v64h-46q-10 10-21 0h-48z" fill="#233877"/>
<path d="M287 271q35-3 50 11v62q-16-13-50-9z" fill="#a5f1e2"/>
<path d="M387 271q-35-3-50 11v62q16-13 50-9z" fill="#65ccbf"/>
<path d="M297 288q15-1 28 5m-28 9q15-1 28 5m25-14 24-5m-24 19 24-5" stroke="#248684" stroke-width="3.5" fill="none" stroke-linecap="round"/>
</g>
<circle cx="342" cy="74" r="35" fill="#fff"/><circle cx="342" cy="74" r="29" fill="#1aab95"/>
<path d="M329 74l9 9 17-18" fill="none" stroke="white" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M55 51q0 23 23 23-23 0-23 23 0-23-23-23 23 0 23-23M398 153q0 17 17 17-17 0-17 17 0-17-17-17 17 0 17-17" fill="#f2ae52"/>
<circle cx="69" cy="340" r="8" fill="#64caba"/><circle cx="173" cy="388" r="5" fill="#7181e9"/>
</svg>"""


class Cover(QWidget):
    def __init__(self):
        super().__init__()
        self.art = svg(_ART)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(Qt.white)
        painter.setPen(Qt.NoPen)
        side = min(self.width(), self.height())
        self.art.render(painter, QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side))
        painter.end()


class WelcomeCard(QFrame):
    def sizeHint(self):
        return QSize(960, 490)

    def hasHeightForWidth(self):
        return False


class Welcome(QWidget):
    create = Signal(bool)

    def __init__(self):
        super().__init__()
        frame = WelcomeCard()
        frame.setObjectName("paper")
        frame.setMaximumSize(960, 504)
        frame.setMinimumSize(740, 408)
        frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(22, 26, 46, 26)
        layout.setSpacing(20)
        layout.addWidget(Cover(), 10)
        actions = QVBoxLayout()
        actions.setSpacing(15)
        actions.addStretch()
        actions.addWidget(label("创建第一个项目", "hero"))
        actions.addWidget(label("录下示范，用手势触发 AR 组件或打开应用。"))
        actions.addSpacing(5)
        self.demo = self._choice(True, "课堂演示", "竖拇指点赞，翻开书点亮台灯")
        self.blank = self._choice(False, "自定义项目", "从空白开始，自己设置手势和反馈")
        actions.addWidget(self.demo)
        actions.addWidget(self.blank)
        actions.addSpacing(3)
        privacy = QHBoxLayout()
        lock = QLabel()
        lock.setPixmap(icon("lock", MUTED).pixmap(15, 15))
        privacy.addWidget(lock)
        privacy.addWidget(label("录像和模型保存在本机", "fine"), 1)
        actions.addLayout(privacy)
        actions.addStretch()
        layout.addLayout(actions, 10)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(34, 18, 34, 18)
        outer.addWidget(frame, 1, Qt.AlignCenter)

    def _choice(self, preset, title, caption):
        item = button("", lambda: self.create.emit(preset), role="choiceBlue" if preset else "choice")
        item.setAccessibleName(title)
        item.setAccessibleDescription(caption)
        item.setMinimumHeight(80)
        layout = QHBoxLayout(item)
        layout.setContentsMargins(17, 0, 15, 0)
        layout.setSpacing(14)
        symbol = QLabel()
        symbol.setPixmap(icon("book" if preset else "plus", BLUE, 26).pixmap(26, 26))
        layout.addWidget(symbol)
        text = QVBoxLayout()
        text.setSpacing(5)
        text.addStretch()
        text.addWidget(label(title, "strong"))
        text.addWidget(label(caption, "muted"))
        text.addStretch()
        layout.addLayout(text, 1)
        arrow = QLabel()
        arrow.setPixmap(icon("next", BLUE).pixmap(17, 17))
        layout.addWidget(arrow)
        for child in item.findChildren(QLabel):
            child.setAttribute(Qt.WA_TransparentForMouseEvents)
        return item
