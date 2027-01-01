"""Chapter list, chapter detail and edit-mode controls of the portable editor."""
import os
from html import escape
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from qtpy.QtCore import (
    QByteArray, QEvent, QItemSelection, QItemSelectionModel, QMimeData, QObject, QPoint, QPointF, QRect, QSize, Qt,
    QThread, QTimer, Signal,
)
from qtpy.QtGui import (
    QColor, QDrag, QIcon, QImage, QImageReader, QKeySequence, QPainter, QPalette, QPen, QPixmap, QPolygonF,
    QPlatformSurfaceEvent, QResizeEvent,
)
from qtpy.QtWidgets import (
    QAbstractItemView, QApplication, QBoxLayout, QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QWIDGETSIZE_MAX,
    QListWidget, QListWidgetItem, QMenu, QProgressBar, QPushButton, QShortcut, QSizePolicy,
    QSplitter, QStackedWidget, QStyle, QStyledItemDelegate, QStyleOption, QStyleOptionViewItem, QToolButton,
    QVBoxLayout, QWidget,
)

from ballontranslator.utils.logger import logger
from ballontranslator.utils.shared import PORTABLE_APP_ID, PORTABLE_APP_NAME, PORTABLE_LAUNCHER, TITLEBAR_HEIGHT
from .icon_rendering import render_svg_pixmap
from .mainwindowbars import TitleBarToolBtn

if TYPE_CHECKING:
    from .mainwindow import MainWindow
    from .portable_chapter_ui import PortableChapter

ICON = Path(os.environ['BT_PORTABLE_TOOLS']) / 'icon.svg'
FOLDER_ROLE = Qt.ItemDataRole.UserRole
BADGE_ROLE = Qt.ItemDataRole.UserRole + 1
PAGE_ROLE = Qt.ItemDataRole.UserRole + 2
GROUP_ROLE = Qt.ItemDataRole.UserRole + 3
# [row of the list, place in its stack]; the place is -1 where the item stands for its whole row.
PLACE_ROLE = Qt.ItemDataRole.UserRole + 4
# Box number of a 需检查 entry; 0 for the whole page.
BOX_ROLE = Qt.ItemDataRole.UserRole + 5

# Colours per theme. The brand crimson fills buttons in both themes; text in that
# hue is lightened on the dark theme, where #8e2946 would be hard to read.
THEMES = {
    False: dict(strong='#24262b', muted='#858b96', panel='#e3e6ee', viewer='#dde1e9', line='rgba(0, 0, 0, 22)',
                hover='rgba(0, 0, 0, 12)', accent='#8e2946', accent_hover='#a3324f', accent_text='#8e2946',
                accent_soft='rgba(142, 41, 70, 30)', error='#c43c3c', review='#b7791f', done='#2e9e5a',
                thumbs='rgba(0, 0, 0, 10)', card='#eceef4', card_line='rgba(0, 0, 0, 40)'),
    True: dict(strong='#d7dce6', muted='#727b8e', panel='#22262d', viewer='#1d2026', line='rgba(255, 255, 255, 20)',
               hover='rgba(255, 255, 255, 12)', accent='#8e2946', accent_hover='#a3324f', accent_text='#e3849f',
               accent_soft='rgba(227, 132, 159, 34)', error='#ee6a6a', review='#e3a443', done='#4cc27a',
               thumbs='rgba(255, 255, 255, 8)', card='#2a2e36', card_line='rgba(255, 255, 255, 34)'),
}

# Page navigation and 待完成 / 已完成, shared between the preview and the editor.
PAGE_STYLE = """
QLabel#PageNumber {{ color: {strong}; background: transparent; }}
QToolButton#TurnPage {{
    border: 1px solid {line}; border-radius: 4px; background: transparent; color: {strong};
    min-width: 22px; min-height: 22px; padding: 0; font-size: 16px; font-weight: 600;
}}
QToolButton#TurnPage:hover {{ color: {accent_text}; border-color: {accent_text}; background: {hover}; }}
QToolButton#TurnPage:pressed {{ background: {accent_soft}; }}
QToolButton#TurnPage:disabled {{ color: {muted}; border-color: transparent; background: transparent; }}
QPushButton#PageMark {{
    border: 1px solid {line}; padding: 2px 10px; background: transparent; color: {muted}; border-radius: 0;
}}
QPushButton#PageMark[edge="first"] {{ border-top-left-radius: 4px; border-bottom-left-radius: 4px; }}
QPushButton#PageMark[edge="last"] {{ border-top-right-radius: 4px; border-bottom-right-radius: 4px; }}
QPushButton#PageMark:hover {{ color: {strong}; }}
QPushButton#PageMark[edge="first"]:checked {{
    background: {hover}; border-color: {review}; color: {review}; font-weight: 600;
}}
QPushButton#PageMark[edge="last"]:checked {{
    background: {hover}; border-color: {done}; color: {done}; font-weight: 600;
}}
QPushButton#PageMark:disabled {{ color: {line}; }}
"""

WORKBENCH_STYLE = PAGE_STYLE + """
QWidget#CrimsonWorkbench QLabel {{ background: transparent; }}
QWidget#CrimsonWorkbench QSplitter::handle {{ background: {line}; }}
QFrame#ChapterPanel {{ background: {panel}; }}
QLabel#PanelTitle {{ font-size: 15px; font-weight: 600; color: {strong}; }}
QLabel#PanelCount, QLabel#ChapterMeta, QLabel#DetailMeta, QLabel#PageCaption,
QLabel#EmptyNote, QLabel#SpaceHint {{ color: {muted}; }}
QLabel#ChapterName {{ font-weight: 600; color: {strong}; }}
QLabel#ChapterMeta[tone="accent"] {{ color: {accent_text}; }}
QLabel#ChapterMeta[tone="error"] {{ color: {error}; }}
QLabel#ChapterMeta[tone="review"] {{ color: {review}; }}
QPushButton#AllButton {{
    padding: 4px 14px; border-radius: 5px; font-weight: 600;
    background: {accent}; border: 1px solid {accent}; color: white;
}}
QPushButton#AllButton:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton#AllButton[pausing="true"] {{ background: transparent; color: {accent_text}; border-color: {accent_text}; }}
QPushButton#AllButton[pausing="true"]:hover {{ background: {accent_soft}; }}
QPushButton#AllButton:disabled {{ background: transparent; border-color: {line}; color: {muted}; }}
QToolButton#ImportButton {{
    border: 1px solid {line}; border-radius: 5px; background: transparent;
    color: {strong}; font-size: 16px; padding: 0 0 2px 0;
}}
QToolButton#ImportButton:hover {{ border-color: {accent_text}; color: {accent_text}; }}
QToolButton#ImportButton::menu-indicator {{ image: none; width: 0; }}
QToolButton#SelectButton {{
    border: 1px solid {line}; border-radius: 5px; background: transparent; color: {strong}; padding: 0 8px;
}}
QToolButton#SelectButton:hover {{ border-color: {accent_text}; color: {accent_text}; }}
QToolButton#SelectButton:checked {{ background: {accent_soft}; border-color: {accent_text}; color: {accent_text}; }}
QFrame#SelectionBar {{ background: {panel}; border-top: 1px solid {line}; }}
QPushButton#BarButton {{
    border: 1px solid {line}; border-radius: 5px; padding: 3px 10px; background: transparent; color: {strong};
}}
QPushButton#BarButton:hover {{ border-color: {accent_text}; color: {accent_text}; }}
QPushButton#BarButton[key="delete"]:hover {{ border-color: {error}; color: {error}; }}
QPushButton#BarButton[key="done"] {{ background: {accent}; border-color: {accent}; color: white; font-weight: 600; }}
QPushButton#BarButton[key="done"]:hover {{ background: {accent_hover}; }}
QPushButton#BarButton:disabled {{ color: {muted}; border-color: {line}; }}
QListWidget#ChapterList {{ border: none; background: transparent; outline: none; }}
QListWidget#ChapterList::item {{ border-radius: 7px; margin: 1px 8px; }}
QListWidget#ChapterList::item:selected {{ background: {accent_soft}; }}
QListWidget#ChapterList::item:hover:!selected {{ background: {hover}; }}
QToolButton#RowAction {{
    border: 1px solid {line}; border-radius: 15px; background: transparent;
    color: {strong}; font-weight: 600;
}}
QToolButton#RowAction:hover {{ border-color: {accent_text}; color: {accent_text}; }}
QToolButton#RowAction[state="queued"] {{ background: {accent}; border-color: {accent}; color: white; }}
QToolButton#RowAction[state="queued"]:hover {{ background: {accent_hover}; }}
QToolButton#RowAction[state="running"] {{ border: 2px solid {accent_text}; color: {accent_text}; }}
QToolButton#RowAction[state="error"] {{ border-color: {error}; color: {error}; }}
QToolButton#RowAction[state="done"] {{ border-color: {done}; color: {done}; }}
QToolButton#RowAction[state="review"] {{ border-color: {review}; color: {review}; }}
QToolButton#RowAction[state="resume"] {{ border-color: {review}; color: {review}; }}
QToolButton#RowAction[state="loading"], QToolButton#RowAction[state="empty"] {{ color: {muted}; }}
QProgressBar#RowProgress {{ border: none; background: {line}; border-radius: 1px; }}
QFrame#StackBack, QFrame#StackCard {{ background: {card}; border: 1px solid {card_line}; border-radius: 7px; }}
QFrame#StackCard:hover {{ border-color: {muted}; }}
QToolButton#GroupArrow {{ border: none; border-radius: 12px; background: transparent; color: {muted}; padding: 0; }}
QToolButton#GroupArrow:hover {{ background: {hover}; }}
QFrame#TreeGuide {{ background: {card_line}; }}
QFrame#DropLine {{ background: {accent_text}; border-radius: 1px; }}
QCheckBox#RowCheck {{ background: transparent; spacing: 0px; }}
QProgressBar#RowProgress::chunk {{ background: {accent_text}; border-radius: 1px; }}
QLabel#DetailTitle {{ font-size: 18px; font-weight: 600; color: {strong}; }}
QLabel#EmptyTitle {{ font-size: 19px; font-weight: 600; color: {strong}; }}
QPushButton#PrimaryButton {{
    background: {accent}; color: white; border: none; border-radius: 5px;
    padding: 6px 18px; font-weight: 600;
}}
QPushButton#PrimaryButton:hover {{ background: {accent_hover}; }}
QPushButton#PrimaryButton:disabled {{ background: {line}; color: {muted}; }}
QPushButton#ChapterRun, QPushButton#ChapterMore {{
    border: 1px solid {accent_text}; border-radius: 5px; padding: 5px 10px;
    background: transparent; color: {accent_text}; font-weight: 600;
}}
QPushButton#ChapterRun[split="true"] {{ border-top-right-radius: 0; border-bottom-right-radius: 0; }}
QPushButton#ChapterMore[split="true"] {{
    border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: none; padding: 5px 7px;
}}
QPushButton#ChapterRun:hover, QPushButton#ChapterMore:hover {{ background: {accent_soft}; }}
QPushButton#QuietButton {{
    border: 1px solid {line}; border-radius: 5px; padding: 5px 16px; background: transparent; color: {strong};
}}
QPushButton#QuietButton:hover {{ border-color: {accent_text}; color: {accent_text}; }}
QPushButton#LinkButton {{ border: none; background: transparent; color: {muted}; padding: 5px 8px; }}
QPushButton#LinkButton:hover {{ color: {accent_text}; }}
QPushButton#LinkButton:disabled {{ color: {line}; }}
QPushButton#LinkButton[pending="true"] {{ color: {review}; font-weight: 600; }}
QPushButton#CompareMode {{
    border: 1px solid {line}; padding: 3px 16px; background: transparent; color: {muted}; border-radius: 0;
}}
QPushButton#CompareMode[edge="first"] {{ border-top-left-radius: 5px; border-bottom-left-radius: 5px; }}
QPushButton#CompareMode[edge="last"] {{ border-top-right-radius: 5px; border-bottom-right-radius: 5px; }}
QPushButton#CompareMode:hover {{ color: {strong}; }}
QPushButton#CompareMode:checked {{ background: {accent}; border-color: {accent}; color: white; }}
QListWidget#PageThumbs {{
    border: none; outline: none; background: {thumbs}; border-radius: 8px; color: {muted}; padding: 4px 0;
    font-size: 12px;
}}
QListWidget#PageThumbs::item {{ border-radius: 6px; border: 2px solid transparent; }}
QListWidget#PageThumbs::item:hover:!selected {{ background: {hover}; }}
QListWidget#PageThumbs::item:selected {{ background: {accent_soft}; border-color: {accent_text}; color: {strong}; }}
QWidget#CrimsonWorkbench QLabel#PagePane {{ background: {viewer}; border-radius: 8px; color: {muted}; }}
QLabel#CheckTitle {{ font-weight: 600; color: {review}; }}
QLabel#CheckHint {{ color: {muted}; font-size: 12px; }}
QListWidget#CheckList {{
    border: none; outline: none; background: {thumbs}; border-radius: 8px; color: {strong}; padding: 4px;
}}
QListWidget#CheckList::item {{ border-radius: 6px; padding: 5px 6px; border-left: 3px solid {review}; margin: 2px 0; }}
QListWidget#CheckList::item:hover {{ background: {hover}; }}
QListWidget#CheckList::item:selected {{ background: {accent_soft}; color: {strong}; }}
QWidget#CrimsonWorkbench QLabel#PaneTag {{
    background: rgba(18, 20, 26, 165); color: white; border-radius: 4px; padding: 2px 8px; font-size: 12px;
}}
"""

NOTICE_STYLE = """
QFrame#CrimsonNotice {{
    background: {card}; border: 1px solid {card_line}; border-left: 3px solid {accent_text}; border-radius: 6px;
}}
QFrame#CrimsonNotice QLabel {{ background: transparent; color: {strong}; }}
QPushButton#NoticeUndo {{
    border: none; background: transparent; color: {accent_text}; font-weight: 600; padding: 2px 10px;
}}
QPushButton#NoticeUndo:hover {{ text-decoration: underline; }}
QToolButton#NoticeClose {{
    border: none; background: transparent; color: {strong}; font-size: 16px; padding: 2px 5px;
}}
QToolButton#NoticeClose:hover {{ background: {hover}; border-radius: 4px; }}
"""

STEP_STYLE = PAGE_STYLE + """
QWidget#PageStepBar {{ background: transparent; }}
QComboBox#PageStepChoice {{
    border: 1px solid {line}; border-radius: 4px; padding: 1px 8px; background: transparent;
    height: 20px; min-height: 20px; max-height: 20px;
}}
QPushButton#RunPageStep {{
    background: {accent}; color: white; border: none; border-radius: 4px; padding: 3px 14px; font-weight: 600;
}}
QPushButton#RunPageStep:hover {{ background: {accent_hover}; }}
QLabel#CheckPlace {{ background: transparent; color: {review}; font-weight: 600; }}
QPushButton#CheckNav {{
    border: 1px solid {line}; border-radius: 4px; padding: 2px 10px; background: transparent; color: {strong};
}}
QPushButton#CheckNav:hover {{ border-color: {accent_text}; color: {accent_text}; }}
"""


def _set_taskbar_properties(hwnd: int, launcher: Optional[Path]) -> None:
    """Use the portable launcher for the taskbar group. Clear its properties before HWND destruction."""
    try:
        from pythoncom import VT_LPWSTR
        from win32com.propsys import pscon, propsys

        store = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
        # Windows reads the relaunch details when the window's AppUserModelID changes.
        properties = (
            (pscon.PKEY_AppUserModel_RelaunchCommand, f'"{launcher}"'),
            (pscon.PKEY_AppUserModel_RelaunchDisplayNameResource, PORTABLE_APP_NAME),
            (pscon.PKEY_AppUserModel_RelaunchIconResource, f'{launcher},0'),
            (pscon.PKEY_AppUserModel_ID, PORTABLE_APP_ID),
        )
        for key, value in properties:
            variant = propsys.PROPVARIANTType(value, VT_LPWSTR) if launcher else propsys.PROPVARIANTType(None)
            store.SetValue(key, variant)
    except Exception as error:
        # A shell integration failure must not prevent opening or closing the editor.
        logger.warning('Could not update the Windows taskbar icon: %s', error)


def _point(event) -> QPoint:
    """An event's position under Qt 5 and Qt 6."""
    return event.position().toPoint() if hasattr(event, 'position') else event.pos()


def _restyle(widget: QWidget, name: str, value) -> None:
    """Set a dynamic style property; it only applies after a re-polish."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class ElideLabel(QLabel):
    """Single-line text that shortens with an ellipsis instead of widening its panel."""

    def __init__(self, parent: QWidget, name: str):
        super().__init__(parent)
        self.setObjectName(name)
        self.full = ''
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text: str) -> None:
        if text != self.full:
            self.full = text
            self._elide()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        self.setText(self.fontMetrics().elidedText(self.full, Qt.TextElideMode.ElideRight, max(self.width(), 12)))


class PagePreview(QLabel):
    """A scaled page with a small tag in its corner naming what it shows."""

    def __init__(self, parent: QWidget, tag: str):
        super().__init__(parent)
        self.setObjectName('PagePane')
        self.image = QPixmap()
        self.key = None
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 140)
        self.setWordWrap(True)
        self.tag = QLabel(tag, self)
        self.tag.setObjectName('PaneTag')
        self.tag.move(10, 10)

    def set_tag(self, text: str) -> None:
        if text != self.tag.text():
            self.tag.setText(text)
            self.tag.adjustSize()

    def show_page(self, path: Optional[Path], placeholder: str = '') -> None:
        stamp = path.stat().st_mtime_ns if path is not None and path.is_file() else None
        key = (path, stamp, placeholder)
        if key == self.key:
            return
        self.key = key
        self.image = QPixmap()
        if stamp is not None:
            reader = QImageReader(str(path))
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid() and max(size.width(), size.height()) > 1800:
                reader.setScaledSize(size.scaled(QSize(1800, 1800), Qt.AspectRatioMode.KeepAspectRatio))
            self.image = QPixmap.fromImage(reader.read())
        if self.image.isNull():
            self.clear()
            self.setText(placeholder if stamp is None else '这张图片无法预览，可在精修画布中查看')
        else:
            self.fit_image()

    def fit_image(self) -> None:
        if not self.image.isNull():
            self.setPixmap(self.image.scaled(self.size() - QSize(16, 16), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit_image()


class ThumbLoader(QThread):
    """Decode small page thumbnails off the Qt thread."""
    loaded = Signal(str, QImage)

    def __init__(self, folder: Path, names: list[str], parent: QObject):
        super().__init__(parent)
        self.folder, self.names = folder, names

    def run(self) -> None:
        for name in self.names:
            if self.isInterruptionRequested():
                return
            reader = QImageReader(str(self.folder / name))
            reader.setAutoTransform(True)
            size = reader.size()
            if size.isValid():
                reader.setScaledSize(size.scaled(QSize(108, 150), Qt.AspectRatioMode.KeepAspectRatio))
            image = reader.read()
            if not image.isNull():
                self.loaded.emit(name, image)


class PageBadgeDelegate(QStyledItemDelegate):
    """Draw each page as a thumbnail over its number, with a badge naming what the page lacks.

    The strip is a list view rather than an icon view: an icon view centres a short
    column vertically, leaving a gap above the first page.
    """

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        option.decorationPosition = QStyleOptionViewItem.Position.Top
        option.displayAlignment = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom

    def paint(self, painter: QPainter, option, index) -> None:
        super().paint(painter, option, index)
        badge = index.data(BADGE_ROLE)
        if not badge:
            return
        painter.save()
        font = painter.font()
        font.setBold(True)
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.0))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        rect = QRect(option.rect.left() + 9, option.rect.top() + 9,
                     metrics.horizontalAdvance(badge) + 12, metrics.height() + 4)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(214, 137, 16))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor('white'))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, badge)
        painter.restore()


class ChapterRow(QWidget):
    """One chapter in the list, or the content of a stack's own row.

    A chapter inside a stack is indented beside a guide line.
    """

    def __init__(self, title: str, tip: str, parent: QWidget, nested: bool = False):
        super().__init__(parent)
        self.guide = None
        if nested:
            self.guide = QFrame(self)
            self.guide.setObjectName('TreeGuide')
        self.name = ElideLabel(self, 'ChapterName')
        self.name.set_full_text(title)
        self.setToolTip(tip)
        self.meta = ElideLabel(self, 'ChapterMeta')
        self.bar = QProgressBar(self)
        self.bar.setObjectName('RowProgress')
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(3)
        self.bar.hide()
        self.action = QToolButton(self)
        self.action.setObjectName('RowAction')
        self.action.setFixedSize(30, 30)
        self.action.setCursor(Qt.CursorShape.PointingHandCursor)
        # Shown while picking chapters. The list item owns the selection and the box only
        # shows it, so a click on the box reaches the list like a click on the row.
        self.check = QCheckBox(self)
        self.check.setObjectName('RowCheck')
        self.check.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.check.hide()
        text = QVBoxLayout()
        text.setSpacing(3)
        text.addWidget(self.name)
        text.addWidget(self.meta)
        text.addWidget(self.bar)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(42 if nested else 12, 8, 10, 8)
        layout.setSpacing(10)
        layout.addWidget(self.check)
        layout.addLayout(text, 1)
        layout.addWidget(self.action)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.guide is not None:
            self.guide.setGeometry(20, 0, 1, self.height())

    def show_state(self, state: str, meta: str, glyph: str, tip: str, progress: Optional[int]) -> None:
        self.meta.set_full_text(meta)
        self.meta.setToolTip(tip if state == 'error' else '')
        tone = {'running': 'accent', 'error': 'error', 'review': 'review', 'resume': 'review'}.get(state, '')
        _restyle(self.meta, 'tone', tone)
        self.action.setText(glyph)
        self.action.setToolTip(tip)
        self.action.setEnabled(state not in ('done', 'review', 'loading', 'empty'))
        _restyle(self.action, 'state', state)
        self.bar.setVisible(progress is not None)
        if progress is not None:
            self.bar.setValue(progress)


class StackArrow(QToolButton):
    """A stack's arrow, painted as a chevron that points right when closed and down when open.

    Font arrows such as ▸ come out a few pixels wide, too faint to find on the card.
    The round hover background comes from the stylesheet.
    """

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.expanded = False
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def set_expanded(self, expanded: bool) -> None:
        self.expanded = expanded
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        option = QStyleOption()
        option.initFrom(self)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, option, painter, self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self.palette().color(QPalette.ColorRole.ButtonText), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        x, y = self.width() / 2, self.height() / 2
        if self.expanded:
            points = (QPointF(x - 4.5, y - 2.2), QPointF(x, y + 2.3), QPointF(x + 4.5, y - 2.2))
        else:
            points = (QPointF(x - 2.2, y - 4.5), QPointF(x + 2.3, y), QPointF(x - 2.2, y + 4.5))
        painter.drawPolyline(QPolygonF(points))


class GroupRow(QWidget):
    """A folder or archive of several chapters, drawn as a stack; the arrow on its left shows or hides them."""

    def __init__(self, name: str, folders: list[Path], titles: list[str], index: int, number: int,
                 parent: QWidget):
        super().__init__(parent)
        self.folders = folders
        # Index among the stacks, and among all rows of the list.
        self.index, self.number = index, number
        self.expanded = False
        self.items: list[QListWidgetItem] = []
        self.back = QFrame(self)
        self.back.setObjectName('StackBack')
        self.card = QFrame(self)
        self.card.setObjectName('StackCard')
        self.card.setAttribute(Qt.WidgetAttribute.WA_Hover)
        names = '\n'.join(titles[:12])
        more = f'\n…另有 {len(folders) - 12} 章' if len(folders) > 12 else ''
        self.row = ChapterRow(name, f'{name}\n\n{names}{more}', self.card)
        # Checked, unchecked or partly checked by the chapters picked from the stack.
        self.row.check.setTristate(True)
        self.action = self.row.action
        self.action.setProperty('group', index)
        self.arrow = StackArrow(self.card)
        self.arrow.setObjectName('GroupArrow')
        self.arrow.setFixedSize(24, 24)
        self.arrow.setCursor(Qt.CursorShape.PointingHandCursor)
        self.arrow.setProperty('group', index)
        # The arrow leads the row, centred on the guide line of the chapters below it (x = 20),
        # so the title lines up with theirs.
        self.row.layout().setContentsMargins(8, 8, 10, 8)
        self.row.layout().insertWidget(0, self.arrow)
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.row)
        self.set_expanded(False)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        width, height = self.width() - 4, self.height() - 4
        self.back.setGeometry(4, 4, width, height)
        self.card.setGeometry(0, 0, width, height)

    def set_expanded(self, expanded: bool) -> None:
        self.expanded = expanded
        self.arrow.set_expanded(expanded)
        tip = '收起这一摞' if expanded else f'展开这一摞的 {len(self.folders)} 章'
        self.arrow.setToolTip(tip)
        self.arrow.setAccessibleName(tip)

    def show_state(self, *state) -> None:
        self.row.show_state(*state)


class ChapterListView(QListWidget):
    """The chapter list. Dragging a row moves it between rows, a stack as a whole;
    a chapter inside a stack moves only among that stack's chapters.

    Files dropped from outside are taken by the owner's event filter first.
    """
    # A row moved before the row at the target (the row count moves it to the end).
    row_moved = Signal(int, int)
    # A chapter of the stack at a row moved before the chapter at the target place.
    chapter_moved = Signal(int, int, int)
    MIME = 'application/x-crimson-chapter-row'

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        # Off while picking chapters, where a press toggles a chapter instead.
        self.moving = True
        self.press: Optional[tuple[QPoint, QListWidgetItem]] = None
        # (row, place) being dragged, the place -1 for a whole row; and where it would go.
        self.dragged: Optional[tuple[int, int]] = None
        self.target: Optional[int] = None
        self.line = QFrame(self.viewport())
        self.line.setObjectName('DropLine')
        self.line.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.line.hide()

    def cancel_move(self) -> None:
        """Forget a press or drag whose rows are being rebuilt."""
        self.press, self.dragged, self.target = None, None, None
        self.line.hide()

    def mousePressEvent(self, event) -> None:
        self.press = None
        if (self.moving and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            item = self.itemAt(_point(event))
            if item is not None:
                self.press = (_point(event), item)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.press is not None and event.buttons() & Qt.MouseButton.LeftButton:
            start, item = self.press
            if (_point(event) - start).manhattanLength() >= QApplication.startDragDistance():
                self.press = None
                self.drag_item(item, _point(event))
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self.press = None
        super().mouseReleaseEvent(event)

    def drag_item(self, item: QListWidgetItem, point: QPoint) -> None:
        number, place = item.data(PLACE_ROLE)
        self.dragged, self.target = (number, place), None
        mime = QMimeData()
        mime.setData(self.MIME, QByteArray())
        drag = QDrag(self)
        drag.setMimeData(mime)
        widget = self.itemWidget(item)
        if widget is not None:
            drag.setPixmap(widget.grab())
            drag.setHotSpot(point - self.visualItemRect(item).topLeft())
        try:
            drag.exec(Qt.DropAction.MoveAction)
        finally:
            self.cancel_move()
            self.stopAutoScroll()
            self.setState(QAbstractItemView.State.NoState)

    def ours(self, event) -> bool:
        return self.dragged is not None and event.mimeData().hasFormat(self.MIME) and event.source() is self

    def dragEnterEvent(self, event) -> None:
        if self.ours(event):
            # The dragging state lets the base class scroll near the edges.
            self.setState(QAbstractItemView.State.DraggingState)
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        # The base class scrolls when the pointer nears an edge.
        super().dragMoveEvent(event)
        if not self.ours(event):
            return
        found = self.drop_target(_point(event))
        self.target = found[0] if found is not None else None
        if found is None:
            self.line.hide()
            event.ignore()
            return
        width = self.viewport().width()
        self.line.setGeometry(10, max(0, found[1] - 1), width - 20, 2)
        self.line.show()
        self.line.raise_()
        event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self.line.hide()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        if not self.ours(event):
            super().dropEvent(event)
            return
        dragged, target = self.dragged, self.target
        self.cancel_move()
        if target is None:
            event.ignore()
            return
        event.acceptProposedAction()
        number, place = dragged
        if place < 0:
            self.row_moved.emit(number, target)
        else:
            self.chapter_moved.emit(number, place, target)

    def drop_target(self, point: QPoint) -> Optional[tuple[int, int]]:
        """Where the dragged row or chapter would go, and the line's height; None where it cannot."""
        number, place = self.dragged
        spans: dict[int, list[int]] = {}
        chapters: list[tuple[int, int, int]] = []
        for index in range(self.count()):
            item = self.item(index)
            if item.isHidden():
                continue
            rect = self.visualItemRect(item)
            row, spot = item.data(PLACE_ROLE)
            span = spans.setdefault(row, [rect.top(), rect.bottom()])
            span[0], span[1] = min(span[0], rect.top()), max(span[1], rect.bottom())
            if row == number and spot >= 0:
                chapters.append((spot, rect.top(), rect.bottom()))
        y = point.y()
        if place < 0:
            # Between rows: before the first row whose middle is below the pointer.
            target, line = len(spans), max((span[1] for span in spans.values()), default=0) + 1
            for row, (top, bottom) in sorted(spans.items()):
                if y < (top + bottom) // 2:
                    target, line = row, top
                    break
            return None if target in (number, number + 1) else (target, line)
        # Among the chapters of its own stack only.
        top, bottom = spans.get(number, (0, -1))
        if not top <= y <= bottom or not chapters:
            return None
        target, line = len(chapters), chapters[-1][2] + 1
        for spot, first, last in chapters:
            if y < (first + last) // 2:
                target, line = spot, first
                break
        return None if target in (place, place + 1) else (target, line)


class ChapterPanel(QFrame):
    """The chapter list, one row per dropped item. An item of one chapter is a
    plain row; a larger one is a collapsible stack with its chapters indented
    below it. The rows come from the chapter list, which owns their order,
    names and open stacks; the panel reports what the user changes."""
    action_clicked = Signal(object)
    group_clicked = Signal(object)
    selected = Signal(object)
    # A stack opened or closed: its row in the list, and whether it is open.
    toggled = Signal(int, bool)
    # Right-click on chapters: the chapters, the stack's row in the list (-1 for chapters) and the global point.
    menu_requested = Signal(object, int, object)
    # While picking chapters: the selection changed, or a button of the selection bar was clicked.
    selection_changed = Signal()
    bulk_requested = Signal(str)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName('ChapterPanel')
        self.rows: dict[Path, ChapterRow] = {}
        self.items: dict[Path, QListWidgetItem] = {}
        self.groups: list[GroupRow] = []
        self.group_of: dict[Path, GroupRow] = {}
        # Each chapter's row in the list and its place in that row.
        self.places: dict[Path, tuple[int, int]] = {}
        self.entries: list[tuple[str, list[Path], bool]] = []
        self.titles: dict[Path, str] = {}
        self._rebuilding = False
        # Picking chapters: rows show check boxes, a click adds or removes one, and the bar below acts on them.
        self.selecting = False
        self.shown: Optional[Path] = None
        header = QHBoxLayout()
        header.setContentsMargins(16, 14, 12, 10)
        header.setSpacing(8)
        # The heading counts the picked chapters while picking; the narrow header has no room for both.
        self.heading = QLabel('章节', self)
        self.heading.setObjectName('PanelTitle')
        self.count = QLabel(self)
        self.count.setObjectName('PanelCount')
        self.import_button = QToolButton(self)
        self.import_button.setObjectName('ImportButton')
        self.import_button.setText('+')
        self.import_button.setFixedSize(30, 28)
        self.import_button.setToolTip('导入漫画文件夹、图片、PDF 或压缩包（也可以直接拖进窗口）')
        self.import_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.import_button)
        self.import_folder = menu.addAction('导入漫画文件夹…')
        self.import_images = menu.addAction('导入图片、PDF 或压缩包…')
        self.import_button.setMenu(menu)
        self.all_button = QPushButton('全部开始', self)
        self.all_button.setObjectName('AllButton')
        self.all_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.select_button = QToolButton(self)
        self.select_button.setObjectName('SelectButton')
        self.select_button.setText('多选')
        self.select_button.setCheckable(True)
        self.select_button.setFixedHeight(28)
        self.select_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.select_button.setToolTip('勾选多章一起操作；也可以按住 Ctrl 或 Shift 点选')
        self.select_button.toggled.connect(self.set_selecting)
        header.addWidget(self.heading)
        header.addWidget(self.count)
        header.addStretch()
        header.addWidget(self.select_button)
        header.addWidget(self.import_button)
        header.addWidget(self.all_button)
        self.list = ChapterListView(self)
        self.list.setObjectName('ChapterList')
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Ctrl and Shift pick several chapters; stacks are never selected themselves.
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.currentItemChanged.connect(self.on_current_changed)
        self.list.itemClicked.connect(self.on_item_clicked)
        self.list.itemSelectionChanged.connect(self.on_selection_changed)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.on_context_menu)
        self.selection_bar = QFrame(self)
        self.selection_bar.setObjectName('SelectionBar')
        self.bulk_buttons: list[QPushButton] = []
        bar_layout = QVBoxLayout(self.selection_bar)
        bar_layout.setContentsMargins(12, 8, 12, 0)
        bar_layout.setSpacing(6)
        for keys in ((('next', '下一个处理', '所选章节排到正在翻译的章节后面'),
                      ('now', '马上处理', '暂停正在翻译的章节，先翻所选章节；已完成的页面会保留')),
                     (('remove', '从列表移除', '只从列表移除，文件仍在「工程」里'),
                      ('delete', '删除…', '把所选章节移到回收站'), ('done', '完成', '退出多选'))):
            line = QHBoxLayout()
            line.setSpacing(6)
            for key, text, tip in keys:
                if key == 'done':
                    line.addStretch()
                button = QPushButton(text, self.selection_bar)
                button.setObjectName('BarButton')
                button.setProperty('key', key)
                button.setToolTip(tip)
                button.setCursor(Qt.CursorShape.PointingHandCursor)
                button.clicked.connect(self.on_bulk)
                line.addWidget(button)
                self.bulk_buttons.append(button)
            if keys[-1][0] != 'done':
                line.addStretch()
            bar_layout.addLayout(line)
        self.selection_bar.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.selection_bar)

    def show_all_button(self, pausing: bool, enabled: bool, text: str = '') -> None:
        self.all_button.setText(text or ('全部暂停' if pausing else '全部开始'))
        self.all_button.setEnabled(enabled)
        _restyle(self.all_button, 'pausing', pausing)

    def set_rows(self, entries: list[tuple[str, list[Path], bool]], titles: dict[Path, str]) -> None:
        """Rebuild the list from rows of (name, chapters, stack open) when they changed.

        ``titles`` holds names the user gave chapters; others show their folder name.
        """
        entries = [(name, list(folders), expanded) for name, folders, expanded in entries]
        if entries == self.entries and titles == self.titles:
            return
        current = self.current_folder()
        self._rebuilding = True
        try:
            self.list.cancel_move()
            self.list.clear()
            self.rows.clear()
            self.items.clear()
            self.groups.clear()
            self.group_of.clear()
            self.places.clear()
            for number, (name, folders, expanded) in enumerate(entries):
                group = None
                if len(folders) > 1:
                    item = QListWidgetItem(self.list)
                    # A stack is not a chapter: clicking it opens or closes it instead.
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    item.setData(GROUP_ROLE, len(self.groups))
                    item.setData(PLACE_ROLE, [number, -1])
                    item.setSizeHint(QSize(0, 62))
                    group = GroupRow(name, folders, [titles.get(folder, folder.name) for folder in folders],
                                     len(self.groups), number, self.list)
                    group.action.clicked.connect(self.on_group_action)
                    group.arrow.clicked.connect(self.on_arrow)
                    self.list.setItemWidget(item, group)
                    self.groups.append(group)
                for place, folder in enumerate(folders):
                    item = QListWidgetItem(self.list)
                    item.setData(FOLDER_ROLE, str(folder))
                    item.setData(PLACE_ROLE, [number, place if group is not None else -1])
                    item.setSizeHint(QSize(0, 62))
                    row = ChapterRow(titles.get(folder, folder.name), str(folder), self.list, nested=group is not None)
                    row.action.setProperty('folder', str(folder))
                    row.action.clicked.connect(self.on_action)
                    self.list.setItemWidget(item, row)
                    self.rows[folder] = row
                    self.items[folder] = item
                    self.places[folder] = (number, place)
                    if group is not None:
                        group.items.append(item)
                        self.group_of[folder] = group
                if group is not None:
                    self.set_expanded(group, expanded, report=False)
        finally:
            self._rebuilding = False
        self.entries = entries
        self.titles = dict(titles)
        for row in [*self.rows.values(), *(group.row for group in self.groups)]:
            row.check.setVisible(self.selecting)
        self.select(current, reveal=False)
        self.on_selection_changed()

    def set_expanded(self, group: GroupRow, expanded: bool, report: bool = True) -> None:
        for item in group.items:
            item.setHidden(not expanded)
        changed = group.expanded != expanded
        group.set_expanded(expanded)
        if report and changed:
            name, folders, _ = self.entries[group.number]
            self.entries[group.number] = (name, folders, expanded)
            self.toggled.emit(group.number, expanded)

    def current_folder(self) -> Optional[Path]:
        """The chapter shown. A click on a stack makes its row current but leaves the chapter shown."""
        item = self.list.currentItem()
        folder = item.data(FOLDER_ROLE) if item is not None else None
        return Path(folder) if folder else self.shown

    def report(self, folder: Optional[Path]) -> None:
        self.shown = folder
        self.selected.emit(folder)

    def select(self, folder: Optional[Path], reveal: bool = True) -> None:
        """Select a chapter, or the first one; ``reveal`` opens a closed stack holding it."""
        if folder not in self.rows:
            folder = next(iter(self.rows), None)
        if folder is None:
            self.report(None)
            return
        group = self.group_of.get(folder)
        if reveal and group is not None and not group.expanded:
            self.set_expanded(group, True)
        item = self.items[folder]
        if self.list.currentItem() is item:
            self.report(folder)
        else:
            self.list.setCurrentItem(item)
        self.list.scrollToItem(item)

    def on_current_changed(self, current: Optional[QListWidgetItem], _previous) -> None:
        folder = current.data(FOLDER_ROLE) if current is not None else None
        if not self._rebuilding and folder:
            self.report(Path(folder))

    def on_item_clicked(self, item: QListWidgetItem) -> None:
        index = item.data(GROUP_ROLE)
        if index is None:
            return
        group = self.groups[index]
        if self.selecting or QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
            self.select_stack(group)
            return
        self.toggle(group)
        # A plain click on a stack clears the selection; the chapter shown stays highlighted.
        shown = self.items.get(self.shown)
        if shown is not None and not self.list.selectedItems():
            shown.setSelected(True)

    def select_stack(self, group: GroupRow) -> None:
        """Pick all chapters of a stack, or drop them all when every one is picked."""
        chosen = set(self.selected_folders())
        drop = all(folder in chosen for folder in group.folders)
        if not self.selecting:
            # Ctrl-click shows the chapters it picked.
            self.set_expanded(group, True)
        selection = QItemSelection()
        for item in group.items:
            index = self.list.model().index(self.list.row(item), 0)
            selection.select(index, index)
        command = QItemSelectionModel.SelectionFlag.Deselect if drop else QItemSelectionModel.SelectionFlag.Select
        self.list.selectionModel().select(selection, command)

    def set_selecting(self, selecting: bool) -> None:
        """Enter or leave picking chapters; leaving keeps only the chapter shown selected."""
        self.select_button.setChecked(selecting)
        if selecting == self.selecting:
            return
        self.selecting = selecting
        # A click toggles a chapter while picking; outside it, Ctrl and Shift do.
        self.list.moving = not selecting
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection if selecting
                                   else QAbstractItemView.SelectionMode.ExtendedSelection)
        if not selecting:
            current = self.list.currentItem()
            self.list.clearSelection()
            if current is not None and current.data(FOLDER_ROLE):
                current.setSelected(True)
        for row in [*self.rows.values(), *(group.row for group in self.groups)]:
            row.check.setVisible(selecting)
        self.selection_bar.setVisible(selecting)
        self.on_selection_changed()
        if not selecting:
            self.selection_changed.emit()

    def on_selection_changed(self) -> None:
        if self._rebuilding:
            return
        if not self.selecting:
            self.heading.setText('章节')
            self.count.setText(f'{len(self.rows)} 章' if self.rows else '')
            self.count.show()
            return
        chosen = set(self.selected_folders())
        for folder, row in self.rows.items():
            row.check.setChecked(folder in chosen)
        for group in self.groups:
            picked = sum(folder in chosen for folder in group.folders)
            group.row.check.setCheckState(Qt.CheckState.Checked if picked == len(group.folders) else
                                          Qt.CheckState.PartiallyChecked if picked else Qt.CheckState.Unchecked)
        self.heading.setText(f'已选 {len(chosen)} 章')
        self.count.hide()
        for button in self.bulk_buttons:
            button.setEnabled(bool(chosen) or button.property('key') == 'done')
        self.selection_changed.emit()

    def on_bulk(self) -> None:
        key = self.sender().property('key')
        if key == 'done':
            self.set_selecting(False)
        else:
            self.bulk_requested.emit(key)

    def on_arrow(self) -> None:
        self.toggle(self.groups[self.sender().property('group')])

    def toggle(self, group: GroupRow) -> None:
        self.set_expanded(group, not group.expanded)

    def selected_folders(self) -> list[Path]:
        """The selected chapters, in list order."""
        chosen = {item.data(FOLDER_ROLE) for item in self.list.selectedItems()}
        return [folder for folder in self.items if str(folder) in chosen]

    def on_context_menu(self, pos) -> None:
        point = self.list.viewport().mapToGlobal(pos)
        item = self.list.itemAt(pos)
        if item is None:
            self.stacks_menu(point)
            return
        index = item.data(GROUP_ROLE)
        if index is not None:
            group = self.groups[index]
            self.menu_requested.emit(list(group.folders), group.number, point)
            return
        if item.isSelected():
            self.menu_requested.emit(self.selected_folders(), -1, point)
        elif self.selecting:
            # The picked chapters stay as they are; the menu is for the chapter clicked.
            self.menu_requested.emit([Path(item.data(FOLDER_ROLE))], -1, point)
        else:
            # Right-clicking outside the selection selects that chapter alone, as in a file manager.
            self.list.setCurrentItem(item)
            self.menu_requested.emit(self.selected_folders(), -1, point)

    def stacks_menu(self, point) -> None:
        """Open or close every stack, from the empty part of the list."""
        if not self.groups:
            return
        menu = QMenu(self.list)
        expand = menu.addAction('全部展开')
        collapse = menu.addAction('全部收起')
        try:
            action = menu.exec(point)
        finally:
            menu.deleteLater()
        if action in (expand, collapse):
            for group in self.groups:
                self.set_expanded(group, action == expand)

    def on_action(self) -> None:
        self.action_clicked.emit(Path(self.sender().property('folder')))

    def on_group_action(self) -> None:
        self.group_clicked.emit(list(self.groups[self.sender().property('group')].folders))


class PageNavigator(QWidget):
    """Turn pages through the owning list so loading and save failures stay in sync."""

    def __init__(self, pages: QListWidget, parent: QWidget, editor: Optional['MainWindow'] = None) -> None:
        super().__init__(parent)
        self.pages = pages
        self.editor = editor
        self.previous = QToolButton(self)
        self.next = QToolButton(self)
        self.position = QLabel(self)
        self.position.setObjectName('PageNumber')
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.position.setToolTip('A 上一页，D 下一页')
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        for button, glyph, title, key in (
                (self.previous, '‹', '上一页', 'A'),
                (self.next, '›', '下一页', 'D')):
            button.setObjectName('TurnPage')
            button.setText(glyph)
            button.setAccessibleName(title)
            button.setToolTip(f'{title}（{key}）')
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.previous)
        layout.addWidget(self.position)
        layout.addWidget(self.next)

        self.previous.clicked.connect(self.go_back)
        self.next.clicked.connect(self.go_forward)
        # The footer can disappear on a narrow canvas. Keep A/D active for the editor view only.
        host = editor.comicTransSplitter if editor is not None else self
        for key, slot in (('A', self.go_back), ('D', self.go_forward)):
            shortcut = QShortcut(QKeySequence(key), host)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(slot)
        pages.currentRowChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        # A failed save or image load can restore the old selection with signals blocked.
        row, count = self.pages.currentRow(), self.pages.count()
        self.position.setMinimumWidth(self.position.fontMetrics().horizontalAdvance(f'{count} / {count}') + 2)
        self.position.setText(f'{row + 1} / {count}' if row >= 0 else '– / –')
        self.previous.setEnabled(row > 0)
        self.next.setEnabled(0 <= row < count - 1)

    def go_back(self) -> None:
        self.turn(-1)

    def go_forward(self) -> None:
        self.turn(1)

    def turn(self, step: int) -> None:
        if (not self.pages.isEnabled() or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None):
            return
        w = self.editor
        if w is None:
            if not self.isVisible():
                return
        else:
            if (w.centralStackWidget.currentWidget() is not w.comicTransSplitter
                    or w.opening_dir or w.page_changing or w._saving_page):
                return
            if isinstance(self.sender(), QShortcut) and (w.canvas.editing_textblkitem is not None
                                                        or w.st_manager.is_editting()):
                return
        row = self.pages.currentRow()
        if row < 0 or not 0 <= row + step < self.pages.count():
            return
        self.pages.setCurrentRow(row + step)
        if w is None:
            # Space and Delete should act on this page, even if focus began in the chapter list.
            self.pages.setFocus()


class PageMark(QWidget):
    """待完成 and 已完成 for one page: the user's own mark beside what the checks find.

    Only an active manual mark is lit. Automatic warnings remain in the check
    list. A click, or F6 / F7 while the buttons are on screen, asks the owner to
    choose and show the outcome with ``show_state``.
    """
    # True for 已完成, False for 待完成.
    chosen = Signal(bool)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.state = (False, False)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.todo = QPushButton('待完成', self)
        self.todo.setToolTip('这一页还要再看：一直列在「需检查」里，直到标为已完成。再点一次取消标记。（F6）')
        self.done = QPushButton('已完成', self)
        self.done.setToolTip('这一页不用再改：现有的提示不再列入「需检查」，以后出现新的提示会重新列出。再点一次取消标记。（F7）')
        for button, edge in ((self.todo, 'first'), (self.done, 'last')):
            button.setObjectName('PageMark')
            button.setProperty('edge', edge)
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            layout.addWidget(button)
        self.todo.clicked.connect(self.on_todo)
        self.done.clicked.connect(self.on_done)
        # Beside F5 (run the page's step) and F8 (next place to check). The chapter view and the editor each
        # have these buttons and never show them together, so the keys reach the page on screen.
        for key, slot in (('F6', self.on_todo), ('F7', self.on_done)):
            shortcut = QShortcut(QKeySequence(key), self)
            # A second press takes the mark off again; a key held down must not do that.
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(slot)

    def show_state(self, todo: bool, done: bool) -> None:
        self.state = (todo, done)
        self.todo.setChecked(todo)
        self.done.setChecked(done)

    def on_todo(self) -> None:
        self.choose(False)

    def on_done(self) -> None:
        self.choose(True)

    def choose(self, done: bool) -> None:
        # The click flipped the button; show the page's state again until the owner changes it.
        self.show_state(*self.state)
        self.chosen.emit(done)


class ChapterDetail(QStackedWidget):
    """One chapter's pages, with the source and translated page side by side.

    Places the last export flagged (layout notes, empty boxes, pages kept from
    the queue) and pages the user marked 待完成 are listed beside them; clicking
    one opens it in 精修.
    """
    edit_requested = Signal(str)
    delete_requested = Signal(str)
    # Page and box number (0 for the whole page) of a 需检查 entry.
    check_requested = Signal(str, int)
    # Page, and True for 已完成 or False for 待完成.
    mark_requested = Signal(str, bool)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.folder: Optional[Path] = None
        self.result_ext = '.png'
        self.done: set[str] = set()
        self.marked_todo: set[str] = set()
        self.marked_done: set[str] = set()
        self.items: dict[str, QListWidgetItem] = {}
        self.chapter_notice: Optional[QListWidgetItem] = None
        self.loaders: set[ThumbLoader] = set()
        self.peeking = False

        empty = QWidget(self)
        empty_layout = QVBoxLayout(empty)
        empty_layout.setSpacing(10)
        empty_layout.addStretch(2)
        self.empty_icon = QLabel(empty)
        self.empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_icon)
        empty_layout.addSpacing(6)
        title = QLabel('把漫画文件夹、图片、PDF 或压缩包拖进窗口', empty)
        title.setObjectName('EmptyTitle')
        note = QLabel('拖入的每个文件夹、压缩包、PDF 和每批零散图片在左侧各占一栏，里面有好几章时叠成一摞。'
                      '点 ▶ 开始翻译，从上到下依次进行；'
                      '译好的图片放在软件目录的「翻译结果」里。', empty)
        note.setObjectName('EmptyNote')
        for label in (title, note):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            empty_layout.addWidget(label)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.empty_folder = QPushButton('选择漫画文件夹…', empty)
        self.empty_folder.setObjectName('PrimaryButton')
        self.empty_images = QPushButton('选择图片、PDF 或压缩包…', empty)
        self.empty_images.setObjectName('QuietButton')
        buttons.addWidget(self.empty_folder)
        buttons.addWidget(self.empty_images)
        buttons.addStretch()
        empty_layout.addSpacing(12)
        empty_layout.addLayout(buttons)
        empty_layout.addStretch(3)
        self.addWidget(empty)

        page = QWidget(self)
        header = QHBoxLayout()
        header.setSpacing(4)
        names = QVBoxLayout()
        names.setSpacing(3)
        self.title = ElideLabel(page, 'DetailTitle')
        self.meta = ElideLabel(page, 'DetailMeta')
        names.addWidget(self.title)
        names.addWidget(self.meta)
        header.addLayout(names, 1)
        self.names_button = QPushButton(page)
        self.names_button.setToolTip('这一章的人名和术语表：确认过的译名会记住，以后的章节照着翻')
        self.show_new_names(0)
        self.name_retry_button = QPushButton('更新译图', page)
        self.name_retry_button.setToolTip('用改好的译文重新出这几页的译图，不会重新翻译或擦字')
        self.name_retry_button.hide()
        self.folder_button = QPushButton('打开文件夹', page)
        self.folder_button.setToolTip('打开这一章在「翻译结果」里的文件夹')
        for button in (self.name_retry_button, self.names_button, self.folder_button):
            button.setObjectName('LinkButton')
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            header.addWidget(button)
        actions = QHBoxLayout()
        actions.setSpacing(0)
        self.run_button = QPushButton(page)
        self.more_button = QPushButton(page)
        self.more_button.setAccessibleName('整章操作')
        self.more_button.setToolTip('整章操作：重新翻译或从头重跑，保留原章')
        for button, name in ((self.run_button, 'ChapterRun'), (self.more_button, 'ChapterMore')):
            button.setObjectName(name)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.hide()
            actions.addWidget(button)
        header.addLayout(actions)
        header.addSpacing(8)
        self.edit_button = QPushButton('精修此页', page)
        self.edit_button.setObjectName('PrimaryButton')
        self.edit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_button.clicked.connect(self.on_edit_clicked)
        header.addWidget(self.edit_button)

        self.thumbs = QListWidget(page)
        self.thumbs.setObjectName('PageThumbs')
        self.thumbs.setIconSize(QSize(108, 150))
        self.thumbs.setSpacing(4)
        self.thumbs.setFixedWidth(146)
        self.thumbs.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.thumbs.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.thumbs.setItemDelegate(PageBadgeDelegate(self.thumbs))
        self.thumbs.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.thumbs.customContextMenuRequested.connect(self.page_menu)
        self.thumbs.currentItemChanged.connect(self.show_current)
        self.thumbs.itemDoubleClicked.connect(self.on_double_clicked)

        tools = QHBoxLayout()
        tools.setSpacing(0)
        self.modes = QButtonGroup(self)
        for mode, label in enumerate(('原图', '译图', '并排')):
            button = QPushButton(label, page)
            button.setObjectName('CompareMode')
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setProperty('edge', {0: 'first', 2: 'last'}.get(mode, ''))
            self.modes.addButton(button, mode)
            tools.addWidget(button)
        self.modes.button(2).setChecked(True)
        self.modes.idClicked.connect(self.on_mode)
        tools.addSpacing(14)
        self.page_nav = PageNavigator(self.thumbs, page)
        tools.addWidget(self.page_nav)
        tools.addSpacing(10)
        self.caption = ElideLabel(page, 'PageCaption')
        self.caption.setMinimumWidth(self.caption.fontMetrics().horizontalAdvance('000.jpg') + 2)
        tools.addWidget(self.caption, 1)
        self.mark = PageMark(page)
        self.mark.chosen.connect(self.on_mark_chosen)
        tools.addWidget(self.mark)
        tools.addSpacing(14)
        self.space_hint = QLabel('A/D 翻页　按住空格对照原图', page)
        self.space_hint.setObjectName('SpaceHint')
        self.space_hint.setToolTip(self.space_hint.text())
        self.space_hint.setMaximumWidth(self.space_hint.sizeHint().width() + 2)
        self.space_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.space_hint.installEventFilter(self)
        self.thumbs.installEventFilter(self)
        tools.addWidget(self.space_hint, 1)

        panes = QHBoxLayout()
        panes.setSpacing(10)
        self.source = PagePreview(page, '原图')
        self.result = PagePreview(page, '译图')
        panes.addWidget(self.source)
        panes.addWidget(self.result)
        compare = QVBoxLayout()
        compare.setSpacing(10)
        compare.addLayout(tools)
        compare.addLayout(panes, 1)
        self.checks_panel = QWidget(page)
        self.checks_panel.setMaximumWidth(240)
        self.checks_panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        checks = QVBoxLayout(self.checks_panel)
        checks.setContentsMargins(0, 0, 0, 0)
        checks.setSpacing(4)
        self.checks_title = QLabel(self.checks_panel)
        self.checks_title.setObjectName('CheckTitle')
        self.checks_hint = QLabel(self.checks_panel)
        self.checks_hint.setObjectName('CheckHint')
        self.checks_hint.setWordWrap(True)
        self.checks = QListWidget(self.checks_panel)
        self.checks.setObjectName('CheckList')
        self.checks.setWordWrap(True)
        self.checks.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.checks.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.checks.setCursor(Qt.CursorShape.PointingHandCursor)
        self.checks.itemClicked.connect(self.on_check_clicked)
        checks.addWidget(self.checks_title)
        checks.addWidget(self.checks_hint)
        checks.addWidget(self.checks, 1)
        self.checks_panel.hide()

        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self.thumbs)
        self.compare_and_checks = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.compare_and_checks.setSpacing(14)
        self.compare_and_checks.addLayout(compare, 3)
        self.compare_and_checks.addWidget(self.checks_panel, 1)
        body.addLayout(self.compare_and_checks, 1)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)
        layout.addLayout(header)
        layout.addLayout(body, 1)
        self.addWidget(page)

    def show_chapter_actions(self, label: str, tip: str, more: bool) -> None:
        """Keep the quick queue action separate from the confirmed whole-chapter commands."""
        split = bool(label) and more
        self.run_button.setText(label)
        self.run_button.setToolTip(tip)
        self.more_button.setText('▼' if split else '整章操作 ▼')
        for button in (self.run_button, self.more_button):
            _restyle(button, 'split', split)
        self.run_button.setVisible(bool(label))
        self.more_button.setVisible(more)

    def show_new_names(self, count: int) -> None:
        """Say on the names button how many names of the chapter wait to be confirmed."""
        self.names_button.setText(f'人名表 · {count} 个待确认' if count else '人名表')
        _restyle(self.names_button, 'pending', count > 0)

    def show_empty(self) -> None:
        self.folder = None
        if ICON.is_file() and self.empty_icon.pixmap().isNull():
            self.empty_icon.setPixmap(render_svg_pixmap(str(ICON), 72, 72, self.devicePixelRatioF()))
        self.setCurrentIndex(0)

    def show_chapter(self, folder: Path, title: str, pages: list[str], done: set[str], badges: dict[str, str],
                     result_ext: str, page: Optional[str] = None) -> None:
        """Show a chapter; thumbnails reload only when its page list changed."""
        self.setCurrentIndex(1)
        self.result_ext, self.done = result_ext, done
        self.title.set_full_text(title)
        self.title.setToolTip(str(folder))
        if folder != self.folder or pages != list(self.items):
            page = page or (self.current_page() if folder == self.folder else None)
            self.folder = folder
            self.thumbs.clear()
            self.items = {}
            for name in pages:
                # Page numbers read better than file names under a thumbnail.
                item = QListWidgetItem(str(len(self.items) + 1), self.thumbs)
                item.setData(PAGE_ROLE, name)
                item.setToolTip(name)
                item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
                self.items[name] = item
            loader = ThumbLoader(folder, pages, self)
            loader.loaded.connect(self.on_thumb)
            loader.finished.connect(self.on_loader_finished)
            self.loaders.add(loader)
            loader.start()
        for name, item in self.items.items():
            item.setData(BADGE_ROLE, badges.get(name, ''))
        target = self.items.get(page) if page else self.thumbs.currentItem()
        if target is None and self.items:
            target = next(iter(self.items.values()))
        if target is not None and target is not self.thumbs.currentItem():
            self.thumbs.setCurrentItem(target)
        else:
            self.show_current()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        # With the chapter list alongside a narrow detail pane, put the checks below the images.
        direction = QBoxLayout.Direction.TopToBottom if event.size().width() < 840 else QBoxLayout.Direction.LeftToRight
        if self.compare_and_checks.direction() != direction:
            self.compare_and_checks.setDirection(direction)
            self.space_hint.setVisible(direction != QBoxLayout.Direction.TopToBottom)
            if direction == QBoxLayout.Direction.TopToBottom:
                self.compare_and_checks.setStretch(1, 0)
                self.checks_panel.setMaximumWidth(QWIDGETSIZE_MAX)
                self.checks_panel.setMaximumHeight(160)
            else:
                self.compare_and_checks.setStretch(1, 1)
                self.checks_panel.setMaximumWidth(240)
                self.checks_panel.setMaximumHeight(QWIDGETSIZE_MAX)

    def show_checks(self, checks: list[tuple[str, int, str]], marked_done: frozenset[str] = frozenset(),
                    marked_todo: frozenset[str] = frozenset(), *, chapter_check: str = '', explanation: str = '') -> None:
        """List the chapter's places to check as page and box numbers with the reason.

        Only the manual marks affect which button is lit.
        """
        self.marked_todo = set(marked_todo)
        self.marked_done = set(marked_done)
        self.show_mark()
        self.chapter_notice = None
        self.checks.clear()
        if chapter_check:
            item = QListWidgetItem(self.checks)
            self.chapter_notice = item
            item.setData(Qt.ItemDataRole.UserRole, chapter_check)
            item.setToolTip(explanation)
            self.set_name_repair_enabled(self.name_retry_button.isEnabled())
        numbers = {name: number for number, name in enumerate(self.items, 1)}
        for name, box, reason in checks:
            if name not in numbers:
                continue
            place = f'第 {numbers[name]} 页' + (f' · 第 {box} 框' if box else '')
            item = QListWidgetItem(f'{place}\n{reason}', self.checks)
            item.setData(PAGE_ROLE, name)
            item.setData(BOX_ROLE, box)
            item.setToolTip(f'{name}\n{reason}')
        count = self.checks.count()
        if chapter_check:
            places = f' · 页面 {count - 1} 处' if count > 1 else ''
            self.checks_title.setText('需检查 · 整章 1 项' + places)
            self.checks_hint.setText('点整章提醒可备份记录并更新译图。' + ('点页面问题可在精修里定位。' if places else ''))
        else:
            self.checks_title.setText(f'需检查 · {count} 处')
            self.checks_hint.setText('点一处可在精修里打开并放大到那个框；按 F8 / Shift+F8 跳到下一处 / 上一处。')
        self.checks_panel.setVisible(count > 0)

    def set_name_repair_enabled(self, enabled: bool) -> None:
        self.name_retry_button.setEnabled(enabled)
        item = self.chapter_notice
        if item is not None:
            action = '点此更新译图' if enabled else '暂停队列后可更新译图'
            item.setText(f'整章 · {item.data(Qt.ItemDataRole.UserRole)}\n{action}')
            item.setFlags((Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable) if enabled else Qt.ItemFlag.NoItemFlags)

    def on_check_clicked(self, item: QListWidgetItem) -> None:
        if item is self.chapter_notice:
            self.name_retry_button.click()
            return
        name = item.data(PAGE_ROLE)
        if name in self.items:
            self.thumbs.setCurrentItem(self.items[name])
        self.check_requested.emit(name, item.data(BOX_ROLE))

    def show_mark(self) -> None:
        name = self.current_page()
        self.mark.show_state(name in self.marked_todo, name in self.marked_done)

    def on_mark_chosen(self, done: bool) -> None:
        name = self.current_page()
        if name is not None:
            self.mark_requested.emit(name, done)

    def on_thumb(self, name: str, image: QImage) -> None:
        if self.sender().folder == self.folder and name in self.items:
            self.items[name].setIcon(QIcon(QPixmap.fromImage(image)))

    def on_loader_finished(self) -> None:
        loader = self.sender()
        self.loaders.discard(loader)
        loader.deleteLater()

    def stop_loading(self) -> None:
        for loader in list(self.loaders):
            loader.requestInterruption()
            loader.wait()

    def current_page(self) -> Optional[str]:
        item = self.thumbs.currentItem()
        return item.data(PAGE_ROLE) if item is not None else None

    def show_current(self, *_args) -> None:
        name = self.current_page()
        self.show_mark()
        if self.folder is None or name is None:
            self.source.show_page(None, '这一章没有页面')
            self.result.show_page(None, '')
            self.page_nav.refresh()
            self.caption.set_full_text('')
            self.caption.setToolTip('')
            return
        source = self.folder / name
        result = self.folder / 'result' / (Path(name).stem + self.result_ext)
        self.caption.set_full_text(name)
        self.caption.setToolTip(name)
        self.source.show_page(source)
        if self.peeking:
            self.result.set_tag('原图 · 松开空格回到译图')
            self.result.show_page(source)
        elif name in self.done:
            self.result.set_tag('译图')
            self.result.show_page(result, '这一页还没有译图')
        else:
            # Every page step writes a preview, so an edit can be checked before the last step.
            preview = result.is_file()
            self.result.set_tag('预览 · 本页还有步骤没完成' if preview else '译图')
            self.result.show_page(result if preview else None, '这一页还没有译图')

    def on_mode(self, mode: int) -> None:
        self.source.setVisible(mode != 1)
        self.result.setVisible(mode != 0)

    def on_edit_clicked(self) -> None:
        self.edit_requested.emit(self.current_page() or '')

    def on_double_clicked(self, item: QListWidgetItem) -> None:
        self.edit_requested.emit(item.data(PAGE_ROLE))

    def page_menu(self, pos) -> None:
        item = self.thumbs.itemAt(pos)
        if item is None:
            return
        self.thumbs.setCurrentItem(item)
        name = item.data(PAGE_ROLE)
        menu = QMenu(self.thumbs)
        edit = menu.addAction('精修此页')
        edit.setEnabled(self.edit_button.isEnabled())
        remove = menu.addAction('删除本页')
        try:
            action = menu.exec(self.thumbs.viewport().mapToGlobal(pos))
            if action == edit:
                self.edit_requested.emit(name)
            elif action == remove:
                self.delete_requested.emit(name)
        finally:
            menu.deleteLater()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.space_hint:
            if event.type() == QEvent.Type.Resize:
                metrics = self.space_hint.fontMetrics()
                self.space_hint.setText(next((hint for hint in (self.space_hint.toolTip(), 'A/D 翻页')
                                              if metrics.horizontalAdvance(hint) <= event.size().width()), ''))
            return False
        if watched is not self.thumbs:
            return False
        kind = event.type()
        if kind == QEvent.Type.FocusOut and self.peeking:
            self.peeking = False
            self.show_current()
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) or event.key() != Qt.Key.Key_Space:
            return False
        if not event.isAutoRepeat():
            # With only the source visible, peeking would change nothing.
            self.peeking = kind == QEvent.Type.KeyPress and self.result.isVisible()
            self.show_current()
        return True


class PageStepBar(QWidget):
    """The editor's per-page controls share the title bar when space allows."""

    def __init__(self, window: 'MainWindow') -> None:
        super().__init__(window.titleBar)
        # Keep the same button and combo alignment when the controls wrap below the title.
        self.setFixedHeight(TITLEBAR_HEIGHT)
        self.editor = window
        window.titleBar.installEventFilter(self)

    def fit_in_window(self) -> None:
        """Move the same controls into a second row before their labels start clipping."""
        w = self.editor
        bar = w.titleBar
        row = bar.layout()
        in_title = row.indexOf(self) >= 0
        needed = row.sizeHint().width()
        if not in_title:
            needed += self.sizeHint().width() + max(0, row.spacing())
        if (bar.width() >= needed) == in_title:
            return
        if in_title:
            w.mainvlayout.insertWidget(w.mainvlayout.indexOf(bar) + 1, self, 0, Qt.AlignmentFlag.AlignLeft)
        else:
            row.insertWidget(row.indexOf(bar.sponsorToolBtn), self)
        self.show()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.editor.titleBar and self.isVisible() and event.type() in (
                QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self.fit_in_window()
        return False

    def event(self, event: QEvent) -> bool:
        result = super().event(event)
        # The check navigator can appear or disappear without a window resize.
        if event.type() == QEvent.Type.LayoutRequest and self.isVisible():
            self.fit_in_window()
        return result


class PortableWorkspace(QObject):
    """Owns the portable widgets: the chapter workbench and the edit-mode title bar controls."""

    def __init__(self, chapter: 'PortableChapter') -> None:
        super().__init__(chapter)
        self.window = w = chapter.window
        self.editor_shortcuts = []
        self.manual = False
        w.setWindowTitle(PORTABLE_APP_NAME)
        w.setWindowIcon(QApplication.windowIcon())
        self.taskbar_window = None
        if QApplication.platformName() == 'windows' and PORTABLE_LAUNCHER.is_file():
            self.taskbar_window = w.windowHandle()
            if self.taskbar_window is not None:
                self.taskbar_window.installEventFilter(self)
                _set_taskbar_properties(int(self.taskbar_window.winId()), PORTABLE_LAUNCHER)

        self.root = QWidget(w.centralStackWidget)
        self.root.setObjectName('CrimsonWorkbench')
        splitter = QSplitter(Qt.Orientation.Horizontal, self.root)
        splitter.setHandleWidth(1)
        splitter.setChildrenCollapsible(False)
        self.panel = ChapterPanel(splitter)
        self.panel.setMinimumWidth(260)
        self.detail = ChapterDetail(splitter)
        splitter.addWidget(self.panel)
        splitter.addWidget(self.detail)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([310, 1000])
        layout = QVBoxLayout(self.root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        w.centralStackWidget.addWidget(self.root)

        self.notice = QFrame(w)
        self.notice.setObjectName('CrimsonNotice')
        self.notice_text = QLabel(self.notice)
        self.notice_text.setTextFormat(Qt.TextFormat.PlainText)
        self.notice_text.setWordWrap(True)
        self.notice_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.notice_text.setMinimumSize(1, 1)
        self.undo_button = QPushButton('撤销', self.notice)
        self.undo_button.setObjectName('NoticeUndo')
        self.undo_button.setCursor(Qt.CursorShape.PointingHandCursor)
        close = QToolButton(self.notice)
        close.setObjectName('NoticeClose')
        close.setText('×')
        close.setToolTip('关闭提示')
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.undo_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        close.clicked.connect(self.notice.hide)
        notice = QHBoxLayout(self.notice)
        notice.setContentsMargins(16, 6, 10, 6)
        notice.addWidget(self.notice_text, 1)
        notice.addWidget(self.undo_button)
        notice.addWidget(close)
        self.notice.hide()
        self.bottom_pages = PageNavigator(w.pageList, w.bottomBar.free_space, w)
        self.bottom_pages.hide()
        # A layout row resizes the centered canvas on both show and dismissal.
        # Float over the shared work area instead, in chapter and editing views.
        w.centralStackWidget.installEventFilter(self)
        w.canvasArea.installEventFilter(self)
        w.centralStackWidget.currentChanged.connect(self._place_notice)
        self.notice.installEventFilter(self)
        self.notice_timer = QTimer(self)
        self.notice_timer.setSingleShot(True)
        self.notice_timer.setInterval(12000)
        self.notice_timer.timeout.connect(self.notice.hide)

        bar = w.titleBar
        bar.sponsorToolBtn.hide()
        if ICON.is_file():
            ratio = bar.iconLabel.devicePixelRatioF()
            bar.iconLabel.setPixmap(render_svg_pixmap(str(ICON), 20, 20, ratio))
            bar.iconLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.back_button = TitleBarToolBtn(bar)
        self.back_button.setText('‹ 返回章节')
        self.back_button.setToolTip('保存本页修改并回到章节列表')
        bar.layout().insertWidget(bar.layout().indexOf(bar.iconLabel) + 1, self.back_button)
        self.step_bar = PageStepBar(w)
        self.step_bar.setObjectName('PageStepBar')
        steps = QHBoxLayout(self.step_bar)
        steps.setContentsMargins(12, 3, 4, 3)
        steps.setSpacing(6)
        w.bottomBar.free_space.installEventFilter(self)
        self.bottom_pages.installEventFilter(self)
        self.stage_choice = QComboBox(self.step_bar)
        self.stage_choice.setObjectName('PageStepChoice')
        for label, bit in [('重新检测文字', 1), ('重新识别日文', 2), ('重新翻译', 8), ('重新修补并嵌字', 4)]:
            self.stage_choice.addItem(label, bit)
        self.stage_choice.setCurrentIndex(2)
        self.stage_choice.setToolTip('只对当前页执行的步骤')
        self.run_page_button = QPushButton('运行', self.step_bar)
        self.run_page_button.setObjectName('RunPageStep')
        self.run_page_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_page_button.setShortcut(QKeySequence('F5'))
        self.run_page_button.setToolTip('只对当前这一页执行左边选中的步骤（F5）')
        steps.addWidget(self.stage_choice)
        steps.addWidget(self.run_page_button)
        # Before the 需检查 controls, which come and go with the places left.
        self.page_mark = PageMark(self.step_bar)
        steps.addSpacing(14)
        steps.addWidget(self.page_mark)
        # The chapter's 需检查 places, one after another across its pages.
        self.check_place = QLabel(self.step_bar)
        self.check_place.setObjectName('CheckPlace')
        self.prev_check = QPushButton('‹ 上一处', self.step_bar)
        self.prev_check.setShortcut(QKeySequence('Shift+F8'))
        self.prev_check.setToolTip('跳到上一处需检查的地方并放大到那个框（Shift+F8）')
        self.next_check = QPushButton('下一处 ›', self.step_bar)
        self.next_check.setShortcut(QKeySequence('F8'))
        self.next_check.setToolTip('跳到下一处需检查的地方并放大到那个框（F8）')
        steps.addSpacing(14)
        steps.addWidget(self.check_place)
        for button in (self.prev_check, self.next_check):
            button.setObjectName('CheckNav')
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            steps.addWidget(button)
        bar.layout().insertWidget(bar.layout().indexOf(bar.sponsorToolBtn), self.step_bar)
        bar.darkmode_trigger.connect(self.apply_theme)
        self.apply_theme()

        w.pageList.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        w.pageList.customContextMenuRequested.connect(self.editor_page_menu)
        self.edit_only = [bar.editToolBtn, bar.viewToolBtn, bar.toolsToolBtn,
                          w.leftBar, w.bottomBar, self.back_button, self.step_bar]
        if hasattr(w, 'portable_model_controls'):
            self.edit_only.append(w.portable_model_controls.compare_button)
        w.leftBar.runImgtransBtn.setShortcut(QKeySequence())
        w.leftBar.runImgtransBtn.hide()

    def apply_theme(self) -> None:
        # Read the action itself: this slot may run before the window stores the new mode.
        colours = THEMES[self.window.titleBar.darkModeAction.isChecked()]
        self.root.setStyleSheet(WORKBENCH_STYLE.format(**colours))
        self.notice.setStyleSheet(NOTICE_STYLE.format(**colours))
        self.step_bar.setStyleSheet(STEP_STYLE.format(**colours))
        self.bottom_pages.setStyleSheet(PAGE_STYLE.format(**colours) + "QToolButton#TurnPage { max-height: 22px; }")

    def set_editing(self, editing: bool) -> None:
        w = self.window
        self.manual = editing
        for widget in self.edit_only:
            widget.setVisible(editing)
        for shortcut in self.editor_shortcuts:
            shortcut.setEnabled(editing)
        w.centralStackWidget.setCurrentWidget(w.comicTransSplitter if editing else self.root)
        if editing:
            self.bottom_pages.refresh()
            self.step_bar.fit_in_window()
            self._place_bottom_pages()
            if w.modeBar.texteditChecker.isChecked() and not w.modeBar.textblockChecker.isChecked():
                w.modeBar.textblockChecker.click()
        else:
            w.titleBar.titleLabel.setText(PORTABLE_APP_NAME)

    def _place_bottom_pages(self) -> None:
        w = self.window
        space, canvas = w.bottomBar.free_space, w.canvasArea
        buttons = self.bottom_pages
        # The canvas and the bottom bar are in different branches of the widget tree.
        right = canvas.mapTo(w, QPoint(canvas.width(), 0)).x() - space.mapTo(w, QPoint()).x()
        size = buttons.sizeHint()
        if (not self.manual or not canvas.isVisibleTo(w) or canvas.width() < size.width()
                or not size.width() <= right <= space.width() or size.height() > space.height()):
            buttons.hide()
            return
        buttons.setGeometry(right - size.width(), (space.height() - size.height()) // 2,
                            size.width(), size.height())
        buttons.show()

    def _place_notice(self) -> None:
        if self.notice.isHidden():
            return
        stack = self.window.centralStackWidget
        editing = stack.currentWidget() is self.window.comicTransSplitter
        anchor = self.window.canvasArea if editing else stack
        # A collapsed canvas has no space even for the actions. Keep the
        # notice accessible at the top of the workspace until it is reopened.
        at_top = editing and anchor.width() - 24 < self.notice.minimumSizeHint().width()
        if at_top:
            anchor = stack
        area = QRect(anchor.mapTo(self.window, QPoint()), anchor.size()).adjusted(12, 12, -12, -12)
        if area.isEmpty():
            return
        # Prefer a single line for short messages. Let Qt wrap longer text
        # with space for the currently visible actions, even after a resize.
        label = self.notice_text
        extra = self.notice.sizeHint().width() - label.sizeHint().width()
        metrics = label.fontMetrics()
        preferred = max(48 * metrics.horizontalAdvance('字'), label.minimumSizeHint().width() + 4)
        text_width = min(metrics.size(0, label.text()).width() + 4, preferred)
        width = min(area.width(), extra + text_width)
        height = min(area.height(), self.notice.heightForWidth(width))
        # A path with no word breaks can be wider than a narrow window.
        clipped = label.minimumSizeHint().width() > width - extra or height == area.height()
        label.setToolTip('<qt>' + escape(label.text()).replace('\n', '<br>') + '</qt>' if clipped else '')
        self.notice.setGeometry(area.x() + (area.width() - width) // 2,
                                area.top() if at_top else area.bottom() + 1 - height, width, height)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.taskbar_window:
            if event.type() == QEvent.Type.PlatformSurface:
                created = event.surfaceEventType() == QPlatformSurfaceEvent.SurfaceEventType.SurfaceCreated
                _set_taskbar_properties(int(watched.winId()), PORTABLE_LAUNCHER if created else None)
        elif watched is self.window.centralStackWidget or watched is self.window.canvasArea:
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
                self._place_notice()
                self._place_bottom_pages()
            elif (watched is self.window.canvasArea and event.type() == QEvent.Type.ShortcutOverride
                  and event.key() in (Qt.Key.Key_A, Qt.Key.Key_D)
                  and event.modifiers() == Qt.KeyboardModifier.NoModifier
                  and self.window.canvas.editing_textblkitem is not None):
                # Let the scene receive the letter, before a window shortcut can consume it.
                event.accept()
                return True
        elif watched is self.notice and event.type() == QEvent.Type.LayoutRequest and not self.notice.isHidden():
            self._place_notice()
        elif watched is self.window.bottomBar.free_space:
            if event.type() in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest):
                self._place_bottom_pages()
        elif watched is self.bottom_pages and event.type() == QEvent.Type.LayoutRequest:
            self._place_bottom_pages()
        return False

    def notify(self, text: str, undo: bool = False) -> None:
        self.notice_text.setText(text)
        self.undo_button.setVisible(undo)
        self.notice.show()
        self._place_notice()
        self.notice.raise_()
        self.notice_timer.start()

    def list_focused(self) -> bool:
        return self.window.pageList.hasFocus() if self.manual else self.detail.thumbs.hasFocus()

    def editor_page_menu(self, pos) -> None:
        view = self.window.pageList
        index = view.indexAt(pos)
        if not index.isValid():
            return
        view.setCurrentIndex(index)
        menu = QMenu(view)
        remove = menu.addAction('删除本页')
        reveal = menu.addAction('在文件夹中显示')
        try:
            action = menu.exec(view.viewport().mapToGlobal(pos))
            if action == remove:
                self.parent().remove_current_page()
            elif action == reveal:
                self.window.on_reveal_file()
        finally:
            menu.deleteLater()
