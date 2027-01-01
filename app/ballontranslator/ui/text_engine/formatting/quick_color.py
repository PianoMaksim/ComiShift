"""Foreground swatch independent of the currently selected text."""

from qtpy.QtCore import QLibraryInfo, Qt, QTranslator, Signal
from qtpy.QtGui import QColor, QMouseEvent, QPaintEvent, QPainter
from qtpy.QtWidgets import QColorDialog, QDialogButtonBox, QLabel, QPushButton, QToolButton, QWidget

from ballontranslator.utils.config import pcfg


class QuickColorButton(QToolButton):
    """Remember one RGB value, never the sampled text item or its cursor."""

    extract_requested = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName('FontQuickColor')
        self.setText('A')
        self.setAccessibleName(self.tr('使用记忆颜色'))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.remember(QColor(0, 0, 0))

    def remember(self, color: QColor) -> None:
        self.rgb = color.getRgb()[:3]
        self.setToolTip(self.tr(
            '左键使用记忆颜色 {}，右键提取当前文字颜色。\n'
            '点箭头打开调色盘。只改文字前景色，保留填充特效和描边。'
        ).format(color.name().upper()))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            self.extract_requested.emit()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        bar = self.rect().adjusted(5, self.height() - 7, -5, -2)
        painter.fillRect(bar, self.palette().mid())
        painter.fillRect(bar.adjusted(1, 1, -1, -1), QColor(*self.rgb))
        painter.end()


class QuickColorDialog(QColorDialog):
    """OK changes only the swatch. Page recoloring needs its own explicit click."""

    def __init__(self, rgb: tuple[int, int, int], parent: QWidget) -> None:
        super().__init__(QColor(*rgb), parent)
        self.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog)
        self.setWindowTitle(self.tr('选择记忆颜色'))
        self._localize_palette()
        self.apply_page = False
        self.pageButton = QPushButton(self.tr('当前页全部上色'), self)
        self.pageButton.setAutoDefault(False)
        self.pageButton.setToolTip(self.tr('将所选颜色应用到当前页全部有译文的文字框，可一次撤销。'))
        self.pageButton.clicked.connect(self._accept_page)
        self.layout().addWidget(self.pageButton)

    def _localize_palette(self) -> None:
        # The editor loads its own catalog. Translate just this palette without
        # sending application-wide LanguageChange events on each open/close.
        catalog = QTranslator()
        paths = getattr(QLibraryInfo, 'LibraryPath', QLibraryInfo)
        directory = (QLibraryInfo.path(paths.TranslationsPath) if hasattr(QLibraryInfo, 'path')
                     else QLibraryInfo.location(paths.TranslationsPath))
        if catalog.load('qtbase_' + pcfg.display_lang, directory):
            for control in self.findChildren(QLabel) + self.findChildren(QPushButton):
                text = catalog.translate('QColorDialog', control.text())
                if text:
                    control.setText(text)
        buttons = self.findChild(QDialogButtonBox)
        if buttons is not None:
            buttons.button(QDialogButtonBox.StandardButton.Ok).setText(self.tr('记住颜色'))
            buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(self.tr('取消'))

    def _accept_page(self) -> None:
        self.apply_page = True
        self.accept()
