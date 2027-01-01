import json
from typing import Callable

from qtpy.QtCore import QEvent, QSize, Qt, Signal
from qtpy.QtGui import QIcon, QPaintEvent, QPainter, QPalette
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QStyle,
    QStyleOptionToolButton,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from .custom_widget import SmallComboBox, Widget
from .icon_rendering import render_svg_pixmap
from .llm_modality import (
    LLM_MODALITY_IMAGE,
    LLM_MODALITY_IMAGE_COLOR,
    LLM_MODALITY_TEXT,
    LLM_MODALITY_TEXT_COLOR,
    LLM_MODALITY_VISION,
    LLM_MODALITY_VISION_COLOR,
)
from .misc import themed_icon_path
from ballontranslator.utils import shared
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.portable_models import MODEL_CHOICES, QWEN_PROFILE, module_display_name
from ballontranslator.utils.llm_profiles import LLM_TRANSLATOR_KEY

if shared.FLAG_QT6:
    from qtpy.QtGui import QAction
else:
    from qtpy.QtWidgets import QAction


class SmallConfigPutton(QPushButton):
    pass


class ModuleSelectionToolButton(QToolButton):
    """Module selector button with a cached themed dropdown chevron.

    >>> ModuleSelectionToolButton.__name__
    'ModuleSelectionToolButton'
    """

    CHEVRON_SIZE = 12
    CHEVRON_RIGHT_MARGIN = 8

    def paintEvent(self, event: QPaintEvent) -> None:
        if self.icon().isNull():
            # Qt centers text-only tool buttons, even with QSS text-align.
            # Retain native button styling and align the label with its padding.
            option = QStyleOptionToolButton()
            self.initStyleOption(option)
            text = option.text
            option.text = ''
            painter = QPainter(self)
            self.style().drawComplexControl(
                QStyle.ComplexControl.CC_ToolButton, option, painter, self,
            )
            text_rect = self.rect().adjusted(
                8, 0, -(self.CHEVRON_RIGHT_MARGIN + self.CHEVRON_SIZE + 4), 0,
            )
            self.style().drawItemText(
                painter, text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                option.palette, self.isEnabled(),
                option.fontMetrics.elidedText(text, Qt.TextElideMode.ElideRight, text_rect.width()),
                QPalette.ColorRole.ButtonText,
            )
        else:
            super().paintEvent(event)
            painter = QPainter(self)
        pixmap = render_svg_pixmap(
            themed_icon_path('chevron-down.svg'),
            self.CHEVRON_SIZE,
            self.CHEVRON_SIZE,
            self.devicePixelRatioF(),
        )
        x = self.width() - self.CHEVRON_RIGHT_MARGIN - self.CHEVRON_SIZE
        y = (self.height() - self.CHEVRON_SIZE) // 2
        painter.drawPixmap(x, y, pixmap)
        painter.end()


def _set_bottom_aux_button_visible(button: QPushButton, visible: bool):
    if visible == (not button.isHidden()):
        return
    button.setVisible(visible)
    parent = button.parentWidget()
    if parent is not None:
        layout = parent.layout()
        if layout is not None:
            layout.invalidate()
        parent.updateGeometry()


def cfg_icon() -> QIcon:
    return QIcon(themed_icon_path('leftbar_config_activate.svg'))


def _theme_value(key: str, fallback: str) -> str:
    theme = 'eva-dark' if pcfg.darkmode else 'eva-light'
    try:
        with open(shared.THEME_PATH, 'r', encoding='utf8') as f:
            theme_dict = json.loads(f.read())
        return theme_dict.get(theme, {}).get(key, fallback)
    except Exception:
        return fallback


def _theme_foreground_hex() -> str:
    fallback = '#8e99b1' if pcfg.darkmode else '#5d5d5f'
    return _theme_value('@qwidgetForegroundColor', fallback)


def _theme_menu_background_hex() -> str:
    fallback = '#21252b' if pcfg.darkmode else '#e1e4eb'
    return _theme_value('@emptyContentBackgroundColor', fallback)


def _blend_hex(color: str, target: str, amount: float) -> str:
    def rgb(value: str):
        value = value.lstrip('#')
        return [int(value[i:i + 2], 16) for i in (0, 2, 4)]

    src = rgb(color)
    dst = rgb(target)
    mixed = [round(src[i] + (dst[i] - src[i]) * amount) for i in range(3)]
    return '#{:02x}{:02x}{:02x}'.format(*mixed)


def _section_label_color() -> str:
    foreground = _theme_foreground_hex()
    return _blend_hex(foreground, '#000000' if pcfg.darkmode else '#ffffff', 0.28)


def _hex_to_rgb(color: str):
    color = color.lstrip('#')
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def _rgba_from_hex(color: str, alpha_percent: int) -> str:
    red, green, blue = _hex_to_rgb(color)
    return 'rgba({}, {}, {}, {}%)'.format(red, green, blue, alpha_percent)


def _set_bottom_tool_button_visuals(tool_btn: QToolButton, icon_filename: str, color: str = ''):
    tool_btn.setIcon(QIcon(themed_icon_path(icon_filename)))
    tool_btn.setIconSize(QSize(18, 18))
    style_enum = getattr(Qt, 'ToolButtonStyle', Qt)
    tool_btn.setToolButtonStyle(style_enum.ToolButtonTextBesideIcon)

    if not color:
        tool_btn.setStyleSheet('')
        return
    hover_color = _rgba_from_hex(color, 20)
    tool_btn.setStyleSheet(
        'QToolButton#BottomBarModuleToolButton:hover, '
        'QToolButton#BottomBarModuleToolButton:pressed, '
        'QToolButton#BottomBarModuleToolButton:open {{ '
        'border: none; background-color: {}; '
        '}}'.format(hover_color)
    )


def _instant_popup_mode():
    popup_enum = getattr(QToolButton, 'ToolButtonPopupMode', QToolButton)
    return popup_enum.InstantPopup


def _bottom_tool_button_text(name: str) -> str:
    return '  ' + name


def _bottom_submenu(title: str, parent: QMenu) -> QMenu:
    menu = QMenu(parent)
    menu.setTitle(title)
    return menu


def _add_bottom_menu_section(menu: QMenu, text: str, color: str = ''):
    label = QLabel(text, menu)
    label.setObjectName('MenuSectionLabel')
    color = color or _section_label_color()
    label.setStyleSheet(
        'QLabel#MenuSectionLabel {{ '
        'color: {}; background-color: {}; '
        '}}'.format(color, _theme_menu_background_hex())
    )
    action = QWidgetAction(menu)
    action.setDefaultWidget(label)
    menu.addAction(action)


def _checked_action_text(text: str, checked: bool) -> str:
    return text + ('\t\u2713' if checked else '')


def _add_bottom_menu_action(
    menu: QMenu,
    text: str,
    checked: bool,
    data: object,
    slot: Callable[[bool], None],
) -> QAction:
    action = QAction(_checked_action_text(text, checked), menu)
    action.setData(data)
    action.triggered.connect(slot)
    menu.addAction(action)
    return action


class ModuleSelectionMenu(QMenu):
    """Shared local module actions for bottom-bar and run selectors.

    >>> ModuleSelectionMenu.__name__
    'ModuleSelectionMenu'
    """

    def __init__(
        self, selector: QComboBox, fallback_name: str,
        llm_modality: str = '', parent: QWidget = None,
    ) -> None:
        super().__init__(parent)
        self.selector = selector
        self.fallback_name = fallback_name
        self.llm_modality = llm_modality
        self.aboutToShow.connect(self.rebuildMenu)

    def rebuildMenu(self) -> None:
        # QMenu.clear() removes submenu actions but leaves their owned menus.
        for action in self.actions():
            submenu = action.menu()
            if submenu is not None:
                submenu.deleteLater()
        self.clear()
        current_module = self.selector.currentText()
        modules = [self.selector.itemText(i) for i in range(self.selector.count())]
        if self.llm_modality == LLM_MODALITY_TEXT:
            # Recovery still defaults to Sakura. Only the menu follows the title bar.
            modules = ([key for key in MODEL_CHOICES if key in modules]
                       + [key for key in modules if key not in MODEL_CHOICES])
        for module in modules:
            _add_bottom_menu_action(
                self,
                module_display_name(module),
                module == current_module,
                module,
                self._select_module_action,
            )
    def _select_module_action(self, _checked: bool = False) -> None:
        action = self.sender()
        if isinstance(action, QAction):
            module = str(action.data())
            if self.llm_modality == LLM_MODALITY_TEXT and module == LLM_TRANSLATOR_KEY:
                pcfg.module.translator_llm_id = QWEN_PROFILE
            self.selector.setCurrentText(module)


    def selectedText(self) -> str:
        name = module_display_name(self.selector.currentText())
        return name or self.fallback_name


class ModuleSelectionWidget(Widget):

    cfg_clicked = Signal()

    def __init__(
        self,
        fallback_name: str,
        icon_filename: str,
        llm_modality: str = '',
        icon_color: str = '',
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.llm_modality = llm_modality
        self.selector = SmallComboBox(self)
        self.selector.hide()
        self.selector.currentTextChanged.connect(self.updateButtonText)
        if llm_modality == LLM_MODALITY_TEXT:
            self.src_selector = SmallComboBox(self)
            self.tgt_selector = SmallComboBox(self)
            self.src_selector.hide()
            self.tgt_selector.hide()

        self.tool_btn = ModuleSelectionToolButton(self)
        self.tool_btn.setObjectName('BottomBarModuleToolButton')
        self.tool_btn.setToolTip(fallback_name)
        self.tool_btn.setPopupMode(_instant_popup_mode())
        self.menu = ModuleSelectionMenu(self.selector, fallback_name, llm_modality, self.tool_btn)
        self.tool_btn.setMenu(self.menu)
        if llm_modality:
            icon_filename, icon_color = {
                LLM_MODALITY_TEXT: ('text.svg', LLM_MODALITY_TEXT_COLOR),
                LLM_MODALITY_VISION: ('eye.svg', LLM_MODALITY_VISION_COLOR),
                LLM_MODALITY_IMAGE: ('image.svg', LLM_MODALITY_IMAGE_COLOR),
            }[llm_modality]
        _set_bottom_tool_button_visuals(self.tool_btn, icon_filename, icon_color)
        if llm_modality == LLM_MODALITY_TEXT:
            self.menu.aboutToShow.connect(self._addLanguageMenus)

        self.cfg_btn = SmallConfigPutton(self)
        self.cfg_btn.clicked.connect(self.cfg_clicked)
        self.cfg_btn.hide()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        layout.addWidget(self.tool_btn)
        layout.addWidget(self.cfg_btn)
        self.updateButtonText()

    def enterEvent(self, event: QEvent) -> None:
        _set_bottom_aux_button_visible(self.cfg_btn, True)
        self.cfg_btn.setIcon(cfg_icon())
        return super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.cfg_btn.setIcon(QIcon())
        _set_bottom_aux_button_visible(self.cfg_btn, False)
        return super().leaveEvent(event)

    def blockSignals(self, block: bool):
        self.selector.blockSignals(block)
        if self.llm_modality == LLM_MODALITY_TEXT:
            self.src_selector.blockSignals(block)
            self.tgt_selector.blockSignals(block)
        super().blockSignals(block)

    def setSelectedValue(self, value: str, block_signals=True):
        if block_signals:
            self.blockSignals(True)
        self.selector.setCurrentText(value)
        if block_signals:
            self.blockSignals(False)
        self.updateButtonText()

    def _addLanguageMenus(self):
        _add_bottom_menu_section(self.menu, self.tr('Language'))
        source_menu = _bottom_submenu(
            self.tr('Source - {language}').format(language=self.src_selector.currentText()),
            self.menu,
        )
        self.menu.addMenu(source_menu)
        for i in range(self.src_selector.count()):
            lang = self.src_selector.itemText(i)
            _add_bottom_menu_action(
                source_menu,
                lang,
                lang == self.src_selector.currentText(),
                lang,
                self._select_source_language_action,
            )

        target_menu = _bottom_submenu(
            self.tr('Target - {language}').format(language=self.tgt_selector.currentText()),
            self.menu,
        )
        self.menu.addMenu(target_menu)
        for i in range(self.tgt_selector.count()):
            lang = self.tgt_selector.itemText(i)
            _add_bottom_menu_action(
                target_menu,
                lang,
                lang == self.tgt_selector.currentText(),
                lang,
                self._select_target_language_action,
            )

    def _select_source_language_action(self, _checked: bool = False) -> None:
        action = self.sender()
        if isinstance(action, QAction):
            self.src_selector.setCurrentText(str(action.data()))

    def _select_target_language_action(self, _checked: bool = False) -> None:
        action = self.sender()
        if isinstance(action, QAction):
            self.tgt_selector.setCurrentText(str(action.data()))

    def updateButtonText(self, *args) -> None:
        self.tool_btn.setText(_bottom_tool_button_text(self.menu.selectedText()))
    def setTranslatorMetadata(self, name: str, supported_src_list, supported_tgt_list, lang_source: str, lang_target: str):
        if self.llm_modality != LLM_MODALITY_TEXT:
            return
        self.blockSignals(True)
        self.src_selector.clear()
        self.tgt_selector.clear()
        self.src_selector.addItems(supported_src_list)
        self.tgt_selector.addItems(supported_tgt_list)
        self.selector.setCurrentText(name)
        self.src_selector.setCurrentText(lang_source)
        self.tgt_selector.setCurrentText(lang_target)
        self.blockSignals(False)
        self.updateButtonText()
