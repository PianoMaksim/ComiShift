import math
import os.path as osp
from typing import List, Union

from qtpy.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from qtpy.QtCore import QEvent, QPoint, QSize, Qt, QUrl, Signal
from qtpy.QtGui import (
    QActionGroup,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QMouseEvent,
)

from .adaptive_wrap_layout import AdaptiveWrapLayout
from .custom_widget import Widget, PaintQSlider
from .module_tool_button import ModuleSelectionWidget
from .misc import themed_icon_path
from .llm_modality import (
    LLM_MODALITY_IMAGE,
    LLM_MODALITY_TEXT,
    LLM_MODALITY_VISION,
    LLM_MODALITY_VISION_COLOR,
)
from ballontranslator.utils.shared import (
    BOTTOMBAR_HEIGHT,
    LEFTBAR_WIDTH,
    LEFTBTN_WIDTH,
    TITLEBAR_HEIGHT,
    WINDOW_BORDER_WIDTH,
)
from .framelesswindow import FramelessMoveResize
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.portable_models import is_portable
from ballontranslator.utils import shared
if shared.FLAG_QT6:
    from qtpy.QtGui import QAction
else:
    from qtpy.QtWidgets import QAction

class ShowPageListChecker(QCheckBox):
    ...


class OpenBtn(QToolButton):
    ...


class StatusButton(QPushButton):
    pass


class TitleBarToolBtn(QToolButton):
    pass


class StateChecker(QCheckBox):
    checked = Signal(str)
    unchecked = Signal(str)
    def __init__(self, checker_type: str, uncheckable: bool = False, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.checker_type = checker_type
        self.uncheckable = uncheckable

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.isChecked():
                self.setChecked(True)
            elif self.uncheckable:
                self.setChecked(False)
                
    def setChecked(self, check: bool) -> None:
        check_state = self.isChecked()
        super().setChecked(check)
        if check_state != check:
            if check:
                self.checked.emit(self.checker_type)
            else:
                self.unchecked.emit(self.checker_type)

class LeftBar(Widget):
    _import_before_remembering = False
    recent_proj_list = []
    configChecked = Signal()
    open_dir = Signal(str)
    open_json_proj = Signal(str)
    save_proj = Signal()
    save_config = Signal()
    run_imgtrans_clicked = Signal()
    def __init__(self, mainwindow, *args, **kwargs) -> None:
        super().__init__(mainwindow, *args, **kwargs)
        self.mainwindow: QMainWindow = mainwindow

        padding = (LEFTBAR_WIDTH - LEFTBTN_WIDTH) // 2
        self.setFixedWidth(LEFTBAR_WIDTH)
        self.showPageListLabel = ShowPageListChecker()
        self.showPageListLabel.setObjectName('ShowPageListChecker')
        self.showPageListLabel.setToolTip(
            self.tr('Page List and Context')
        )

        self.globalSearchChecker = QCheckBox()
        self.globalSearchChecker.setObjectName('GlobalSearchChecker')
        self.globalSearchChecker.setToolTip(self.tr('Global Search (Ctrl+G)'))

        self.configChecker = StateChecker('config', uncheckable=True)
        self.configChecker.setObjectName('ConfigChecker')
        self.configChecker.checked.connect(self.configCheckerChanged)
        self.configChecker.unchecked.connect(self.configCheckerChanged)

        actionOpenFolder = QAction(self.tr("Open Folder ..."), self)
        actionOpenFolder.triggered.connect(self.onOpenFolder)
        actionOpenFolder.setShortcut(QKeySequence.Open)

        actionOpenProj = QAction(self.tr("Open Project ... *.json"), self)
        actionOpenProj.triggered.connect(self.onOpenProj)

        actionSaveProj = QAction(self.tr("Save Project"), self)
        self.save_proj = actionSaveProj.triggered
        actionSaveProj.setShortcut(QKeySequence.StandardKey.Save)

        actionExportSrcTxt = QAction(self.tr("Export source text as TXT"), self)
        self.export_src_txt = actionExportSrcTxt.triggered
        actionExportTranslationTxt = QAction(self.tr("Export translation as TXT"), self)
        self.export_trans_txt = actionExportTranslationTxt.triggered

        actionExportSrcMD = QAction(self.tr("Export source text as markdown"), self)
        self.export_src_md = actionExportSrcMD.triggered
        actionExportTranslationMD = QAction(self.tr("Export translation as markdown"), self)
        self.export_trans_md = actionExportTranslationMD.triggered

        actionImportTranslationTxt = QAction(self.tr("Import translation from TXT/markdown"), self)
        self.import_trans_txt = actionImportTranslationTxt.triggered

        self.openBtn = OpenBtn()
        self.openBtn.setFixedSize(LEFTBTN_WIDTH, LEFTBTN_WIDTH)

        openMenu = QMenu(self.openBtn)
        # Keep submenu ownership aligned with the visual popup chain for Wayland.
        self.recentMenu = QMenu(self.tr("Open Recent"), openMenu)
        openMenu.addActions([actionOpenFolder, actionOpenProj])
        openMenu.addMenu(self.recentMenu)
        openMenu.addSeparator()
        openMenu.addAction(actionSaveProj)
        if not is_portable():
            self.export_doc = openMenu.addAction(self.tr("Export as Doc")).triggered
            self.import_doc = openMenu.addAction(self.tr("Import from Doc")).triggered
        openMenu.addActions([
            actionExportSrcTxt,
            actionExportTranslationTxt,
            actionExportSrcMD,
            actionExportTranslationMD,
            actionImportTranslationTxt,
        ])
        self.openBtn.setMenu(openMenu)
        self.openBtn.setPopupMode(QToolButton.InstantPopup)
    
        self.runImgtransBtn = QToolButton(self)
        self.runImgtransBtn.setObjectName('LeftBarRunButton')
        self.runImgtransBtn.setIcon(QIcon(themed_icon_path('run.svg')))
        self.runImgtransBtn.setIconSize(QSize(LEFTBTN_WIDTH + 3, LEFTBTN_WIDTH + 3))
        self.runImgtransBtn.setFixedSize(LEFTBTN_WIDTH + 4, LEFTBTN_WIDTH + 4)
        self.runImgtransBtn.setToolTip('{} (F5)'.format(self.tr('Run')))
        self.runImgtransBtn.setAccessibleName(self.tr('Run'))
        self.runImgtransBtn.setShortcut(QKeySequence('F5'))
        self.runImgtransBtn.clicked.connect(self.run_imgtrans_clicked.emit)
        
        vlayout = QVBoxLayout(self)
        vlayout.addWidget(self.openBtn)
        vlayout.addWidget(self.showPageListLabel)
        vlayout.addWidget(self.globalSearchChecker)
        vlayout.addItem(QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Expanding))
        vlayout.addWidget(self.configChecker)
        vlayout.addWidget(self.runImgtransBtn)
        vlayout.setContentsMargins(padding, LEFTBTN_WIDTH // 2, padding, LEFTBTN_WIDTH // 2)
        vlayout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vlayout.setSpacing(LEFTBTN_WIDTH * 3 // 4)
        self.setGeometry(0, 0, 300, 500)
        self.setMouseTracking(True)

    def initRecentProjMenu(self, proj_list: List[str]):
        self.recent_proj_list = proj_list
        for proj in proj_list:
            action = QAction(proj, self)
            self.recentMenu.addAction(action)
            action.triggered.connect(self.recentActionTriggered)

    def updateRecentProjList(self, proj_list: Union[str, List[str]]):
        if len(proj_list) == 0:
            return
        if isinstance(proj_list, str):
            proj_list = [proj_list]
        if self.recent_proj_list == proj_list:
            return

        actionlist = self.recentMenu.actions()
        if len(self.recent_proj_list) == 0:
            self.recent_proj_list.append(proj_list.pop())
            topAction = QAction(self.recent_proj_list[-1], self)
            topAction.triggered.connect(self.recentActionTriggered)
            self.recentMenu.addAction(topAction)
        else:
            topAction = actionlist[0]
        for proj in proj_list[::-1]:
            try:    # remove duplicated
                idx = self.recent_proj_list.index(proj)
                if idx == 0:
                    continue
                del self.recent_proj_list[idx]
                self.recentMenu.removeAction(self.recentMenu.actions()[idx])
                if len(self.recent_proj_list) == 0:
                    topAction = QAction(proj, self)
                    self.recentMenu.addAction(topAction)
                    topAction.triggered.connect(self.recentActionTriggered)
                    continue
            except ValueError:
                pass
            newTop = QAction(proj, self)
            self.recentMenu.insertAction(topAction, newTop)
            newTop.triggered.connect(self.recentActionTriggered)
            self.recent_proj_list.insert(0, proj)
            topAction = newTop

        MAXIUM_RECENT_PROJ_NUM = 14
        actionlist = self.recentMenu.actions()
        num_to_remove = len(actionlist) - MAXIUM_RECENT_PROJ_NUM
        if num_to_remove > 0:
            actions_to_remove = actionlist[-num_to_remove:]
            for action in actions_to_remove:
                self.recentMenu.removeAction(action)
                self.recent_proj_list.pop()

        self.save_config.emit()

    def recentActionTriggered(self):
        path = self.sender().text()
        if osp.exists(path):
            if not self._import_before_remembering:
                self.updateRecentProjList(path)
            self.open_dir.emit(path)
        else:
            self.recent_proj_list.remove(path)
            self.recentMenu.removeAction(self.sender())
        
    def onOpenFolder(self) -> None:
        
        d = None
        if len(self.recent_proj_list) > 0:
            for projp in self.recent_proj_list:
                if not osp.isdir(projp):
                    projp = osp.dirname(projp)
                if osp.exists(projp):
                    d = projp
                    break
        
        dialog = QFileDialog()
        folder_path = str(dialog.getExistingDirectory(self, self.tr("Select Directory"), d))
        if osp.exists(folder_path):
            if not self._import_before_remembering:
                self.updateRecentProjList(folder_path)
            self.open_dir.emit(folder_path)

    def onOpenProj(self) -> None:
        dialog = QFileDialog()
        url, _ = dialog.getOpenFileUrl(
            self.parent(), self.tr('Open Project ... *.json'), filter="*.json")
        json_path = url.toLocalFile()
        if osp.exists(json_path):
            self.open_json_proj.emit(json_path)

    def configCheckerChanged(self, _checker_type: str) -> None:
        if self.configChecker.isChecked():
            self.configChecked.emit()
            self.configChecker.blockSignals(True)
            self.configChecker.setChecked(False)
            self.configChecker.blockSignals(False)
                

class TitleBar(Widget):

    closebtn_clicked = Signal()
    display_lang_changed = Signal(str)
    show_module = Signal(int, bool)

    def __init__(self, parent, *args, **kwargs) -> None:
        super().__init__(parent, *args, **kwargs)
        self.mainwindow : QMainWindow = parent
        self.mainwindow.installEventFilter(self)
        self.mPos: QPoint = None
        self.normalsize = False
        self.proj_name = ''
        self.page_name = ''
        self.save_state = ''
        self.setFixedHeight(TITLEBAR_HEIGHT)
        self.setMouseTracking(True)

        self.editToolBtn = TitleBarToolBtn(self)
        self.editToolBtn.setText(self.tr('Edit'))

        undoAction = QAction(self.tr('Undo'), self)
        self.undo_trigger = undoAction.triggered
        undoAction.setShortcut(QKeySequence.StandardKey.Undo)
        redoAction = QAction(self.tr('Redo'), self)
        self.redo_trigger = redoAction.triggered
        redoAction.setShortcut(QKeySequence.StandardKey.Redo)
        pageSearchAction = QAction(self.tr('Search'), self)
        self.page_search_trigger = pageSearchAction.triggered
        pageSearchAction.setShortcut(QKeySequence('Ctrl+F'))
        globalSearchAction = QAction(self.tr('Global Search'), self)
        self.global_search_trigger = globalSearchAction.triggered
        globalSearchAction.setShortcut(QKeySequence('Ctrl+G'))

        replacePreMTkeyword = QAction(self.tr("Keyword substitution for machine translation source text"), self)
        self.replacePreMTkeyword_trigger = replacePreMTkeyword.triggered
        replaceMTkeyword = QAction(self.tr("Keyword substitution for machine translation"), self)
        self.replaceMTkeyword_trigger = replaceMTkeyword.triggered
        replaceOCRkeyword = QAction(self.tr("Keyword substitution for source text"), self)
        self.replaceOCRkeyword_trigger = replaceOCRkeyword.triggered

        editMenu = QMenu(self.editToolBtn)
        editMenu.addActions([undoAction, redoAction])
        editMenu.addSeparator()
        editMenu.addActions([pageSearchAction, globalSearchAction, replaceOCRkeyword, replacePreMTkeyword, replaceMTkeyword])
        self.editToolBtn.setMenu(editMenu)
        self.editToolBtn.setPopupMode(QToolButton.InstantPopup)

        self.viewToolBtn = TitleBarToolBtn(self)
        self.viewToolBtn.setText(self.tr('View'))

        self.viewMenu = viewMenu = QMenu(self.viewToolBtn)
        # Keep submenu ownership aligned with the visual popup chain for Wayland.
        self.displayLanguageMenu = QMenu(self.tr("Display Language"), viewMenu)
        self.lang_ac_group = lang_ac_group = QActionGroup(self)
        lang_ac_group.setExclusive(True)
        lang_actions = []
        for lang, lang_code in shared.DISPLAY_LANGUAGE_MAP.items():
            la = QAction(lang, self)
            if lang_code == pcfg.display_lang:
                la.setChecked(True)
            la.triggered.connect(self.on_displaylang_triggered)
            la.setCheckable(True)
            lang_ac_group.addAction(la)
            lang_actions.append(la)
        self.displayLanguageMenu.addActions(lang_actions)

        drawBoardAction = QAction(self.tr('Drawing Board'), self)
        drawBoardAction.setShortcut(QKeySequence('P'))
        texteditAction = QAction(self.tr('Text Editor'), self)
        texteditAction.setShortcut(QKeySequence('T'))
        importTextStyles = QAction(self.tr('Import Text Styles'), self)
        exportTextStyles = QAction(self.tr('Export Text Styles'), self)
        self.darkModeAction = darkModeAction = QAction(self.tr('Dark Mode'), self)
        darkModeAction.setCheckable(True)

        visibility_specs = (
            (self.tr('Show Text Detection'), pcfg.show_textdetector_tool),
            (self.tr('Show OCR'), pcfg.show_ocr_tool),
            (self.tr('Show Translation'), pcfg.show_translator_tool),
            (self.tr('Show Inpainting'), pcfg.show_inpainter_tool),
        )
        self.moduleVisibilityActions = module_visibility_actions = [
            QAction(text, self) for text, _ in visibility_specs
        ]
        for action, (_, visible) in zip(module_visibility_actions, visibility_specs):
            action.setCheckable(True)
            action.setChecked(visible)
            action.triggered.connect(self.moduleVisibilityStateChanged)

        viewMenu.addAction(darkModeAction)
        viewMenu.addMenu(self.displayLanguageMenu)
        viewMenu.addSeparator()
        viewMenu.addActions(module_visibility_actions)
        viewMenu.addSeparator()
        viewMenu.addActions([drawBoardAction, texteditAction])
        viewMenu.addSeparator()
        self.textStyleActions = (importTextStyles, exportTextStyles)
        viewMenu.addActions(self.textStyleActions)
        self.viewToolBtn.setMenu(viewMenu)
        self.viewToolBtn.setPopupMode(QToolButton.InstantPopup)
        self.textedit_trigger = texteditAction.triggered
        self.drawboard_trigger = drawBoardAction.triggered
        self.importtstyle_trigger = importTextStyles.triggered
        self.exporttstyle_trigger = exportTextStyles.triggered
        self.darkmode_trigger = darkModeAction.triggered

        # Tools Menu
        self.toolsToolBtn = TitleBarToolBtn(self)
        self.toolsToolBtn.setText(self.tr('Tools'))
        toolsMenu = QMenu(self.toolsToolBtn)
        if not is_portable():
            mergeToolAction = toolsMenu.addAction('区域合并工具')
            mergeToolAction.setShortcut(QKeySequence('Ctrl+Shift+M'))
            self.merge_tool_trigger = mergeToolAction.triggered

        # Photoshop Bridge Tool
        psBridgeAction = QAction(self.tr('Photoshop Bridge'), self)
        psBridgeAction.setShortcut(QKeySequence('Ctrl+Shift+P'))
        self.ps_bridge_trigger = psBridgeAction.triggered

        self.path_reorder_action = QAction(self.tr('Path Reorder'), self)
        self.path_reorder_action.setCheckable(True)
        self.path_reorder_trigger = self.path_reorder_action.triggered

        fontExclusionAction = QAction(self.tr('Font Exclusion'), self)
        self.font_exclusion_trigger = fontExclusionAction.triggered
        
        toolsMenu.addAction(psBridgeAction)
        toolsMenu.addAction(self.path_reorder_action)
        toolsMenu.addSeparator()
        toolsMenu.addAction(fontExclusionAction)
        self.toolsToolBtn.setMenu(toolsMenu)
        self.toolsToolBtn.setPopupMode(QToolButton.InstantPopup)

        self.sponsorToolBtn = TitleBarToolBtn(self)
        self.sponsorToolBtn.setText(self.tr('Sponsor'))
        self.sponsorToolBtn.setIcon(QIcon(themed_icon_path('heart.svg')))
        self.sponsorToolBtn.setIconSize(QSize(16, 16))
        self.sponsorToolBtn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        sponsor_menu = QMenu(self.sponsorToolBtn)
        self.patreonSponsorAction = QAction('Patreon', self)
        self.patreonSponsorAction.triggered.connect(
            lambda _checked=False: QDesktopServices.openUrl(
                QUrl('https://patreon.com/dreMaze')
            )
        )
        self.afdianSponsorAction = QAction(self.tr('Afdian'), self)
        self.afdianSponsorAction.triggered.connect(
            lambda _checked=False: QDesktopServices.openUrl(
                QUrl('https://afdian.com/a/dmMaze')
            )
        )
        sponsor_menu.addActions([
            self.patreonSponsorAction,
            self.afdianSponsorAction,
        ])
        self.sponsorToolBtn.setMenu(sponsor_menu)
        self.sponsorToolBtn.setPopupMode(QToolButton.InstantPopup)

        self.iconLabel = QLabel(self)
        if not shared.ON_MACOS:
            self.iconLabel.setFixedWidth(LEFTBAR_WIDTH - 12)
        else:
            self.iconLabel.setFixedWidth(LEFTBAR_WIDTH + 8)

        self.titleLabel = QLabel('BallonTranslator')
        self.titleLabel.setObjectName('TitleLabel')
        self.titleLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        hlayout = QHBoxLayout(self)
        hlayout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hlayout.addWidget(self.iconLabel)
        hlayout.addWidget(self.editToolBtn)
        hlayout.addWidget(self.viewToolBtn)
        hlayout.addWidget(self.toolsToolBtn)
        hlayout.addWidget(self.sponsorToolBtn)
        hlayout.addStretch()
        hlayout.addWidget(self.titleLabel)
        hlayout.addStretch()
        hlayout.setContentsMargins(0, 0, 0, 0)

        if not shared.ON_MACOS:
            self.minBtn = QPushButton()
            self.minBtn.setObjectName('minBtn')
            self.minBtn.clicked.connect(self.onMinBtnClicked)
            self.maxBtn = QCheckBox()
            self.maxBtn.setObjectName('maxBtn')
            self.maxBtn.clicked.connect(self.onMaxBtnClicked)
            self.maxBtn.setFixedSize(48, 27)
            self.closeBtn = QPushButton()
            self.closeBtn.setObjectName('closeBtn')
            self.closeBtn.clicked.connect(self.closebtn_clicked)
            hlayout.addWidget(self.minBtn)
            hlayout.addWidget(self.maxBtn)
            hlayout.addWidget(self.closeBtn)
            hlayout.setContentsMargins(0, 0, 0, 0)
            hlayout.setSpacing(0)

    def eventFilter(self, obj, e):
        if obj == self.mainwindow:
            if e.type() == QEvent.Type.WindowStateChange and not shared.ON_MACOS:
                self.maxBtn.setChecked(self.mainwindow.isMaximized())
                return False

        return super().eventFilter(obj, e)

    def moduleVisibilityStateChanged(self):
        sender = self.sender()
        idx = self.moduleVisibilityActions.index(sender)
        checked = sender.isChecked()
        self.show_module.emit(idx, checked)

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        FramelessMoveResize.toggleMaxState(self.mainwindow)

    def onMaxBtnClicked(self):
        FramelessMoveResize.toggleMaxState(self.mainwindow)

    def onMinBtnClicked(self):
        self.mainwindow.showMinimized()

    def on_displaylang_triggered(self):
        ac = self.lang_ac_group.checkedAction()
        self.display_lang_changed.emit(shared.DISPLAY_LANGUAGE_MAP[ac.text()])

    def mousePressEvent(self, event: QMouseEvent) -> None:

        if shared.FLAG_QT6:
            g_pos = event.globalPosition().toPoint()
        else:
            g_pos = event.globalPos()
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.mainwindow.isMaximized() and \
                event.pos().y() < WINDOW_BORDER_WIDTH:
                pass
            else:
                self.mPos = event.pos()
                self.mPosGlobal = g_pos
        return super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.mPos = None
        return super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.mPos is not None:
            if shared.FLAG_QT6:
                g_pos = event.globalPosition().toPoint()
            else:
                g_pos = event.globalPos()
            FramelessMoveResize.startSystemMove(self.window(), g_pos)

    def hideEvent(self, e) -> None:
        self.mPos = None
        return super().hideEvent(e)

    def leaveEvent(self, e) -> None:
        self.mPos = None
        return super().leaveEvent(e)

    def setTitleContent(self, proj_name: str = None, page_name: str = None, save_state: str = None):
        max_proj_len = 50
        max_page_len = 50
        if proj_name is not None:
            if len(proj_name) > max_proj_len:
                proj_name = proj_name[:max_proj_len-3] + '...'
            self.proj_name = proj_name
        if page_name is not None:
            if len(page_name) > max_page_len:
                page_name = page_name[:max_page_len-3] + '...'
            self.page_name = page_name
        if save_state is not None:
            self.save_state = save_state
        title = self.proj_name + ' - ' + self.page_name
        if self.save_state != '':
            title += ' - '  + self.save_state
        self.titleLabel.setText(title)




class BottomBar(Widget):

    def __init__(self, mainwindow: QMainWindow, *args, **kwargs) -> None:
        super().__init__(mainwindow, *args, **kwargs)
        self.setFixedHeight(BOTTOMBAR_HEIGHT)
        self.setMouseTracking(True)
        self.mainwindow = mainwindow
        
        self.textdet_selector = ModuleSelectionWidget(
            self.tr('Text Detector'),
            'textdetect_activate.svg',
            icon_color=LLM_MODALITY_VISION_COLOR,
        )
        self.ocr_selector = ModuleSelectionWidget(self.tr('OCR'), 'small_ocr.svg', LLM_MODALITY_VISION)
        self.inpaint_selector = ModuleSelectionWidget(self.tr('Inpaint'), 'drawingtools_inpaint.svg', LLM_MODALITY_IMAGE)
        self.trans_selector = ModuleSelectionWidget(
            self.tr('Translator'),
            'bottombar_translate_activate.svg',
            LLM_MODALITY_TEXT,
        )

        self.hlayout = QHBoxLayout(self)
        self.hlayout.addWidget(self.textdet_selector)
        self.hlayout.addWidget(self.ocr_selector)
        self.hlayout.addWidget(self.inpaint_selector)
        self.hlayout.addWidget(self.trans_selector)
        # self.hlayout.addWidget(self.translatorStatusbtn)
        # self.hlayout.addWidget(self.transTranspageBtn)
        # self.hlayout.addWidget(self.inpainterStatBtn)
        # The portable page controls use only the space left by the module selectors.
        self.free_space = QWidget(self)
        self.hlayout.addWidget(self.free_space, 1)
        self.hlayout.setContentsMargins(60, 0, WINDOW_BORDER_WIDTH, WINDOW_BORDER_WIDTH)


class CanvasModeBar(Widget):
    """The editor's labeled mode switch above the page, with each mode's view options.

    Exactly one of 文字 and 修图 is on: choosing one turns the other off and
    choosing the active one again changes nothing. 显示文字框 shows only in
    文字, the layer opacities only in 修图. 并排原图 (the original beside the
    canvas) and the 画面大小 slider show in both modes. The slider shows the
    canvas zoom and asks for a zoom when it is moved; equal distances on it
    are equal zoom ratios. Where the bar is too narrow for one row, whole
    controls move to further rows.

    >>> CanvasModeBar.__name__
    'CanvasModeBar'
    >>> [round(CanvasModeBar.zoom_of_step(step), 2) for step in (0, 100, 200)]
    [0.1, 0.63, 4.0]
    >>> [CanvasModeBar.step_of_zoom(scale) for scale in (.05, .1, 1., 4., 10.)]
    [0, 0, 125, 200, 200]
    """

    textedit_checkchanged = Signal()
    paintmode_checkchanged = Signal()
    textblock_checkchanged = Signal()
    reference_checkchanged = Signal()
    # The scale the slider was moved to; 1 shows the page at its own size.
    zoom_requested = Signal(float)

    ZOOM_MIN, ZOOM_MAX, ZOOM_STEPS = .1, 4., 200

    @classmethod
    def zoom_of_step(cls, step: int) -> float:
        return cls.ZOOM_MIN * (cls.ZOOM_MAX / cls.ZOOM_MIN) ** (step / cls.ZOOM_STEPS)

    @classmethod
    def step_of_zoom(cls, scale: float) -> int:
        """The slider position for a canvas scale; a scale outside the slider's range rests at its end."""
        scale = min(max(scale, cls.ZOOM_MIN), cls.ZOOM_MAX)
        return round(cls.ZOOM_STEPS * math.log(scale / cls.ZOOM_MIN) / math.log(cls.ZOOM_MAX / cls.ZOOM_MIN))

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName('CanvasModeBar')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.texteditChecker = QPushButton('文字  T', self)
        self.texteditChecker.setToolTip('改译文、字体和文字框（T）')
        self.texteditChecker.setProperty('segment', 'first')
        self.paintChecker = QPushButton('修图  P', self)
        self.paintChecker.setToolTip('擦字、修补和画笔（P）')
        self.paintChecker.setProperty('segment', 'last')
        self.modes = QButtonGroup(self)
        for button in (self.texteditChecker, self.paintChecker):
            button.setObjectName('CanvasModeButton')
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.modes.addButton(button)
        self.modes.buttonToggled.connect(self.on_mode_toggled)

        self.textblockChecker = QCheckBox('显示文字框', self)
        self.textblockChecker.setToolTip('在图上画出每个文字框的边框（W）')
        self.textblockChecker.clicked.connect(self.textblock_checkchanged)
        self.referenceChecker = QCheckBox('并排原图', self)
        self.referenceChecker.setToolTip('在画布左边显示这一页的原图，和画布一起缩放、移动')
        self.referenceChecker.clicked.connect(self.reference_checkchanged)

        self.mode_switch = Widget(self)
        switch = QHBoxLayout(self.mode_switch)
        switch.setContentsMargins(0, 0, 0, 0)
        switch.setSpacing(0)
        switch.addWidget(self.texteditChecker)
        switch.addWidget(self.paintChecker)

        self.editingLayerSlider = PaintQSlider(self.tr("Editing layer opacity"), Qt.Orientation.Horizontal, self)
        self.editingLayerSlider.setValue(100)
        self.editingLayerSlider.setRange(0, 100)
        self.originalSlider = PaintQSlider(self.tr("Original image opacity"), Qt.Orientation.Horizontal, self)
        self.originalSlider.setRange(0, 100)
        self.layer_controls: List[Widget] = []
        for text, slider in (('修补层不透明度', self.editingLayerSlider), ('原图不透明度', self.originalSlider)):
            slider.setFixedWidth(120)
            self.layer_controls.append(self.captioned(text, slider))
            self.layer_controls[-1].hide()

        self.zoomSlider = PaintQSlider(None, Qt.Orientation.Horizontal, self)
        # The label beside the slider shows the percentage.
        self.zoomSlider.show_hover_value = False
        self.zoomSlider.setRange(0, self.ZOOM_STEPS)
        self.zoomSlider.setFixedWidth(140)
        self.zoomLabel = QLabel(self)
        self.zoomLabel.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.zoomLabel.setFixedWidth(self.zoomLabel.fontMetrics().horizontalAdvance('1000%') + 6)
        zoom_tip = '画面大小：拖动滑块缩放页面。也可以按住 Ctrl 滚动滚轮，或按 Ctrl 加号 / 减号。'
        for widget in (self.zoomSlider, self.zoomLabel):
            widget.setToolTip(zoom_tip)
        self.shown_zoom_step = -1
        self.show_zoom(1.)
        self.zoomSlider.valueChanged.connect(self.on_zoom_slider)

        # The zoom takes the room left in its row and keeps to the right end of it.
        self.zoom_controls = self.captioned('画面大小', self.zoomSlider, self.zoomLabel)
        self.zoom_controls.layout().insertStretch(0, 1)
        self.zoom_controls.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        # A piece that does not fit beside the others goes to the next row instead of being squeezed.
        layout = AdaptiveWrapLayout(self, 20, 4)
        layout.setContentsMargins(10, 5, 10, 5)
        for piece in (self.mode_switch, self.textblockChecker, *self.layer_controls, self.referenceChecker,
                      self.zoom_controls):
            layout.addWidget(piece)

    def captioned(self, caption: str, *controls: QWidget) -> Widget:
        """A caption with its controls as one piece: the bar wraps between pieces, never inside one."""
        piece = Widget(self)
        row = QHBoxLayout(piece)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(QLabel(caption, piece))
        for control in controls:
            row.addWidget(control)
        return piece

    def show_zoom(self, scale: float) -> None:
        """Show the canvas scale, however it was changed."""
        self.zoomLabel.setText(f'{scale * 100:.0f}%')
        self.shown_zoom_step = self.step_of_zoom(scale)
        self.zoomSlider.setValue(self.shown_zoom_step)

    def on_zoom_slider(self, step: int) -> None:
        # Showing the canvas scale moves the slider as well; only a move away from it asks for a zoom.
        if step != self.shown_zoom_step:
            self.zoom_requested.emit(self.zoom_of_step(step))

    def on_mode_toggled(self, button: QAbstractButton, checked: bool) -> None:
        if not checked:
            # The button turned on carries the change.
            return
        paint = button is self.paintChecker
        pcfg.imgtrans_paintmode, pcfg.imgtrans_textedit = paint, not paint
        self.textblockChecker.setVisible(not paint)
        for piece in self.layer_controls:
            piece.setVisible(paint)
        (self.paintmode_checkchanged if paint else self.textedit_checkchanged).emit()

    def toggle_layer_opacity(self) -> None:
        editing_opacity = 100 if self.editingLayerSlider.value() == 0 else 0
        self.editingLayerSlider.setValue(editing_opacity)
        self.originalSlider.setValue(100 - editing_opacity)
