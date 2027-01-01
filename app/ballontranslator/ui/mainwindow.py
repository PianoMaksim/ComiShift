import math
import os.path as osp
import os, traceback, sys
from typing import List, Optional, Tuple, Union
from pathlib import Path
import subprocess
from functools import partial
from copy import copy, deepcopy

from tqdm import tqdm
from qtpy.QtWidgets import QAction, QFileDialog, QMenu, QHBoxLayout, QVBoxLayout, QApplication, QStackedWidget, QSplitter, QListWidget, QShortcut, QListWidgetItem, QMessageBox, QTextEdit, QPlainTextEdit, QDialog, QWidget, QColorDialog
from qtpy.QtCore import Qt, QPoint, QSize, QEvent, Signal, QTimer, QSignalBlocker
from qtpy.QtGui import QContextMenuEvent, QTextCursor, QGuiApplication, QIcon, QCloseEvent, QKeySequence, QPainter, QClipboard, QColor

from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.utils.text_processing import is_cjk
from ballontranslator.utils.textblock import TextBlock, TextAlignment
from ballontranslator.utils import shared
from ballontranslator.utils.portable_models import TRANSLATION_BLOCKED_EXIT, is_portable
from ballontranslator.utils.message import create_error_dialog, create_info_dialog
from ballontranslator.modules import GET_VALID_TEXTDETECTORS, GET_VALID_INPAINTERS, GET_VALID_TRANSLATORS, GET_VALID_OCR
from .misc import parse_stylesheet, QKEY
from ballontranslator.utils.config import (
    FontFormat,
    ProgramConfig,
    RunStatus,
    load_textstyle_from,
    pcfg,
    save_config,
    save_text_styles,
    text_styles,
)
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from .canvas import Canvas
from .configpanel import ConfigPanel
from .module_manager import ModuleManager
from .text_engine.editing.widgets import SourceTextEdit, TransTextEdit
from .drawingpanel import DrawingPanel
from .text_engine.editing.manager import (
    PasteSrcItemsCommand,
    SceneTextManager,
    SceneTextReplacementReason,
    TextPanel,
)
from .mainwindowbars import TitleBar, LeftBar, BottomBar, CanvasModeBar
from .reference_pane import ReferencePane
from .menu_style import install_app_style_filters
from .io_thread import ImgSaveThread, ImportDocThread, ExportDocThread
from .update_thread import UpdateCheckThread
from .font_change_detection import FontChangeDetector
from .font_refresh import FontRefreshController
from .update_dialog import UpdateReleaseDialog
from .run_pipeline_dialog import RunPipelineDialog
from .custom_widget import ScrollBar, Widget, ViewWidget
from .global_search_widget import GlobalSearchWidget
from .llm_context_editor import LLMContextEditor
from .text_engine.editing.commands import GlobalRepalceAllCommand
from .text_engine.transforms.grid import start_grid_numba_warmup
from .text_engine.effects.paint import (
    start_effect_paint_numba_warmup,
)
from .text_engine.pipeline_formatting import (
    AutoTateChuYokoThread,
    apply_auto_tate_chu_yoko,
    apply_pipeline_format,
    light_ink_effects,
)
from .framelesswindow import FramelessWindow, FramelessMoveResize
from .drawing_commands import CommandSequence, RunBlkTransCommand
from .selected_run import SelectionRun
from .keywordsubwidget import KeywordSubWidget
from .module_parse_widgets import ModuleParamDialog
from . import shared_widget as SW
from .custom_widget import MessageBox, ImgtransProgressMessageBox, ProgressMessageBox


def _queued_translation_only() -> bool:
    """The portable queue assigns a separate worker to the translation step."""
    return bool(shared.HEADLESS and os.environ.get('BT_STAGE_PAGES')
                and pcfg.module.finish_code == RunStatus.FIN_TRANSLATE)


def _restore_custom_colors(colors: List[str]) -> None:
    for index, color_name in enumerate(colors[:QColorDialog.customCount()]):
        color = QColor(color_name)
        if color.isValid():
            QColorDialog.setCustomColor(index, color)


def _current_custom_colors() -> List[str]:
    return [
        QColorDialog.customColor(index).name()
        for index in range(QColorDialog.customCount())
    ]


class PageListView(QListWidget):

    reveal_file = Signal()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setIconSize(QSize(shared.PAGELIST_THUMBNAIL_SIZE, shared.PAGELIST_THUMBNAIL_SIZE))
        self.scrollbar_h = ScrollBar(
            Qt.Orientation.Horizontal, self, fadeout=True
        )
        # QListWidget only calculates horizontal overflow with this policy.
        self.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.horizontalScrollBar().hide()
        self.scrollbar_v = ScrollBar(
            Qt.Orientation.Vertical, self, fadeout=True
        )

    def contextMenuEvent(self, e: QContextMenuEvent):
        menu = QMenu()
        reveal_act = menu.addAction(self.tr('Reveal in File Explorer'))
        rst = menu.exec_(e.globalPos())

        if rst == reveal_act:
            self.reveal_file.emit()

        return super().contextMenuEvent(e)

EDITOR_START_SCALE = .72


def start_scale(view: QSize, page: QSize) -> float:
    """Fit normal pages within 90% of both viewport axes and tall strips by width.

    >>> start_scale(QSize(800, 600), QSize(600, 1200))
    0.44
    >>> start_scale(QSize(800, 600), QSize(320, 400))
    0.72
    """
    # The scene outline adds one page pixel on each axis. Long strips are read by scrolling.
    fit = view.width() / (page.width() + 1)
    if page.height() < 3 * page.width():
        fit = min(fit, view.height() / (page.height() + 1))
    percent = math.floor(100 * .9 * fit)
    return max(min(EDITOR_START_SCALE, percent / 100), CanvasModeBar.ZOOM_MIN)

mainwindow_cls = Widget if shared.HEADLESS else FramelessWindow


class MainWindow(mainwindow_cls):

    imgtrans_proj: ProjImgTrans = ProjImgTrans()
    save_on_page_changed = True
    opening_dir = False
    _saving_page = False
    page_changing = False
    # Headless stage processes only: polls for the queue's pause request.
    _stage_stop_timer: Optional[QTimer] = None
    _stage_stop_file = ''
    _stage_stop_seen = False
    # Queued, so results the workers already posted to this thread are handled first.
    _stage_idle = Signal()

    translator = None

    restart_signal = Signal()
    create_errdialog = Signal(str, str, str)
    create_infodialog = Signal(dict)
    # A page's project files and result image were written (the image save may still be queued).
    page_saved = Signal()
    
    def __init__(self, app: QApplication, config: ProgramConfig, open_dir='', **exec_args) -> None:
        super().__init__()

        self.app = app
        _restore_custom_colors(pcfg.custom_colors)
        install_app_style_filters(self.app)
        self.resetStyleSheet()

        shared.create_errdialog_in_mainthread = self.create_errdialog.emit
        self.create_errdialog.connect(self.on_create_errdialog)
        shared.create_infodialog_in_mainthread = self.create_infodialog.emit
        self.create_infodialog.connect(self.on_create_infodialog)
        shared.register_view_widget = self.register_view_widget

        self.backup_blkstyles = []
        self.module_param_dialog: Optional[ModuleParamDialog] = None
        self._run_imgtrans_wo_textstyle_update = False
        self._render_only = False
        self._render_global_format = None
        self._llm_context_dirty = False

        self.setupThread()
        self.portable_chapter = None
        self.setupUi()
        self.validateModuleSelections()
        self.setupConfig()
        if not shared.HEADLESS and os.environ.get('BT_CHAPTER_GLOSSARY') == '1':
            from .portable_model_ui import PortableModelControls
            self.portable_model_controls = PortableModelControls(self)
        if not shared.HEADLESS and os.environ.get('BT_PORTABLE_EDITOR') == '1':
            from .portable_chapter_ui import PortableChapter
            self.portable_chapter = PortableChapter(self)
        self.setupShortcuts()
        self.setupRegisterWidget()
        if not shared.ON_WINDOWS:
            FramelessMoveResize.toggleMaxState(self)
        self.setAcceptDrops(True)

        if open_dir != '' and osp.exists(open_dir):
            self.OpenProj(open_dir)
        elif pcfg.open_recent_on_startup:
            if len(self.leftBar.recent_proj_list) > 0:
                proj_dir = self.leftBar.recent_proj_list[0]
                if osp.exists(proj_dir):
                    self.OpenProj(proj_dir)

        if shared.HEADLESS:
            self.run_batch(**exec_args)

        if shared.ON_MACOS:
            # https://bugreports.qt.io/browse/QTBUG-133215
            self.hideSystemTitleBar()
            self.showMaximized()

        show_release_info = exec_args.get('show_release_info', False)
        if not shared.HEADLESS and not is_portable() and (show_release_info or pcfg.check_update_on_startup):
            # Defer startup update checks until the event loop can paint progress.
            QTimer.singleShot(
                500,
                lambda: self.check_for_updates(
                    manual=False,
                    show_release_info=show_release_info,
                ),
            )
        # The callbacks cannot run until construction returns to the event loop.
        QTimer.singleShot(0, start_effect_paint_numba_warmup)
        QTimer.singleShot(0, start_grid_numba_warmup)

    def setupThread(self):
        self.imsave_thread = ImgSaveThread()
        if not is_portable():
            self.export_doc_thread = ExportDocThread()
            self.export_doc_thread.fin_io.connect(self.on_fin_export_doc)
            self.import_doc_thread = ImportDocThread(self)
            self.import_doc_thread.fin_io.connect(self.on_fin_import_doc)
        self.update_thread = UpdateCheckThread()
        self.update_thread.progress_changed.connect(self.on_update_progress_changed)
        self.update_thread.update_finished.connect(self.on_update_finished)
        self.update_thread.update_failed.connect(self.on_update_failed)
        self.update_progress_msgbox = ProgressMessageBox(self.tr('Updating: '), False, self)
        self._update_progress_visible = False
        self.auto_tate_chu_yoko_thread = AutoTateChuYokoThread(self)
        self.auto_tate_chu_yoko_progress = ProgressMessageBox(
            '',
            True,
            self,
        )
        self.auto_tate_chu_yoko_thread.progress_changed.connect(
            self.auto_tate_chu_yoko_progress.updateTaskProgress
        )
        self.auto_tate_chu_yoko_thread.processing_finished.connect(
            self.on_auto_tate_chu_yoko_processing_finished
        )
        self.auto_tate_chu_yoko_progress.stop_clicked.connect(
            self.auto_tate_chu_yoko_thread.request_stop
        )
        self.auto_tate_chu_yoko_progress.showed.connect(
            self.on_imgtrans_progressbox_showed
        )

    def resetStyleSheet(self):
        theme = 'eva-dark' if pcfg.darkmode else 'eva-light'
        application_stylesheet = parse_stylesheet(theme)
        if self.styleSheet() != application_stylesheet:
            self.setStyleSheet(application_stylesheet)

    def setupUi(self):
        screen_size = QGuiApplication.primaryScreen().geometry().size()
        self.setMinimumWidth(screen_size.width() // 2)
        self.configPanel = ConfigPanel(self)
        self.configPanel.show_pre_MT_keyword_window.connect(
            self.show_pre_MT_keyword_window
        )
        self.configPanel.show_MT_keyword_window.connect(
            self.show_MT_keyword_window
        )
        self.configPanel.show_OCR_keyword_window.connect(
            self.show_OCR_keyword_window
        )

        self.leftBar = LeftBar(self)
        self.leftBar.showPageListLabel.clicked.connect(self.pageLabelStateChanged)
        self.leftBar.configChecked.connect(self.setupConfigUI)
        self.leftBar.globalSearchChecker.clicked.connect(self.on_set_gsearch_widget)
        self.leftBar.open_dir.connect(self.OpenProj)
        self.leftBar.open_json_proj.connect(self.OpenProj)
        self.leftBar.save_proj.connect(self.manual_save)
        if not is_portable():
            self.leftBar.export_doc.connect(self.on_export_doc)
            self.leftBar.import_doc.connect(self.on_import_doc)
        self.leftBar.export_src_txt.connect(lambda : self.on_export_txt(dump_target='source'))
        self.leftBar.export_trans_txt.connect(lambda : self.on_export_txt(dump_target='translation'))
        self.leftBar.export_src_md.connect(lambda : self.on_export_txt(dump_target='source', suffix='.md'))
        self.leftBar.export_trans_md.connect(lambda : self.on_export_txt(dump_target='translation', suffix='.md'))
        self.leftBar.import_trans_txt.connect(self.on_import_trans_txt)

        self.pageList = PageListView()
        self.pageList.setObjectName('PageListArea')
        self.pageList.reveal_file.connect(self.on_reveal_file)
        self.pageList.currentItemChanged.connect(self.pageListCurrentItemChanged)

        self.leftStackWidget = QStackedWidget(self)
        self.leftStackWidget.addWidget(self.pageList)

        self.global_search_widget = GlobalSearchWidget(self.leftStackWidget)
        self.global_search_widget.req_move_page.connect(self.on_req_move_page)
        self.imsave_thread.img_writed.connect(self.global_search_widget.on_img_writed)
        self.global_search_widget.search_tree.result_item_clicked.connect(self.on_search_result_item_clicked)
        self.leftStackWidget.addWidget(self.global_search_widget)

        self.llmContextEditor = LLMContextEditor(
            project=self.imgtrans_proj,
            page_widget=self.leftStackWidget,
            parent=self,
        )
        self.llmContextEditor.register_views()
        self.llmContextEditor.project_changed.connect(
            self.on_llm_context_project_changed
        )
        self.llmContextEditor.hide()
        
        self.centralStackWidget = QStackedWidget(self)
        
        self.titleBar = TitleBar(self)
        self.titleBar.closebtn_clicked.connect(self.close)
        self.titleBar.display_lang_changed.connect(self.on_display_lang_changed)
        self.bottomBar = BottomBar(self)
        self.modeBar = CanvasModeBar(self)
        self.modeBar.textedit_checkchanged.connect(self.setTextEditMode)
        self.modeBar.paintmode_checkchanged.connect(self.setPaintMode)
        self.modeBar.textblock_checkchanged.connect(self.setTextBlockMode)

        mainHLayout = QHBoxLayout()
        mainHLayout.addWidget(self.leftBar)
        mainHLayout.addWidget(self.centralStackWidget)
        mainHLayout.setContentsMargins(0, 0, 0, 0)
        mainHLayout.setSpacing(0)

        # set up canvas
        SW.canvas = self.canvas = Canvas()
        self.canvas.imgtrans_proj = self.imgtrans_proj
        self.llmContextEditor.set_summary_command_pusher(
            self.canvas.push_text_command
        )
        self.canvas.gv.hide_canvas.connect(self.onHideCanvas)
        self.canvas.proj_savestate_changed.connect(self.on_savestate_changed)
        self.canvas.textstack_changed.connect(self.on_textstack_changed)
        self.canvas.run_blktrans.connect(self.on_run_blktrans)
        self.canvas.drop_open_folder.connect(self.dropOpenDir)
        self.canvas.copy_src_signal.connect(self.on_copy_src)
        self.canvas.paste_src_signal.connect(self.on_paste_src)

        self.modeBar.originalSlider.valueChanged.connect(self.canvas.setOriginalTransparencyBySlider)
        self.modeBar.editingLayerSlider.valueChanged.connect(self.canvas.setEditingLayerOpacityBySlider)
        self.canvas.toggle_layer_opacity.connect(self.modeBar.toggle_layer_opacity)
        self.modeBar.zoom_requested.connect(self.on_zoom_requested)
        self.canvas.scalefactor_changed.connect(self.on_canvas_scale_changed)
        # With the original beside it, a page at its own size rarely fits the canvas.
        self.canvas.set_start_scale(EDITOR_START_SCALE)
        self.referencePane = ReferencePane(self.canvas, self)
        self.modeBar.reference_checkchanged.connect(self.setReferenceMode)

        self.drawingPanel = DrawingPanel(self.canvas)
        self.textPanel = TextPanel(self.app)
        self.textPanel.formatpanel.foldTextBtn.checkStateChanged.connect(self.fold_textarea)
        self.textPanel.formatpanel.sourceBtn.checkStateChanged.connect(self.show_source_text)
        self.textPanel.formatpanel.transBtn.checkStateChanged.connect(self.show_trans_text)
        self.textPanel.formatpanel.textstyle_panel.export_style.connect(self.export_tstyles)
        self.textPanel.formatpanel.textstyle_panel.import_style.connect(self.import_tstyles)

        self.ocrSubWidget = KeywordSubWidget(self.tr("Keyword substitution for source text"))
        self.ocrSubWidget.setParent(self)
        self.ocrSubWidget.setWindowFlags(Qt.WindowType.Window)
        self.ocrSubWidget.hide()
        self.mtPreSubWidget = KeywordSubWidget(self.tr("Keyword substitution for machine translation source text"))
        self.mtPreSubWidget.setParent(self)
        self.mtPreSubWidget.setWindowFlags(Qt.WindowType.Window)
        self.mtPreSubWidget.hide()
        self.mtSubWidget = KeywordSubWidget(
            self.tr("Keyword substitution for machine translation"), manga_punctuation_options=True
        )
        self.mtSubWidget.setParent(self)
        self.mtSubWidget.setWindowFlags(Qt.WindowType.Window)
        self.mtSubWidget.hide()

        SW.st_manager = self.st_manager = SceneTextManager(self.app, self, self.canvas, self.textPanel)
        self.st_manager.new_textblk.connect(self.canvas.search_widget.on_new_textblk)
        self.canvas.search_widget.pairwidget_list = self.st_manager.pairwidget_list
        self.canvas.search_widget.textblk_item_list = self.st_manager.textblk_item_list
        self.canvas.search_widget.replace_one.connect(self.st_manager.on_page_replace_one)
        self.canvas.search_widget.replace_all.connect(self.st_manager.on_page_replace_all)

        # comic trans pannel
        self.rightComicTransStackPanel = QStackedWidget(self)
        self.rightComicTransStackPanel.addWidget(self.drawingPanel)
        self.rightComicTransStackPanel.addWidget(self.textPanel)
        self.rightComicTransStackPanel.currentChanged.connect(self.on_transpanel_changed)

        self.comicTransSplitter = QSplitter(Qt.Orientation.Horizontal)
        self.comicTransSplitter.setObjectName('ComicTransSplitter')
        self.comicTransSplitter.setHandleWidth(5)
        # The page with the mode switch above it and, in 修图, the drawing tools beside it;
        # the page's original at its left, behind a handle that sets how the room is shared.
        self.canvasArea = QWidget(self)
        canvas_side = QWidget(self.canvasArea)
        canvas_row = QHBoxLayout(canvas_side)
        canvas_row.setContentsMargins(0, 0, 0, 0)
        canvas_row.setSpacing(0)
        canvas_row.addWidget(self.drawingPanel.toolStrip)
        canvas_row.addWidget(self.canvas.gv, 1)
        self.drawingPanel.toolStrip.hide()
        self.referenceSplitter = QSplitter(Qt.Orientation.Horizontal, self.canvasArea)
        self.referenceSplitter.setObjectName('ComicTransSplitter')
        self.referenceSplitter.setHandleWidth(5)
        self.referenceSplitter.setChildrenCollapsible(False)
        self.referenceSplitter.addWidget(self.referencePane)
        self.referenceSplitter.addWidget(canvas_side)
        # Equal halves to start with.
        self.referenceSplitter.setSizes([10000, 10000])
        canvas_area = QVBoxLayout(self.canvasArea)
        canvas_area.setContentsMargins(0, 0, 0, 0)
        canvas_area.setSpacing(0)
        canvas_area.addWidget(self.modeBar)
        canvas_area.addWidget(self.referenceSplitter, 1)

        self.comicTransSplitter.addWidget(self.llmContextEditor)
        self.comicTransSplitter.addWidget(self.canvasArea)
        self.comicTransSplitter.addWidget(self.rightComicTransStackPanel)

        self.centralStackWidget.addWidget(self.comicTransSplitter)

        mainVBoxLayout = QVBoxLayout(self)
        mainVBoxLayout.addWidget(self.titleBar)
        mainVBoxLayout.addLayout(mainHLayout)
        mainVBoxLayout.addWidget(self.bottomBar)
        margin = mainVBoxLayout.contentsMargins()
        self.main_margin = margin
        mainVBoxLayout.setContentsMargins(0, 0, 0, 0)
        mainVBoxLayout.setSpacing(0)

        self.mainvlayout = mainVBoxLayout
        self.comicTransSplitter.setStretchFactor(0, 1)
        self.comicTransSplitter.setStretchFactor(1, 10)
        self.comicTransSplitter.setStretchFactor(2, 1)
        self.imgtrans_progress_msgbox = ImgtransProgressMessageBox(self)
    def on_finish_settranslator(self):
        module_manager = self.module_manager
        translator = module_manager.translator
        if translator is not None:
            name = translator.name
            pcfg.module.translator = name
            self.setTranslatorSelectionFromMetadata(name)
            LOGGER.info('Translator set to {}'.format(name))
        
    def on_show_module(self, idx, checked):
        visibility_attrs = (
            'show_textdetector_tool',
            'show_ocr_tool',
            'show_translator_tool',
            'show_inpainter_tool',
        )
        if not 0 <= idx < len(visibility_attrs):
            return
        setattr(pcfg, visibility_attrs[idx], checked)
        self._set_module_tool_visibility(idx, checked)
        save_config()

    def _set_module_tool_visibility(self, idx, visible):
        module_widgets = (
            self.bottomBar.textdet_selector,
            self.bottomBar.ocr_selector,
            self.bottomBar.trans_selector,
            self.bottomBar.inpaint_selector,
        )
        if 0 <= idx < len(module_widgets):
            module_widgets[idx].setVisible(visible)

    def setTranslatorSelectionFromMetadata(self, translator: str = None):
        metadata = self.module_manager.translator_metadata(translator)
        pcfg.module.translate_source = metadata['lang_source']
        pcfg.module.translate_target = metadata['lang_target']
        self.bottomBar.trans_selector.setTranslatorMetadata(
            metadata['name'],
            metadata['supported_src_list'],
            metadata['supported_tgt_list'],
            metadata['lang_source'],
            metadata['lang_target'],
        )
    def on_module_selection_changed(self, module_key: str, module_name: str) -> None:
        if module_key == 'translator':
            self.setTranslatorSelectionFromMetadata(module_name)
        elif module_key == 'textdetector':
            self.bottomBar.textdet_selector.setSelectedValue(module_name)
        elif module_key == 'ocr':
            self.bottomBar.ocr_selector.setSelectedValue(module_name)
        elif module_key == 'inpainter':
            self.bottomBar.inpaint_selector.setSelectedValue(module_name)

    def validateModuleSelections(self) -> None:
        def valid_or_first(value, valid_values):
            if not valid_values:
                return value
            return value if value in valid_values else valid_values[0]

        pcfg.module.textdetector = valid_or_first(pcfg.module.textdetector, GET_VALID_TEXTDETECTORS())
        pcfg.module.ocr = valid_or_first(pcfg.module.ocr, GET_VALID_OCR())
        inpainters = GET_VALID_INPAINTERS()
        pcfg.module.inpainter = valid_or_first(pcfg.module.inpainter, inpainters)
        if inpainters and pcfg.drawpanel.inpainter not in inpainters:
            LOGGER.warning('Discard unavailable draw-panel inpainter %r.', pcfg.drawpanel.inpainter)
            pcfg.drawpanel.inpainter = inpainters[0]
        pcfg.module.translator = valid_or_first(pcfg.module.translator, GET_VALID_TRANSLATORS())

    def setupConfig(self):

        self.modeBar.originalSlider.setValue(int(pcfg.original_transparency * 100))
        self.bottomBar.trans_selector.selector.addItems(GET_VALID_TRANSLATORS())
        self.bottomBar.ocr_selector.selector.addItems(GET_VALID_OCR())
        self.bottomBar.textdet_selector.selector.addItems(GET_VALID_TEXTDETECTORS())
        self.bottomBar.inpaint_selector.selector.addItems(GET_VALID_INPAINTERS())

        self.bottomBar.textdet_selector.setSelectedValue(pcfg.module.textdetector)
        self.bottomBar.ocr_selector.setSelectedValue(pcfg.module.ocr)
        self.bottomBar.inpaint_selector.setSelectedValue(pcfg.module.inpainter)
        self.drawingPanel.setInpainterOptions(GET_VALID_INPAINTERS())

        self.module_manager = module_manager = ModuleManager(self.imgtrans_proj)
        module_manager.imgtrans_pipeline_finished.connect(self.on_imgtrans_pipeline_finished)
        module_manager.page_trans_finished.connect(self.on_pagtrans_finished)
        module_manager.setupThread(
            self.configPanel,
            self.imgtrans_progress_msgbox,
            parent_widget=self,
        )
        module_manager.module_selection_changed.connect(self.on_module_selection_changed)
        module_manager.progress_msgbox.showed.connect(self.on_imgtrans_progressbox_showed)
        module_manager.progress_msgbox.showed.connect(
            self.llmContextEditor.close_bulk_summary_editor
        )
        # Preparation and RUN dialogs share placement so the first RUN is stable.
        module_manager.prepare_msgbox.showed.connect(self.on_imgtrans_progressbox_showed)
        module_manager.blktrans_pipeline_finished.connect(self.on_blktrans_finished)
        module_manager.imgtrans_thread.post_process_mask = self.drawingPanel.rectPanel.post_process_mask
        module_manager.translate_thread.finish_set_module.connect(self.on_finish_settranslator)
        module_manager.canvas_inpaint_timed_out.connect(self.on_canvas_inpaint_timed_out)
        module_manager.canvas_inpaint_load_timed_out.connect(self.on_canvas_inpaint_load_timed_out)
        module_manager.canvas_inpaint_unapplied.connect(self.on_canvas_inpaint_unapplied)
        module_manager.model_load_blocked.connect(self.on_model_load_blocked)
        module_manager.helper_gpu_blocked.connect(self.on_helper_gpu_blocked)
        self.setTranslatorSelectionFromMetadata(pcfg.module.translator)

        self.bottomBar.textdet_selector.selector.currentTextChanged.connect(self.on_textdet_changed)
        self.bottomBar.inpaint_selector.selector.currentTextChanged.connect(self.on_inpaint_changed)
        self.bottomBar.trans_selector.cfg_clicked.connect(self.to_trans_config)
        self.bottomBar.trans_selector.selector.currentTextChanged.connect(self.on_trans_changed)
        self.bottomBar.trans_selector.tgt_selector.currentTextChanged.connect(self.on_trans_tgt_changed)
        self.bottomBar.trans_selector.src_selector.currentTextChanged.connect(self.on_trans_src_changed)
        self.bottomBar.textdet_selector.cfg_clicked.connect(self.to_detect_config)
        self.bottomBar.inpaint_selector.cfg_clicked.connect(self.to_inpaint_config)
        self.bottomBar.ocr_selector.cfg_clicked.connect(self.to_ocr_config)
        self.bottomBar.ocr_selector.selector.currentTextChanged.connect(self.on_ocr_changed)
        self.drawingPanel.inpainter_config_requested.connect(self.to_drawing_inpaint_config)
        for idx, action in enumerate(self.titleBar.moduleVisibilityActions):
            self._set_module_tool_visibility(idx, action.isChecked())

        self.drawingPanel.maskTransperancySlider.setValue(int(pcfg.mask_transparency * 100))
        self.leftBar.initRecentProjMenu(pcfg.recent_proj_list)
        self.leftBar.showPageListLabel.setChecked(pcfg.show_page_list)
        self._set_left_panel_content(
            self.pageList if pcfg.show_page_list else None
        )
        self.updatePageList()
        self.leftBar.save_config.connect(self.save_config)
        self.st_manager.formatpanel.global_format = pcfg.global_fontformat
        self.st_manager.formatpanel.set_active_format(pcfg.global_fontformat)

        self.st_manager.formatpanel.foldTextBtn.setChecked(pcfg.fold_textarea)
        self.st_manager.formatpanel.transBtn.setCheckState(pcfg.show_trans_text)
        self.st_manager.formatpanel.sourceBtn.setCheckState(pcfg.show_source_text)
        self.fold_textarea(pcfg.fold_textarea)
        self.show_trans_text(pcfg.show_trans_text)
        self.show_source_text(pcfg.show_source_text)

        self.leftBar.run_imgtrans_clicked.connect(self.run_imgtrans)

        self.titleBar.darkModeAction.setChecked(pcfg.darkmode)

        self.drawingPanel.set_config(pcfg.drawpanel)
        self.drawingPanel.initDLModule(module_manager)

        self.global_search_widget.imgtrans_proj = self.imgtrans_proj
        self.global_search_widget.setupReplaceThread(self.st_manager.pairwidget_list, self.st_manager.textblk_item_list)
        self.global_search_widget.replace_thread.finished.connect(self.on_global_replace_finished)

        self.configPanel.setupConfig()
        self.configPanel.save_config.connect(self.save_config)
        if not is_portable():
            self.configPanel.restart_requested.connect(self.restart_signal.emit)
            self.configPanel.check_update.connect(self.check_for_updates)
        self.configPanel.reload_textstyle.connect(self.load_textstyle_from_proj_dir)
        self.configPanel.font_list_changed.connect(self.on_show_only_custom_font)
        self.configPanel.compact_vertical_punctuation_changed.connect(
            self.st_manager.refresh_vertical_layouts
        )
        self.configPanel.apply_auto_tate_chu_yoko_requested.connect(
            self.apply_auto_tate_chu_yoko_to_project
        )
        self.on_show_only_custom_font(pcfg.let_show_only_custom_fonts_flag)
        self.font_refresh = FontRefreshController(self)
        self.font_change_detector = None
        if self.font_refresh.enabled:
            self.font_change_detector = FontChangeDetector(self)
            self.font_change_detector.system_fonts_changed.connect(
                self.font_refresh.request_system_refresh
            )
            self.font_change_detector.qt_database_changed.connect(
                self.font_refresh.request_database_sync
            )
        self.font_refresh.refreshed.connect(self.on_fonts_refreshed)
        self.font_refresh.busy_changed.connect(self.on_font_refresh_busy)
        self.font_refresh.status_changed.connect(self.on_font_refresh_status)
        self.textPanel.formatpanel.reload_fonts_requested.connect(
            self.font_refresh.request_manual_refresh
        )

        self.modeBar.textblockChecker.setChecked(pcfg.imgtrans_textblock)
        self.modeBar.referenceChecker.setChecked(pcfg.imgtrans_reference)
        self.referencePane.setVisible(pcfg.imgtrans_reference)
        # One mode is always on; older configs may hold both, where 文字 won.
        paint = pcfg.imgtrans_paintmode and not pcfg.imgtrans_textedit
        (self.modeBar.paintChecker if paint else self.modeBar.texteditChecker).click()

        self.textPanel.formatpanel.textstyle_panel.initStyles(text_styles)

        self.canvas.search_widget.whole_word_toggle.setChecked(pcfg.fsearch_whole_word)
        self.canvas.search_widget.case_sensitive_toggle.setChecked(pcfg.fsearch_case)
        self.canvas.search_widget.regex_toggle.setChecked(pcfg.fsearch_regex)
        self.canvas.search_widget.range_combobox.setCurrentIndex(pcfg.fsearch_range)
        self.global_search_widget.whole_word_toggle.setChecked(pcfg.gsearch_whole_word)
        self.global_search_widget.case_sensitive_toggle.setChecked(pcfg.gsearch_case)
        self.global_search_widget.regex_toggle.setChecked(pcfg.gsearch_regex)
        self.global_search_widget.range_combobox.setCurrentIndex(pcfg.gsearch_range)

        try:
            self.ocrSubWidget.loadCfgSublist(pcfg.ocr_sublist)
        except Exception as e:
            LOGGER.error(traceback.format_exc())
            pcfg.ocr_sublist = []
            self.ocrSubWidget.loadCfgSublist(pcfg.ocr_sublist)

        try:
            self.mtPreSubWidget.loadCfgSublist(pcfg.pre_mt_sublist)
        except Exception as e:
            LOGGER.error(traceback.format_exc())
            pcfg.pre_mt_sublist = []
            self.mtPreSubWidget.loadCfgSublist(pcfg.pre_mt_sublist)

        try:
            self.mtSubWidget.loadCfgSublist(pcfg.mt_sublist)
        except Exception as e:
            LOGGER.error(traceback.format_exc())
            pcfg.mt_sublist = []
            self.mtSubWidget.loadCfgSublist(pcfg.mt_sublist)

    def setupConfigUI(self) -> None:
        self.configPanel.showConfigDialog()

    def on_llm_context_project_changed(self) -> None:
        """Join editor changes to the window's normal project-save flow."""
        if self._llm_context_dirty:
            return
        self._llm_context_dirty = True
        self.canvas.setProjSaveState(True)

    def check_for_updates(self, manual: bool = True, show_release_info: bool = False) -> None:
        if is_portable():
            return
        if self.update_thread.isBusy():
            LOGGER.info('Ignored update check request because an update check or update is already running.')
            return
        self._manual_update_check = manual
        self.configPanel.setUpdateChecking(True)
        self.configPanel.setLatestVersion(self.tr('Checking...'))
        self.update_thread.checkLatest(show_release_info=show_release_info)

    def apply_confirmed_update(self, release_info, current_version: str) -> None:
        if is_portable():
            return
        if self.update_thread.isBusy():
            LOGGER.info('Ignored update apply request because an update check or update is already running.')
            return
        self.configPanel.setUpdateChecking(True)
        self.update_progress_msgbox.zero_progress()
        self.update_progress_msgbox.setTaskName(self.tr('Downloading update: '))
        self.update_progress_msgbox.updateTaskProgress(0, release_info.version)
        self.update_progress_msgbox.show_fitted()
        self._update_progress_visible = True
        self.update_thread.applyUpdate(release_info, current_version)

    def on_update_progress_changed(self, payload: dict):
        if not self._update_progress_visible:
            return
        progress = payload.get('progress', 0)
        message = payload.get('message', '')
        event = payload.get('event', '')
        task_names = {
            'backup_source': self.tr('Backing up current version: '),
            'download_start': self.tr('Downloading update: '),
            'download_progress': self.tr('Downloading update: '),
            'download_done': self.tr('Downloading update: '),
            'git_safety': self.tr('Saving local changes: '),
            'extract_source': self.tr('Installing update: '),
            'replace_source': self.tr('Installing update: '),
            'done': self.tr('Installing update: '),
        }
        self.update_progress_msgbox.setTaskName(task_names.get(event, self.tr('Updating: ')))
        self.update_progress_msgbox.updateTaskProgress(progress, message)

    def on_update_finished(self, result):
        if self._update_progress_visible:
            self.update_progress_msgbox.done(0)
            self._update_progress_visible = False
        self.configPanel.setUpdateChecking(False)
        if result.latest_version:
            self.configPanel.setLatestVersion(result.latest_version)

        if result.status in {'available', 'preview'}:
            allow_update = result.status == 'available'
            if self.confirm_update_release(result, allow_update=allow_update) and allow_update:
                QTimer.singleShot(
                    0,
                    lambda info=result.release_info, current=result.current_version: self.apply_confirmed_update(info, current),
                )
            return

        if result.status == 'up_to_date':
            if self._manual_update_check:
                create_info_dialog(
                    self.tr('Already up-to-date.') + f'\n{result.current_version}'
                )
            else:
                LOGGER.info(f'BallonsTranslator is already up-to-date: {result.current_version}')
            return

        if result.status == 'updated':
            # launch.restart() closes this window synchronously. closeEvent()
            # conditionally saves the project and waits for image IO before exec.
            self.update_thread.wait()
            self.restart_signal.emit()
            return

        LOGGER.warning(f'Ignored unexpected updater result status: {result.status}')

    def on_update_failed(self, error_msg: str, detail_traceback: str):
        if self._update_progress_visible:
            self.update_progress_msgbox.done(0)
            self._update_progress_visible = False
        self.configPanel.setUpdateChecking(False)
        self.on_create_errdialog(
            error_msg + '\n' + self.tr('Failed to check for updates.'),
            detail_traceback,
            '',
        )

    def confirm_update_release(self, result, allow_update: bool = True) -> bool:
        dialog = UpdateReleaseDialog(
            result,
            self,
            display_language=pcfg.display_lang,
            allow_update=allow_update,
        )
        accepted = getattr(getattr(QDialog, 'DialogCode', QDialog), 'Accepted')
        return dialog.exec() == accepted

    def set_display_lang(self, lang: str):
        self.retranslateUI()

    def OpenProj(self, proj_path: str) -> bool:
        if self.portable_chapter is not None:
            self.portable_chapter.open_inputs([proj_path])
            return False
        if osp.isdir(proj_path):
            opened = self.openDir(proj_path)
        else:
            opened = self.openDir(osp.dirname(osp.abspath(proj_path)), json_path=proj_path)
        if opened and pcfg.let_textstyle_indep_flag and not shared.HEADLESS:
            self.load_textstyle_from_proj_dir(from_proj=True)
        return opened

    def load_textstyle_from_proj_dir(self, from_proj=False):
        if from_proj:
            text_style_path = osp.join(self.imgtrans_proj.directory, 'textstyles.json')
        else:
            text_style_path = 'config/textstyles/default.json'
        if osp.exists(text_style_path):
            load_textstyle_from(text_style_path)
            self.textPanel.formatpanel.textstyle_panel.setStyles(text_styles)
        else:
            pcfg.text_styles_path = text_style_path
            save_text_styles()

    def on_fonts_refreshed(self) -> None:
        for item in self.st_manager.textblk_item_list:
            item.refresh_font_metrics()
        self.on_show_only_custom_font(pcfg.let_show_only_custom_fonts_flag)

    def on_font_refresh_status(self, label: str, detail: str) -> None:
        button = self.textPanel.formatpanel.reloadFontsButton
        if button is not None:
            button.setToolTip(detail)

    def on_font_refresh_busy(self, busy: bool) -> None:
        button = self.textPanel.formatpanel.reloadFontsButton
        if button is not None:
            button.set_busy(busy)

    def on_show_only_custom_font(self, only_custom: bool) -> None:
        registry = shared.FONT_REGISTRY
        entries = registry.entries(only_custom, pcfg.excluded_fonts)
        self.textPanel.formatpanel.update_font_entries(entries)

    def openDir(self, directory: str, *, json_path: Optional[str] = None) -> bool:
        # A hidden portable canvas is only a snapshot. The queue or the name
        # editor may already have updated its chapter on disk.
        chapter = self.portable_chapter
        if self.opening_dir or self._saving_page:
            return False
        if not shared.HEADLESS and (chapter is None or chapter.ui.manual):
            self.st_manager.formatpanel.resolve_text_transform_edits_for_save()
            if not self.conditional_save():
                return False
        self.opening_dir = True
        try:
            if json_path is None:
                self.generate_tif_thumbnails(directory)
            self.imgtrans_proj.load(directory, json_path=json_path,
                                    select_first_on_empty_current=chapter is not None)
            self.st_manager.clearSceneTextitems(SceneTextReplacementReason.PROJECT_RELOAD)
            self.canvas.clear_undostack(update_saved_step=True)
            self._llm_context_dirty = False
            self.titleBar.setTitleContent(osp.basename(json_path or directory))
            initial_page = self.imgtrans_proj.current_img
            self.updatePageList()
            if self.imgtrans_proj.current_img != initial_page:
                return False
            if not self.imgtrans_proj.img_valid:
                self.canvas.updateCanvas()
                self.titleBar.setTitleContent(page_name='', save_state='')
            if json_path:
                self.leftBar.updateRecentProjList(self.imgtrans_proj.proj_path)
            return True
        except Exception as error:
            create_error_dialog(error, self.tr('无法打开工程 ') + (json_path or directory))
            return False
        finally:
            self.opening_dir = False

    def generate_tif_thumbnails(self, directory: str):
        """
        为目录中的TIF文件生成预览图，并确保只加载预览图
        """
        try:
            from ballontranslator.utils.io_utils import create_thumbnail, find_tif_files
            # 查找目录中的所有TIF文件
            tif_files = find_tif_files(directory)
            
            # 为每个TIF文件生成预览图
            for tif_file in tif_files:
                tif_path = osp.join(directory, tif_file)
                # 检查是否已经存在对应的预览图
                base_path = Path(tif_path)
                thumb_path = base_path.parent / f"{base_path.stem}_thumb.jpg"
                
                # 如果预览图不存在，则生成预览图
                if not osp.exists(thumb_path):
                    create_thumbnail(tif_path, max_width=1000)
                    
        except Exception as e:
            LOGGER.error(f"Failed to generate TIF thumbnails: {e}")
        
    def dropOpenDir(self, directory: str) -> None:
        if isinstance(directory, str) and osp.exists(directory):
            if self.OpenProj(directory) and osp.isdir(directory):
                self.leftBar.updateRecentProjList(directory)

    def updatePageList(self):
        if self.pageList.count() != 0:
            self.pageList.clear()
        if len(self.imgtrans_proj.pages) >= shared.PAGELIST_THUMBNAIL_MAXNUM:
            item_func = lambda imgname: QListWidgetItem(imgname)
        else:
            item_func = lambda imgname:\
                QListWidgetItem(QIcon(osp.join(self.imgtrans_proj.directory, imgname)), imgname)
        for imgname in self.imgtrans_proj.pages:
            lstitem =  item_func(imgname)
            self.pageList.addItem(lstitem)
            if imgname == self.imgtrans_proj.current_img:
                self.pageList.setCurrentItem(lstitem)
        # The initial row may have been selected before all the pages were added.
        if self.portable_chapter is not None:
            self.portable_chapter.ui.bottom_pages.refresh()
        self.llmContextEditor.set_project(self.imgtrans_proj)

    def _set_left_panel_content(
        self,
        content: Optional[QWidget],
    ) -> None:
        if content is None:
            self.llmContextEditor.hide()
            return
        self.leftStackWidget.setCurrentWidget(content)
        self._sync_llm_context_editor_visibility()
        self.llmContextEditor.show()

    def _sync_llm_context_editor_visibility(self) -> None:
        self.llmContextEditor.set_context_visible(
            self.leftStackWidget.currentWidget() is self.pageList
        )

    def pageLabelStateChanged(self) -> None:
        setup = self.leftBar.showPageListLabel.isChecked()
        if setup:
            if self.leftBar.globalSearchChecker.isChecked():
                self.leftBar.globalSearchChecker.setChecked(False)
            self._set_left_panel_content(self.pageList)
        else:
            self._set_left_panel_content(None)
        pcfg.show_page_list = setup
        save_config()

    def on_canvas_inpaint_timed_out(self, seconds: int, request_key: Optional[str]) -> None:
        if self.portable_chapter is not None:
            # The portable workspace shows its own notice.
            return
        create_info_dialog(self.tr(
            'Inpainting gave no result after {} seconds and was abandoned; this stroke was not applied. '
            '{} If it times out again, save and restart the editor.'
        ).format(seconds, self._unapplied_stroke_note(request_key)))

    def _unapplied_stroke_note(self, request_key: Optional[str]) -> str:
        """What the user can do about the area of a stroke that was not applied."""
        # The brush keeps its mask only while its tool stays up; the wand and
        # the rectangle tool have no mask to keep.
        if not self.drawingPanel.has_retained_inpaint_mask(request_key):
            return self.tr('Paint or select the area again to retry.')
        return self.tr(
            'Its mask stays on the canvas: paint over it again to retry, or switch tools to discard it.'
        )

    def on_canvas_inpaint_unapplied(self, reason: str, request_key: Optional[str]) -> None:
        if self.portable_chapter is not None:
            return
        kept = self._unapplied_stroke_note(request_key)
        if reason == 'retry-failed':
            message = self.tr(
                'Inpainting gave no result, was run once more and gave none again; this stroke was not applied. '
                '{} If it keeps failing, save and restart the editor.'
            )
        elif reason == 'changed':
            message = self.tr(
                'Inpainting gave no result, and the area under the stroke was edited meanwhile, '
                'so it was not run again; this stroke was not applied. {}'
            )
        elif reason == 'source-changed':
            message = self.tr('The image or mask in this area changed while the stroke was waiting. '
                              'This stroke was skipped. {}')
        else:
            message = self.tr(
                'The inpainting process stopped responding and could not be ended; this stroke was not applied '
                'and inpainting is unavailable for now. {} Editing text and saving still work. '
                'Save your work and restart the editor.'
            )
        create_info_dialog(message.format(kept))

    def on_canvas_inpaint_load_timed_out(self, seconds: int) -> None:
        if self.portable_chapter is not None:
            return
        create_info_dialog(self.tr(
            'The inpainting model was not ready after {} seconds; this stroke was not applied. '
            'Save your work and restart the editor before running any model again.'
        ).format(seconds))

    def on_model_load_blocked(self) -> None:
        if self.portable_chapter is not None:
            return
        create_info_dialog(self.tr(
            'A model load that was given up has still not finished, so loading another model now would hang too; '
            'this operation was not started. Editing text, saving and closing still work. '
            'Save your work and restart the editor.'
        ))

    def on_helper_gpu_blocked(self) -> None:
        if self.portable_chapter is not None:
            self.portable_chapter.ui.notify('上一次修补尚未结束或正在释放显卡。这次操作没有开始，可以继续改字、翻页和保存。'
                                           '如果一直无法重试，请保存后重启编辑器。')
        else:
            create_info_dialog(self.tr('Inpainting or GPU handoff is still in progress. This operation did not '
                                       'start. Try again later. Editing, changing pages and saving still work.'))

    def closeEvent(self, event: QCloseEvent) -> None:
        chapter = self.portable_chapter
        if self._saving_page or self.opening_dir or (chapter and chapter._models_running()):
            event.ignore()
            return
        # Resolve typed numeric edits before testing dirty state. No shutdown
        # side effects until the user has accepted any loss of unsaved work.
        if chapter is None or chapter.ui.manual:
            self.st_manager.formatpanel.resolve_text_transform_edits_for_save()
            if not self.conditional_save(keep_exist_as_backup=True):
                answer = QMessageBox.question(
                    self, self.tr('关闭编辑器'),
                    self.tr('当前页未能完整保存。仍要关闭吗？未保存的修改将丢失。'),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    event.ignore()
                    return
        if not self.imsave_thread.wait_for_saves(self):
            event.ignore()
            return
        if chapter is not None and not chapter.close_allowed():
            event.ignore()
            return
        if self.font_change_detector is not None:
            self.font_change_detector.stop()
        self.font_refresh.shutdown()
        if self.auto_tate_chu_yoko_thread.isRunning():
            self.auto_tate_chu_yoko_thread.request_stop()
            self.auto_tate_chu_yoko_thread.wait()
        self.module_manager.close_inpaint_helper()
        self.st_manager.hovering_transwidget = None
        self.st_manager.blockSignals(True)
        self.canvas.prepareClose()
        pcfg.custom_colors = _current_custom_colors()
        self.save_config()
        return super().closeEvent(event)

    def changeEvent(self, event: QEvent):
        if event.type() == QEvent.Type.WindowStateChange:
            if self.windowState() & Qt.WindowState.WindowMaximized:
                if not shared.ON_MACOS:
                    self.titleBar.maxBtn.setChecked(True)
        elif event.type() == QEvent.Type.ActivationChange:
            self.canvas.on_activation_changed()

        super().changeEvent(event)
    
    def retranslateUI(self) -> None:
        if is_portable():
            if self.save_config():
                QMessageBox.information(self, '界面语言', f'保存好手头的工作后，关闭并重新打开 {shared.PORTABLE_APP_NAME} 即可切换语言。')
            else:
                QMessageBox.warning(self, '界面语言', '配置未能保存，请检查 config.json 的写入权限。')
            return
        # according to https://stackoverflow.com/questions/27635068/how-to-retranslate-dynamically-created-widgets
        # we got to do it manually ... I'd rather restart the program
        msg = QMessageBox()
        msg.setText(self.tr('Restart to apply changes? \n'))
        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        ret = msg.exec_()
        if ret == QMessageBox.StandardButton.Yes:
            self.restart_signal.emit()

    def save_config(self) -> bool:
        return save_config()

    def onHideCanvas(self):
        self.canvas.clearToolStates()

    def conditional_save(self, keep_exist_as_backup: bool = False) -> bool:
        """Save manual changes before releasing the page, including delayed image writes."""
        if self.opening_dir:
            return True
        if not (self.canvas.projstate_unsaved or self._llm_context_dirty):
            return True
        update_scene_text = self.canvas.text_change_unsaved()
        draw_changed = self.canvas.draw_change_unsaved()
        if self._llm_context_dirty and not update_scene_text and not draw_changed:
            try:
                self.imgtrans_proj.save(keep_exist_as_backup=keep_exist_as_backup)
            except Exception as error:
                create_error_dialog(error, self.tr('页面摘要或记忆未能保存，请检查工程文件后重试。'))
                return False
            self._llm_context_dirty = False
            self.canvas.setProjSaveState(False)
            return True
        return self.saveCurrentPage(
            update_scene_text, True, restore_interface=True, save_rst_only=not draw_changed,
            keep_exist_as_backup=keep_exist_as_backup, wait_for_write=True,
        )

    def pageListCurrentItemChanged(
        self, item: Optional[QListWidgetItem], previous: Optional[QListWidgetItem],
    ) -> None:
        if item is None:
            return
        self.page_changing = True
        switched = False
        try:
            if not self.opening_dir:
                if self._saving_page:
                    return
                self.st_manager.formatpanel.resolve_text_transform_edits_for_page_change()
                if self.save_on_page_changed and not self.conditional_save():
                    return
                # Read all pixels before giving up the old scene and its history.
                self.imgtrans_proj.set_current_img(item.text())
            # Opening already decoded the initial page in the project preflight.
            switched = True
            self.st_manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
            self.llmContextEditor.set_page(item.text())
            self.canvas.clear_undostack(update_saved_step=True)
            self.canvas.updateCanvas()
            self.st_manager.populateSceneTextitems()
            self.titleBar.setTitleContent(page_name=self.imgtrans_proj.current_img)
            self.module_manager.handle_page_changed()
            self.drawingPanel.handle_page_changed()
        except Exception as error:
            if switched:
                # A half-populated scene must never replace the complete block
                # list on Ctrl+S. Deselect it so the page can be retried.
                self.st_manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
                self.imgtrans_proj.set_current_img(None)
                self.canvas.clear_undostack(update_saved_step=True)
                self.canvas.updateCanvas()
                self.llmContextEditor.set_page(None)
                self.titleBar.setTitleContent(page_name='', save_state='')
                previous = None
                switched = False
            create_error_dialog(error, self.tr('无法切换到页面 ') + item.text())
        finally:
            if not switched:
                with QSignalBlocker(self.pageList):
                    self.pageList.setCurrentItem(previous)
                # Qt finishes the mouse press by selecting the clicked row even
                # after currentItemChanged rejected it. Reconcile after the event.
                QTimer.singleShot(0, self._restore_page_selection)
            self.page_changing = False

    def _restore_page_selection(self) -> None:
        item = self.pageList.currentItem()
        if item is None:
            self.pageList.clearSelection()
        elif not item.isSelected():
            item.setSelected(True)

    def setupShortcuts(self) -> None:
        self.titleBar.textedit_trigger.connect(self.shortcutTextedit)
        self.titleBar.drawboard_trigger.connect(self.shortcutDrawboard)
        self.titleBar.redo_trigger.connect(self.on_redo)
        self.titleBar.undo_trigger.connect(self.on_undo)
        self.titleBar.page_search_trigger.connect(self.on_page_search)
        self.titleBar.global_search_trigger.connect(self.on_global_search)
        self.titleBar.replacePreMTkeyword_trigger.connect(self.show_pre_MT_keyword_window)
        self.titleBar.replaceMTkeyword_trigger.connect(self.show_MT_keyword_window)
        self.titleBar.replaceOCRkeyword_trigger.connect(self.show_OCR_keyword_window)
        self.titleBar.show_module.connect(self.on_show_module)
        self.titleBar.importtstyle_trigger.connect(self.import_tstyles)
        self.titleBar.exporttstyle_trigger.connect(self.export_tstyles)
        self.titleBar.darkmode_trigger.connect(self.on_darkmode_triggered)
        if not is_portable():
            self.titleBar.merge_tool_trigger.connect(self.on_open_merge_tool)
        self.titleBar.ps_bridge_trigger.connect(self.on_open_photoshop_bridge)
        self.titleBar.path_reorder_trigger.connect(self.on_path_reorder)
        self.canvas.path_reorder_mode_changed.connect(
            self.titleBar.path_reorder_action.setChecked
        )
        self.titleBar.font_exclusion_trigger.connect(
            self.configPanel.show_font_exclusion_dialog
        )

        # Portable A/D shortcuts belong to their respective preview and editor views.
        if self.portable_chapter is None:
            shortcutA = QShortcut(QKeySequence("A"), self)
            shortcutA.activated.connect(self.shortcutBefore)
            shortcutD = QShortcut(QKeySequence("D"), self)
            shortcutD.activated.connect(self.shortcutNext)
        shortcutPageUp = QShortcut(QKeySequence(QKeySequence.StandardKey.MoveToPreviousPage), self)
        shortcutPageUp.activated.connect(self.shortcutBefore)

        shortcutPageDown = QShortcut(QKeySequence(QKeySequence.StandardKey.MoveToNextPage), self)
        shortcutPageDown.activated.connect(self.shortcutNext)

        shortcutTextblock = QShortcut(QKeySequence("W"), self)
        shortcutTextblock.activated.connect(self.shortcutTextblock)
        shortcutZoomIn = QShortcut(QKeySequence.StandardKey.ZoomIn, self)
        shortcutZoomIn.activated.connect(self.canvas.gv.scale_up_signal)
        shortcutZoomOut = QShortcut(QKeySequence.StandardKey.ZoomOut, self)
        shortcutZoomOut.activated.connect(self.canvas.gv.scale_down_signal)
        shortcutCtrlD = QShortcut(QKeySequence("Ctrl+D"), self)
        shortcutCtrlD.activated.connect(self.shortcutCtrlD)
        shortcutSpace = QShortcut(QKeySequence("Space"), self)
        shortcutSpace.activated.connect(self.shortcutSpace)
        shortcutSelectAll = QShortcut(QKeySequence.StandardKey.SelectAll, self)
        shortcutSelectAll.activated.connect(self.shortcutSelectAll)

        shortcutEscape = QShortcut(QKeySequence("Escape"), self)
        shortcutEscape.activated.connect(self.shortcutEscape)

        shortcutBold = QShortcut(QKeySequence.StandardKey.Bold, self)
        shortcutBold.activated.connect(self.shortcutBold)
        shortcutItalic = QShortcut(QKeySequence.StandardKey.Italic, self)
        shortcutItalic.activated.connect(self.shortcutItalic)
        shortcutUnderline = QShortcut(QKeySequence.StandardKey.Underline, self)
        shortcutUnderline.activated.connect(self.shortcutUnderline)
        shortcutCapitalize = QShortcut(QKeySequence("Ctrl+Q"), self)
        shortcutCapitalize.activated.connect(
            self.st_manager.capitalize_selected_textitems
        )

        shortcutDelete = QShortcut(QKeySequence.StandardKey.Delete, self)
        shortcutDelete.activated.connect(self.shortcutDelete)

        drawpanel_shortcuts = {'hand': 'H', 'rect': 'R', 'inpaint': 'J', 'pen': 'B'}
        for tool_name, shortcut_key in drawpanel_shortcuts.items():
            shortcut = QShortcut(QKeySequence(shortcut_key), self)
            key = getattr(QKEY, f'Key_{shortcut_key}')
            shortcut.activated.connect(partial(
                self.drawingPanel.shortcutSetCurrentToolByName,
                tool_name,
                key,
            ))
            self.drawingPanel.setShortcutTip(tool_name, shortcut_key)
        if self.portable_chapter is not None:
            ui = self.portable_chapter.ui
            ui.editor_shortcuts = [
                shortcut for shortcut in self.findChildren(QShortcut, options=Qt.FindChildOption.FindDirectChildrenOnly)
                if shortcut is not shortcutDelete and shortcut.isEnabled()
            ]
            for shortcut in ui.editor_shortcuts:
                shortcut.setEnabled(ui.manual)

    def shortcutNext(self):
        sender: QShortcut = self.sender()
        if isinstance(sender, QShortcut):
            if sender.key() == QKEY.Key_D:
                if self.canvas.editing_textblkitem is not None:
                    return
        if self.centralStackWidget.currentIndex() == 0:
            focus_widget = self.app.focusWidget()
            if self.st_manager.is_editting():
                self.st_manager.on_switch_textitem(1)
            elif isinstance(focus_widget, (SourceTextEdit, TransTextEdit)):
                self.st_manager.on_switch_textitem(1, current_editing_widget=focus_widget)
            elif self.portable_chapter is not None:
                self.portable_chapter.ui.bottom_pages.turn(1)
            else:
                index = self.pageList.currentIndex()
                page_count = self.pageList.count()
                if index.isValid():
                    row = index.row()
                    row = (row + 1) % page_count
                    self.pageList.setCurrentRow(row)

    def shortcutBefore(self):
        sender: QShortcut = self.sender()
        if isinstance(sender, QShortcut):
            if sender.key() == QKEY.Key_A:
                if self.canvas.editing_textblkitem is not None:
                    return
        if self.centralStackWidget.currentIndex() == 0:
            focus_widget = self.app.focusWidget()
            if self.st_manager.is_editting():
                self.st_manager.on_switch_textitem(-1)
            elif isinstance(focus_widget, (SourceTextEdit, TransTextEdit)):
                self.st_manager.on_switch_textitem(-1, current_editing_widget=focus_widget)
            elif self.portable_chapter is not None:
                self.portable_chapter.ui.bottom_pages.turn(-1)
            else:
                index = self.pageList.currentIndex()
                page_count = self.pageList.count()
                if index.isValid():
                    row = index.row()
                    row = (row - 1 + page_count) % page_count
                    self.pageList.setCurrentRow(row)

    def shortcutTextedit(self):
        if self.centralStackWidget.currentIndex() == 0:
            self.modeBar.texteditChecker.click()

    def shortcutTextblock(self):
        if self.centralStackWidget.currentIndex() == 0:
            if self.modeBar.texteditChecker.isChecked():
                self.modeBar.textblockChecker.click()

    def shortcutDrawboard(self):
        if self.centralStackWidget.currentIndex() == 0:
            self.modeBar.paintChecker.click()

    def shortcutCtrlD(self):
        if self.centralStackWidget.currentIndex() == 0:
            if self.drawingPanel.isVisible():
                if self.drawingPanel.currentTool == self.drawingPanel.rectTool:
                    self.drawingPanel.rectPanel.delete_btn.click()
            elif self.canvas.textEditMode():
                self.canvas.delete_textblks.emit(0)

    def shortcutSelectAll(self):
        if self.centralStackWidget.currentIndex() == 0:
            if self.textPanel.isVisible():
                if self.canvas.txtblkShapeControl.handle_shortcut(
                    QKEY.Key_A, Qt.KeyboardModifier.ControlModifier,
                ):
                    return
                self.st_manager.set_blkitems_selection(True)

    def shortcutSpace(self):
        if self.centralStackWidget.currentIndex() == 0:
            if self.drawingPanel.isVisible():
                if self.drawingPanel.currentTool == self.drawingPanel.rectTool:
                    self.drawingPanel.rectPanel.inpaint_btn.click()

    def shortcutBold(self) -> None:
        if self.textPanel.formatpanel.isVisible():
            self.textPanel.formatpanel.toggle_bold()

    def shortcutDelete(self):
        chapter = getattr(self, 'portable_chapter', None)
        if chapter is not None and chapter.handle_delete_key():
            return
        if self.canvas.gv.isVisible():
            if self.canvas.txtblkShapeControl.handle_shortcut(
                QKEY.Key_Delete, Qt.KeyboardModifier.NoModifier,
            ):
                return
            self.canvas.delete_textblks.emit(1)

    def shortcutItalic(self):
        if self.textPanel.formatpanel.isVisible():
            self.textPanel.formatpanel.formatBtnGroup.italicBtn.click()

    def shortcutUnderline(self):
        if self.textPanel.formatpanel.isVisible():
            self.textPanel.formatpanel.formatBtnGroup.underlineBtn.click()

    def on_redo(self):
        self.st_manager.formatpanel.resolve_text_transform_edits_for_history_change()
        self.canvas.redo()

    def on_undo(self):
        self.st_manager.formatpanel.resolve_text_transform_edits_for_history_change()
        self.canvas.undo()

    def on_page_search(self) -> None:
        if self.canvas.gv.isVisible():
            self.canvas.cancel_path_reorder()
            fo = self.app.focusObject()
            sel_text = ''
            tgt_edit = None
            blkitem = self.canvas.editing_textblkitem
            if fo == self.canvas.gv and blkitem is not None:
                sel_text = blkitem.textCursor().selectedText()
                tgt_edit = self.st_manager.pairwidget_list[blkitem.idx].e_trans
            elif isinstance(fo, QTextEdit) or isinstance(fo, QPlainTextEdit):
                sel_text = fo.textCursor().selectedText()
                if isinstance(fo, SourceTextEdit):
                    tgt_edit = fo
            se = self.canvas.search_widget.search_editor
            se.setFocus()
            if sel_text != '':
                se.setPlainText(sel_text)
                cursor = se.textCursor()
                cursor.select(QTextCursor.SelectionType.Document)
                se.setTextCursor(cursor)

            if self.canvas.search_widget.isHidden():
                self.canvas.search_widget.show()
            self.canvas.search_widget.setCurrentEditor(tgt_edit)

    def on_global_search(self):
        if self.canvas.gv.isVisible():
            if not self.leftBar.globalSearchChecker.isChecked():
                self.leftBar.globalSearchChecker.click()
            fo = self.app.focusObject()
            sel_text = ''
            blkitem = self.canvas.editing_textblkitem
            if fo == self.canvas.gv and blkitem is not None:
                sel_text = blkitem.textCursor().selectedText()
            elif isinstance(fo, QTextEdit) or isinstance(fo, QPlainTextEdit):
                sel_text = fo.textCursor().selectedText()
            se = self.global_search_widget.search_editor
            se.setFocus()
            if sel_text != '':
                se.setPlainText(sel_text)
                cursor = se.textCursor()
                cursor.select(QTextCursor.SelectionType.Document)
                se.setTextCursor(cursor)
                
                self.global_search_widget.commit_search()

    def show_pre_MT_keyword_window(self):
        self.mtPreSubWidget.show()

    def show_MT_keyword_window(self):
        self.mtSubWidget.show()


    def show_OCR_keyword_window(self):
        self.ocrSubWidget.show()

    def on_open_merge_tool(self):
        """打开区域合并工具对话框"""
        if not hasattr(self, 'merge_dialog') or self.merge_dialog is None:
            from .merge_dialog import MergeDialog
            from qtpy.QtCore import QThread
            from qtpy.QtWidgets import QProgressDialog
            from ballontranslator.utils import merger
            
            self.merge_dialog = MergeDialog(self)
            self.merge_dialog.run_current_clicked.connect(lambda: self.run_merge_task(on_current=True))
            self.merge_dialog.run_all_clicked.connect(lambda: self.run_merge_task(on_current=False))
        
        if self.merge_dialog.isVisible():
            self.merge_dialog.raise_()
            self.merge_dialog.activateWindow()
        else:
            self.merge_dialog.show()

    def on_open_photoshop_bridge(self):
        """Open Photoshop Bridge & Tools dialog"""
        if not hasattr(self, 'ps_bridge_dialog') or self.ps_bridge_dialog is None:
            from .ps_bridge_dialog import PhotoshopBridgeDialog
            self.ps_bridge_dialog = PhotoshopBridgeDialog(self, project=self.imgtrans_proj)
        
        self.ps_bridge_dialog.refresh_status()
        if self.ps_bridge_dialog.isVisible():
            self.ps_bridge_dialog.raise_()
            self.ps_bridge_dialog.activateWindow()
        else:
            self.ps_bridge_dialog.show()

    def prepare_photoshop_bridge_context(self) -> dict:
        """Save current app state before Photoshop reads the project snapshot."""
        from .ps_bridge_dialog import project_state_matches_disk

        project = self.imgtrans_proj
        if not project.proj_path:
            raise RuntimeError(self.tr("No project is open."))
        saved = self.saveCurrentPage(
            update_scene_text=True,
            save_proj=True,
            restore_interface=True,
            save_rst_only=False,
            keep_exist_as_backup=True, wait_for_write=True,
        )
        if not saved or not project_state_matches_disk(project):
            raise RuntimeError(
                self.tr("The project could not be saved before opening Photoshop.")
            )
        return {
            "project_path": project.proj_path,
            "active_page": project.current_img or "",
        }

    def apply_photoshop_bridge_updates(self, payload: dict) -> int:
        """Validate and persist Photoshop changes through project ownership."""
        from .ps_bridge_dialog import (
            project_state_matches_disk,
            validate_photoshop_bridge_updates,
        )

        if self.canvas.projstate_unsaved:
            raise RuntimeError(
                self.tr(
                    "BallonsTranslator has unsaved changes. Save them, then check "
                    "for the Photoshop update again."
                )
            )
        if not project_state_matches_disk(self.imgtrans_proj):
            raise RuntimeError(
                self.tr(
                    "The project file changed outside BallonsTranslator. Reload it "
                    "before applying Photoshop changes."
                )
            )

        page_name, updates = validate_photoshop_bridge_updates(
            self.imgtrans_proj,
            payload,
        )
        changed = []
        for block, translation, font_size in updates:
            if (
                block.translation != translation
                or (font_size is not None and block.font_size != font_size)
            ):
                changed.append((block, translation, font_size))
        if not changed:
            return 0

        old_values = [
            (block, block.translation, block.rich_text, block.font_size)
            for block, _, _ in changed
        ]
        for block, translation, font_size in changed:
            if block.translation != translation:
                block.translation = translation
                # Rich HTML contains its own text and would otherwise hide the
                # plain translation received from Photoshop.
                block.rich_text = ""
            if font_size is not None:
                block.font_size = font_size

        current_page_updated = page_name == self.imgtrans_proj.current_img
        try:
            if current_page_updated:
                self.st_manager.updateSceneTextitems()
            self.imgtrans_proj.save(keep_exist_as_backup=True)
        except Exception as error:
            for block, translation, rich_text, font_size in old_values:
                block.translation = translation
                block.rich_text = rich_text
                block.font_size = font_size
            if current_page_updated:
                self.st_manager.updateSceneTextitems()
            raise RuntimeError(
                self.tr("Failed to save Photoshop changes: {error}").format(
                    error=error
                )
            ) from error

        if current_page_updated:
            self.canvas.setProjSaveState(False)
            self.canvas.update_saved_undostep()
        return len(changed)

    def on_path_reorder(self, checked: bool) -> None:
        if not checked:
            self.canvas.cancel_path_reorder()
            return
        if (
            self.centralStackWidget.currentIndex() != 0
            or len(self.st_manager.textblk_item_list) < 2
        ):
            self.titleBar.path_reorder_action.setChecked(False)
            return

        if not self.modeBar.texteditChecker.isChecked():
            self.modeBar.texteditChecker.click()
        editing_item = self.canvas.editing_textblkitem
        if editing_item is not None and editing_item.isEditing():
            editing_item.endEdit(keep_focus=False)
        if not self.canvas.start_path_reorder():
            self.titleBar.path_reorder_action.setChecked(False)

    def run_merge_task(self, on_current: bool = False) -> None:
        """执行区域合并任务"""
        from ballontranslator.utils import merger
        from qtpy.QtWidgets import QMessageBox
        
        if self.imgtrans_proj.is_empty:
            QMessageBox.warning(self, "警告", "请先打开一个项目")
            return
        
        config = self.merge_dialog.get_config()
        
        if on_current:
            # 对当前文件运行 - 直接在内存中操作，不读写文件
            from ballontranslator.utils.textblock import TextBlock
            
            current_img = self.imgtrans_proj.current_img
            if not current_img:
                QMessageBox.warning(self, "警告", "没有当前文件")
                return
            
            # 直接从内存获取当前页面的文本框
            if current_img not in self.imgtrans_proj.pages:
                QMessageBox.warning(self, "警告", "当前页面数据不存在")
                return
            
            textblocks = self.imgtrans_proj.pages[current_img]
            if not textblocks:
                QMessageBox.warning(self, "提示", "当前页面没有文本框")
                return
            
            # 将 TextBlock 对象转换为字典格式（merger 需要字典）
            initial_shapes = [blk.to_dict() for blk in textblocks]
            
            initial_count = len(initial_shapes)
            final_shapes, total_merged = merger.merge_regions(initial_shapes, config)
            if total_merged > 0:
                # 将字典转回 TextBlock 对象并更新内存
                self.imgtrans_proj.pages[current_img] = [TextBlock(**blk_dict) for blk_dict in final_shapes]
                # 刷新画布
                self.canvas.updateCanvas()
                self.st_manager.updateSceneTextitems()
                final_count = len(final_shapes)
                QMessageBox.information(self, "成功", f"合并完成: 框数 {initial_count} -> {final_count} (减少了 {initial_count - final_count} 个)")
            else:
                # 提供更详细的提示
                labels = set(s.get('label', '') for s in initial_shapes)
                detail_msg = f"未发生任何合并。\n共有 {initial_count} 个文本框。\n标签类型: {', '.join(labels) or '无'}\n\n"
                detail_msg += "建议：\n"
                detail_msg += "1. 尝试增大最大间隙值（如 100-200）\n"
                detail_msg += "2. 降低最小重叠比例（如 50-70%）\n"
                detail_msg += "3. 取消勾选'启用排除合并的标签'\n"
                detail_msg += "4. 检查标签是否在黑名单中"
                QMessageBox.warning(self, "提示", detail_msg)
        else:
            # 对所有文件运行
            img_list = list(self.imgtrans_proj.pages.keys())
            if not img_list:
                QMessageBox.warning(self, "警告", "项目中没有图片")
                return
            
            # 使用项目的 JSON 文件路径
            json_path = self.imgtrans_proj.proj_path
            if not json_path or not osp.exists(json_path):
                QMessageBox.warning(self, "警告", f"找不到项目 JSON 文件: {json_path}")
                return
            
            # 使用后台线程执行合并
            self.run_merge_all_async(json_path, img_list, config)
    
    def run_merge_all_async(self, json_path, img_list, config):
        """异步执行所有文件的合并"""
        from .io_thread import MergeThread
        
        # 创建合并线程（如果不存在）
        if not hasattr(self, 'merge_thread'):
            self.merge_thread = MergeThread()
            self.merge_thread.progress_changed.connect(self.on_merge_progress)
            self.merge_thread.merge_finished.connect(self.on_merge_finished)
            self.merge_thread.progress_bar.stop_clicked.connect(self.on_merge_stop)
        
        # 启动合并
        if self.merge_thread.runMerge(json_path, img_list, config):
            # 显示进度对话框
            self.merge_thread.progress_bar.zero_progress()
            self.merge_thread.progress_bar.show()
    
    def on_merge_progress(self, current, total):
        """合并进度更新"""
        progress = int(current / total * 100)
        self.merge_thread.progress_bar.updateTaskProgress(progress, f' {current}/{total}')
    
    def on_merge_stop(self):
        """停止合并"""
        if hasattr(self, 'merge_thread'):
            self.merge_thread.requestStop()
            self.merge_thread.progress_bar.hide()
    
    def on_merge_finished(self, success_count, fail_count):
        """合并完成"""
        self.merge_thread.progress_bar.hide()
        
        # 重新加载整个项目
        try:
            json_path = self.imgtrans_proj.proj_path
            current_img = self.imgtrans_proj.current_img
            self.imgtrans_proj.load_from_json(json_path)
            if current_img and current_img in self.imgtrans_proj.pages:
                self.imgtrans_proj.set_current_img(current_img)
                self.canvas.updateCanvas()
                self.st_manager.updateSceneTextitems()
        except:
            pass
        
        # 显示结果
        total = success_count + fail_count
        QMessageBox.information(self, "完成", f"区域合并完成\n成功: {success_count}/{total}\n失败: {fail_count}/{total}")

    def on_req_update_pagetext(self, *, detached: bool = False) -> ProjImgTrans:
        """Return a project view with live edits. A background export owns its text blocks."""
        project = self.imgtrans_proj
        current = project.current_img
        pending = current is not None and self.canvas.text_change_unsaved()
        if not pending and not detached:
            return project
        view = copy(project)
        view.pages = project.pages.copy()
        for name, blocks in project.pages.items():
            if pending and name == current:
                view.pages[name] = self.st_manager.snapshot_blocks(self.st_manager.textblk_item_list)
            elif detached:
                view.pages[name] = deepcopy(blocks)
        return view

    def on_req_move_page(self, page_name: str, force_save: bool = False) -> None:
        current = self.imgtrans_proj.current_img
        if current == page_name and not force_save:
            return
        search = self.global_search_widget
        old_changing, old_save = self.page_changing, self.save_on_page_changed
        self.page_changing = True
        self.save_on_page_changed = False
        try:
            # Rerender edits can bypass the normal document undo commands.
            self.st_manager.formatpanel.resolve_text_transform_edits_for_save()
            if force_save:
                self.canvas.text_undo_stack.resetClean()
                self.canvas.setProjSaveState(True)
            if not self.conditional_save():
                search.cancel_rerender()
                return
            self.pageList.setCurrentRow(self.imgtrans_proj.pagename2idx(page_name))
            if self.imgtrans_proj.current_img != page_name:
                search.cancel_rerender()
        finally:
            self.save_on_page_changed = old_save
            self.page_changing = old_changing

    def on_search_result_item_clicked(self, pagename: str, blk_idx: int, is_src: bool, start: int, end: int):
        idx = self.imgtrans_proj.pagename2idx(pagename)
        self.pageList.setCurrentRow(idx)
        if self.imgtrans_proj.current_img != pagename or not 0 <= blk_idx < len(self.st_manager.pairwidget_list):
            return
        pw = self.st_manager.pairwidget_list[blk_idx]
        edit = pw.e_source if is_src else pw.e_trans
        edit.setFocus()
        edit.ensure_scene_visible.emit()
        cursor = QTextCursor(edit.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        edit.setTextCursor(cursor)

    def shortcutEscape(self) -> None:
        if self.canvas.cancel_shape_fill():
            return
        if self.canvas.reset_brush_line():
            return
        if self.canvas.alpha_mask_edit_session.handle_escape():
            return
        if self.canvas.reframe_session.handle_escape():
            return
        if self.canvas.path_reorder_active:
            self.canvas.cancel_path_reorder()
            return
        if self.canvas.handle_transform_modal_shortcut(QKEY.Key_Escape):
            return
        if self.canvas.search_widget.isVisible():
            self.canvas.search_widget.hide()
        elif self.canvas.editing_textblkitem is not None and self.canvas.editing_textblkitem.isEditing():
            self.canvas.editing_textblkitem.endEdit()
        else:
            editor = self.app.focusWidget()
            if isinstance(editor, SourceTextEdit):
                editor.clearFocus()

    def setPaintMode(self):
        # The mode bar sends this only as 修图 turns on (and 文字 off).
        self.rightComicTransStackPanel.setCurrentIndex(0)
        self.drawingPanel.toolStrip.show()
        self.canvas.setPaintMode(True)
        self.st_manager.setTextEditMode(False)

    def setTextEditMode(self):
        # The mode bar sends this only as 文字 turns on (and 修图 off).
        self.drawingPanel.toolStrip.hide()
        self.rightComicTransStackPanel.setCurrentIndex(1)
        self.st_manager.setTextEditMode(True)
        self.setTextBlockMode()
        self.canvas.setPaintMode(False)

    def setTextBlockMode(self):
        mode = self.modeBar.textblockChecker.isChecked()
        self.canvas.setTextBlockMode(mode)
        pcfg.imgtrans_textblock = mode
        self.st_manager.showTextblkItemRect(mode)

    def setReferenceMode(self) -> None:
        shown = self.modeBar.referenceChecker.isChecked()
        pcfg.imgtrans_reference = shown
        self.referencePane.setVisible(shown)

    def manual_save(self) -> None:
        chapter = self.portable_chapter
        if self.opening_dir or self._saving_page or (chapter and not chapter.ui.manual):
            return
        if self.imgtrans_proj.directory is not None:
            self.saveCurrentPage(restore_interface=True, wait_for_write=True)

    def saveCurrentPage(
        self,
        update_scene_text: bool = True,
        save_proj: bool = True,
        restore_interface: bool = False,
        save_rst_only: bool = False,
        keep_exist_as_backup: bool = False,
        save_result: bool = True,
        wait_for_write: bool = False,
    ) -> bool:
        
        if not self.imgtrans_proj.img_valid:
            return not self.canvas.projstate_unsaved

        if update_scene_text or save_proj:
            # Resolve text-transform editor state before both the canonical
            # project snapshot and the result-image render consume it. The
            # render-only translation completion path saves its project first.
            self.st_manager.formatpanel.resolve_text_transform_edits_for_save()

        if restore_interface:
            set_canvas_focus = self.canvas.hasFocus()
            sel_textitem = self.canvas.selected_text_items()
            n_sel_textitems = len(sel_textitem)
            editing_textitem = None
            if n_sel_textitems == 1 and sel_textitem[0].isEditing():
                editing_textitem = sel_textitem[0]
        
        project = self.imgtrans_proj
        page = project.current_img
        if save_proj and project.recorded_mask_missing and project.mask_array.any():
            create_error_dialog(
                FileNotFoundError(project.get_mask_path()),
                self.tr('本页原有的擦字蒙版缺失，局部修补不能代替它。本次未保存，请先撤销新增的修补。'),
            )
            return False
        staged = None
        try:
            if update_scene_text:
                self.st_manager.updateTextBlkList()
            if save_proj:
                if wait_for_write:
                    staged = project.save(keep_exist_as_backup=keep_exist_as_backup, defer=True)
                else:
                    project.save(keep_exist_as_backup=keep_exist_as_backup)
                    self._llm_context_dirty = False
                if not save_rst_only:
                    mask_path = self.imgtrans_proj.get_mask_path()
                    mask_array = self.imgtrans_proj.mask_array
                    if mask_array is not None and not project.recorded_mask_missing:
                        self.imsave_thread.saveImg(
                            mask_path, mask_array.copy(), save_params={'ext': pcfg.intermediate_imgsave_ext},
                            staged=staged,
                        )
                    inpainted_path = self.imgtrans_proj.get_inpainted_path()
                    if self.canvas.drawingLayer.drawed():
                        inpainted = self.canvas.base_pixmap.copy()
                        painter = QPainter(inpainted)
                        painter.drawPixmap(0, 0, self.canvas.drawingLayer.get_drawed_pixmap())
                        painter.end()
                    else:
                        inpainted = self.imgtrans_proj.inpainted_array
                    if inpainted is not None:
                        self.imsave_thread.saveImg(
                            inpainted_path, inpainted.copy(), save_params={'ext': pcfg.intermediate_imgsave_ext},
                            keep_alpha=project.current_has_alpha(), staged=staged,
                        )
        except Exception as error:
            # Never publish a new result for a rejected project snapshot.
            if wait_for_write or not save_result:
                create_error_dialog(error, self.tr('当前页未能保存，请检查工程文件和磁盘空间后重试。'))
            else:
                LOGGER.error('Failed to save project files: %s', error)
            return False

        if save_result:
            restore_textblock_mode = False
            if pcfg.imgtrans_textblock:
                restore_textblock_mode = True
                self.modeBar.textblockChecker.click()

            hide_tsc = False
            if self.st_manager.txtblkShapeControl.isVisible():
                hide_tsc = True
                self.st_manager.txtblkShapeControl.hide()

            try:
                os.makedirs(project.result_dir(), exist_ok=True)
                img = self.canvas.render_result_img()
                self.imsave_thread.saveImg(
                    project.get_result_path(page), img, page,
                    save_params={'ext': pcfg.imgsave_ext, 'quality': pcfg.imgsave_quality},
                    keep_alpha=project.current_has_alpha(), staged=staged,
                )
            except Exception as error:
                if wait_for_write and not shared.HEADLESS:
                    create_error_dialog(error, self.tr('成品图未能保存，请检查结果目录后重试。'))
                else:
                    LOGGER.error('Failed to render and save result image: %s', error)
                return False
            finally:
                if restore_interface:
                    if restore_textblock_mode:
                        self.modeBar.textblockChecker.click()
                    if hide_tsc:
                        self.st_manager.txtblkShapeControl.show()
                    if set_canvas_focus:
                        self.canvas.setFocus()
                    if n_sel_textitems > 0:
                        self.canvas.block_selection_signal = True
                        try:
                            for blk in sel_textitem:
                                blk.setSelected(True)
                            if editing_textitem is not None:
                                editing_textitem.startEdit()
                            self.st_manager.on_incanvas_selection_changed()
                        finally:
                            self.canvas.block_selection_signal = False

        if wait_for_write:
            # The modal progress loop can dispatch an inpaint completion.
            draw_step = self.canvas.draw_undo_stack.index()
            text_step = self.canvas.text_undo_stack.index()
            context_dirty = self._llm_context_dirty
            self._llm_context_dirty = False
            self._saving_page = True
            try:
                completed = self.imsave_thread.wait_for_saves(self.canvas.gv)
            finally:
                self._saving_page = False
            if project is not self.imgtrans_proj or page != project.current_img:
                return False
            background = {osp.splitext(path)[0] for path in (project.get_mask_path(), project.get_inpainted_path())}
            failed = self.imsave_thread.failed_paths
            if not save_result:
                # Before batch rendering, also check queued inputs from other pages.
                inputs = {project.mask_dir(), project.inpainted_dir()}
                background.update(path for path in failed if osp.dirname(path) in inputs)
            result_failed = save_result and osp.splitext(project.get_result_path(page))[0] in failed
            if not completed or background & failed or result_failed:
                self._llm_context_dirty |= context_dirty
                if background & failed or (not completed and not save_rst_only):
                    self.canvas.draw_undo_stack.resetClean()
                self.canvas.setProjSaveState(True)
                return False
            if (draw_step != self.canvas.draw_undo_stack.index()
                    or text_step != self.canvas.text_undo_stack.index() or self._llm_context_dirty):
                self._llm_context_dirty |= context_dirty
                self.canvas.setProjSaveState(True)
                return False
            if staged:
                try:
                    staged.publish()
                except OSError as error:
                    self._llm_context_dirty |= context_dirty
                    self.canvas.setProjSaveState(True)
                    create_error_dialog(error, self.tr('本页未能完整保存，请检查文件权限和磁盘空间后重试。'))
                    return False
                if save_result:
                    self.imsave_thread.img_writed.emit(page)
        self.canvas.setProjSaveState(False)
        self.canvas.update_saved_undostep()
        if save_result:
            self.page_saved.emit()
        return True

    def to_trans_config(self):
        self.show_module_param_dialog('translator', pcfg.module.translator)

    def to_inpaint_config(self):
        self.show_module_param_dialog('inpainter', pcfg.module.inpainter)

    def to_drawing_inpaint_config(self) -> None:
        self.show_module_param_dialog('inpainter', pcfg.drawpanel.inpainter)

    def to_ocr_config(self):
        self.show_module_param_dialog('ocr', pcfg.module.ocr)

    def to_detect_config(self):
        self.show_module_param_dialog('textdetector', pcfg.module.textdetector)

    def show_module_param_dialog(
        self,
        module_type: str,
        module_name: str,
    ) -> None:
        current = self.module_param_dialog
        if current is not None and current.isVisible():
            if (
                current.module_type == module_type
                and current.module_key == module_name
            ):
                current.raise_()
                current.activateWindow()
                return
            current.close()

        parent = self.sender()
        if not isinstance(parent, RunPipelineDialog):
            parent = self
        dialog = ModuleParamDialog(
            module_type,
            module_name,
            self.module_manager.moduleParams(module_type, module_name),
            self.module_manager.moduleRuntimeActionsEnabled(
                module_type,
                module_name,
            ),
            parent,
        )
        dialog.paramwidget_edited.connect(
            self.module_manager.onModuleParamEdited
        )
        dialog.finished.connect(self._clear_module_param_dialog)
        dialog.destroyed.connect(
            self._clear_destroyed_module_param_dialog
        )
        if isinstance(parent, RunPipelineDialog):
            parent.finished.connect(dialog.close)
        self.module_param_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _clear_module_param_dialog(self, _result=None) -> None:
        if self.sender() is self.module_param_dialog:
            self.module_param_dialog = None

    def _clear_destroyed_module_param_dialog(self, _dialog=None) -> None:
        current = self.module_param_dialog
        if current is None:
            return
        try:
            current.objectName()
        except RuntimeError:
            self.module_param_dialog = None

    def on_run_module_selected(
        self,
        module_type: str,
        module_name: str,
    ) -> None:
        setter = {
            'textdetector': self.module_manager.selectTextDetector,
            'ocr': self.module_manager.selectOCR,
            'translator': self.module_manager.selectTranslator,
            'inpainter': self.module_manager.selectInpainter,
        }[module_type]
        setter(module_name)
        dialog = self.sender()
        if module_type == 'translator' and isinstance(
            dialog,
            RunPipelineDialog,
        ):
            dialog.setTranslatorMetadata(
                self.module_manager.translator_metadata(module_name)
            )

    def on_textdet_changed(self):
        module = self.bottomBar.textdet_selector.selector.currentText()
        self.module_manager.selectTextDetector(module)

    def on_ocr_changed(self):
        module = self.bottomBar.ocr_selector.selector.currentText()
        self.module_manager.selectOCR(module)
        self.bottomBar.ocr_selector.updateButtonText()

    def on_trans_changed(self):
        module = self.bottomBar.trans_selector.selector.currentText()
        self.module_manager.selectTranslator(module)
        self.bottomBar.trans_selector.updateButtonText()

    def on_trans_src_changed(self, text: str = None):
        sender = self.sender()
        if text is None:
            text = sender.currentText()
        translator = self.module_manager.translator
        if translator is not None and translator.name == pcfg.module.translator:
            translator.set_source(text)
        pcfg.module.translate_source = text
        combobox = self.bottomBar.trans_selector.src_selector
        if sender != combobox:
            combobox.blockSignals(True)
            combobox.setCurrentText(text)
            combobox.blockSignals(False)

    def on_trans_tgt_changed(self, text: str = None):
        sender = self.sender()
        if text is None:
            text = sender.currentText()
        translator = self.module_manager.translator
        if translator is not None and translator.name == pcfg.module.translator:
            translator.set_target(text)
        pcfg.module.translate_target = text
        combobox = self.bottomBar.trans_selector.tgt_selector
        if sender != combobox:
            combobox.blockSignals(True)
            combobox.setCurrentText(text)
            combobox.blockSignals(False)

    def on_inpaint_changed(self):
        module = self.bottomBar.inpaint_selector.selector.currentText()
        self.module_manager.selectInpainter(module)
        self.bottomBar.inpaint_selector.updateButtonText()

    def translateBlkitemList(self, blkitem_list: List, mode: int) -> bool:

        tgt_img = self.imgtrans_proj.img_array
        if tgt_img is None:
            return False
        
        if len(blkitem_list) < 1:
            return False

        def resume_boxes() -> None:
            # Undo or deletion can replace items without switching pages. Read the
            # surviving boxes' current source edits only after the GPU is available.
            live = {id(item) for item in self.st_manager.textblk_item_list}
            if all(id(item) in live for item in blkitem_list):
                self.translateBlkitemList(blkitem_list, mode)

        if self.module_manager.defer_for_inpaint_helper(resume_boxes, same_page=True):
            return False
        
        run = SelectionRun.capture(self, blkitem_list, mode)
        self.module_manager.runBlktransPipeline(run)
        return True

    def on_imgtrans_pipeline_finished(self) -> None:
        self.backup_blkstyles.clear()
        self._run_imgtrans_wo_textstyle_update = False
        self._render_only = False
        self._render_global_format = None
        chapter = getattr(self, 'portable_chapter', None)
        if pcfg.module.empty_runcache and not shared.HEADLESS and not (chapter and chapter.translating):
            self.module_manager.unload_all_models()
        if shared.args.export_translation_txt:
            self.on_export_txt('translation')
        if shared.args.export_source_txt:
            self.on_export_txt('source')
        if shared.HEADLESS:
            if self.module_manager.imgtrans_thread.isStopRequested():
                LOGGER.error('Batch translation stopped; remaining directories were not processed.')
                self._finish_headless_saves()
                if os.environ.get('BT_STAGE_PAGES') and self.module_manager.imgtrans_thread.translate_thread.service_failed:
                    self.app.exit(TRANSLATION_BLOCKED_EXIT)
                else:
                    self.app.quit()
            else:
                self.run_next_dir()

    def postprocess_translations(self, blk_list: List[TextBlock]) -> None:
        if not is_cjk(pcfg.module.translate_target):
            for blk in blk_list:
                if blk.vertical:
                    blk.alignment = TextAlignment.Center
                blk.vertical = False

    def on_pagtrans_finished(self, page_index: int) -> None:
        def save_progress() -> bool:
            try:
                self.imgtrans_proj.save()
            except Exception as error:
                self.module_manager.imgtrans_thread.requestStop()
                self.canvas.setProjSaveState(True)
                create_error_dialog(error, self.tr('本页处理结果未能保存，已请求停止。'))
                return False
            self._llm_context_dirty = False
            return True

        enable_detect = pcfg.module.enable_detect and not self._render_only
        enable_ocr = pcfg.module.enable_ocr and not self._render_only
        enable_translate = pcfg.module.enable_translate and not self._render_only
        enable_inpaint = pcfg.module.enable_inpaint and not self._render_only
        # A failed request can reach this handler with old translations still in
        # the blocks. Check only the translation bit before fitting them: the
        # default progress check also requires every other enabled stage to finish.
        translation_failed = enable_translate and not self.imgtrans_proj.get_page_progress(
            self.imgtrans_proj.idx2pagename(page_index), RunStatus.FIN_TRANSLATE
        )
        blk_list = self.imgtrans_proj.get_blklist_byidx(page_index)
        if enable_translate and not (enable_detect or enable_ocr or enable_inpaint):
            if translation_failed:
                # Persist the invalidation, without restyling the old dialogue
                # or publishing a failed preview over the previous result.
                save_progress()
                return
            for blk in blk_list:
                blk.rich_text = ''
                blk.vertical = blk.src_is_vertical

        ffmt_list = None
        if len(self.backup_blkstyles) == self.imgtrans_proj.num_pages and len(self.backup_blkstyles[page_index]) == len(blk_list):
            ffmt_list: List[FontFormat] = self.backup_blkstyles[page_index]

        self.postprocess_translations(blk_list)
                
        gf = self._render_global_format
        if gf is None:
            gf = self.textPanel.formatpanel.global_format

        inpaint_only = enable_inpaint and not (
            enable_detect or enable_ocr or enable_translate
        )
        
        # The active canvas may still show the previous page. Keep the source
        # measurements until this page is loaded and common sizes are settled.
        light_sources = {}
        if not inpaint_only:
            for ii, blk in enumerate(blk_list):
                if self._run_imgtrans_wo_textstyle_update and ffmt_list is not None:
                    blk.fontformat.merge(ffmt_list[ii])
                else:
                    if blk.uses_stroke_mask:
                        # Scene replacement detaches the selected format and writes
                        # it back. Settle it before applying this panel's new style.
                        panel = self.textPanel.formatpanel
                        if panel.textblk_item is not None and panel.textblk_item.blk is blk:
                            vertical = blk.vertical
                            panel.cancel_text_transform_edits_for_scene_change()
                            blk.vertical = vertical
                    if (blk.det_model == 'koharu' and blk.label == 'text'
                            and not blk.uses_stroke_mask and not blk.keep_original
                            and pcfg.let_fntcolor_flag != 1 and min(blk.fg_colors) >= 205
                            and (pcfg.let_fntstroke_flag == 1 or pcfg.let_fnt_scolor_flag == 1)
                            and (not enable_detect or id(blk) not in self.module_manager.imgtrans_thread.kept_lines)):
                        light_sources[id(blk)] = (tuple(blk.xyxy), tuple(blk.bg_colors))
                    apply_pipeline_format(
                        blk, gf, enable_detect=enable_detect, enable_ocr=enable_ocr,
                        is_kept=lambda block: id(block) in self.module_manager.imgtrans_thread.kept_lines,
                    )

            if pcfg.auto_tate_chu_yoko.enabled and (
                enable_translate
                or (
                    self._render_only
                    and not self._run_imgtrans_wo_textstyle_update
                )
            ):
                apply_auto_tate_chu_yoko(
                    blk_list,
                    pcfg.auto_tate_chu_yoko,
                )

        self.st_manager.auto_textlayout_flag = (
            pcfg.let_autolayout_flag and not translation_failed and (
                enable_detect or enable_translate
                or (self._render_only and not self._run_imgtrans_wo_textstyle_update)
            )
        )
        # Render-only fitting must not rewrite ordinary blocks with legacy wrapping.
        self.st_manager.auto_textlayout_legacy = not self._render_only
        try:
            if page_index != self.pageList.currentIndex().row():
                self.pageList.setCurrentRow(page_index)
                if self.imgtrans_proj.current_img != self.imgtrans_proj.idx2pagename(page_index):
                    self.module_manager.imgtrans_thread.requestStop()
                    return
            else:
                try:
                    self.imgtrans_proj.set_current_img_byidx(page_index)
                except Exception as error:
                    self.module_manager.imgtrans_thread.requestStop()
                    create_error_dialog(error, self.tr('本页无法重新读取，已请求停止。'))
                    return
                # Drawing commands refer to the previous background and mask.
                self.canvas.clear_draw_stack()
                self.canvas.updateCanvas()
                self.st_manager.updateSceneTextitems()

            if not enable_detect and enable_translate and not translation_failed:
                for blkitem in self.st_manager.textblk_item_list:
                    if not blkitem.blk.translation.strip() or not blkitem.blk.get_text().strip():
                        continue
                    # Shrinking the measured frame would change the fitted flow.
                    if self.st_manager.auto_textlayout_flag and (blkitem.blk.det_model == 'koharu' or blkitem.blk.bubble_layout):
                        continue
                    blkitem.squeezeBoundingRect()
        finally:
            # Partial or stopped runs must not refit later manual page reloads.
            self.st_manager.auto_textlayout_flag = False

        if light_sources:
            for item in self.st_manager.textblk_item_list:
                source = light_sources.get(id(item.blk))
                if source is not None:
                    effects = light_ink_effects(item.blk, self.imgtrans_proj.img_array, *source)
                    if effects is not None:
                        item.set_text_effects(effects)

        self.llmContextEditor.refresh_context()

        # The queue can have an old preview at the result path. Publish the
        # new render and its completion bit together, or keep the old pair.
        if enable_inpaint and shared.HEADLESS and os.environ.get('BT_STAGE_PAGES'):
            page = self.imgtrans_proj.current_img
            self.imgtrans_proj.update_page_progress(page, RunStatus.FIN_INPAINT)
            rendered = self.saveCurrentPage(
                update_scene_text=False, save_rst_only=True, wait_for_write=True,
            )
            if not rendered:
                self.imgtrans_proj.clear_page_progress(page, RunStatus.FIN_INPAINT)
                # No manual edits exist in this worker. Leave the page pending
                # for the queue, without retrying it on the next page change.
                self._llm_context_dirty = False
                self.canvas.setProjSaveState(False)
                LOGGER.error('本页成品未能写入，保留未完成状态：%s', page)
                return
        else:
            if not save_progress():
                return
            rendered = self.saveCurrentPage(False, False)
        chapter = getattr(self, 'portable_chapter', None)
        portable_step = chapter and chapter.translating and rendered
        if portable_step and inpaint_only:
            chapter.rendered_pages.add(self.imgtrans_proj.current_img)

        # A translation or OCR-only rerun can change the warnings just as a
        # final render can. The editor reads this report when the stage ends.
        if (shared.HEADLESS and os.environ.get('BT_CHECK_LAYOUT') == '1') or portable_step:
            from .text_engine.local_review import record_layout_review
            try:
                record_layout_review(self.imgtrans_proj, self.st_manager.textblk_item_list)
            except (OSError, ValueError) as error:
                if not portable_step:
                    raise
                LOGGER.warning('Could not update the page review: %s', error)
                chapter.ui.notify(f'这一页已保存。排版复核没能更新（{error}）。')

    def on_savestate_changed(self, unsaved: bool) -> None:
        if not unsaved and self._llm_context_dirty:
            # Canvas stack state and direct context edits are independent dirty
            # sources; clearing one must not hide unsaved changes in the other.
            self.canvas.setProjSaveState(True)
            return
        save_state = self.tr('unsaved') if unsaved else self.tr('saved')
        self.titleBar.setTitleContent(save_state=save_state)

    def on_textstack_changed(self):
        if not self.page_changing:
            self.global_search_widget.set_document_edited()

    def fit_start_zoom(self) -> None:
        """Choose a shared starting zoom for the visible views on entry to the editor."""
        canvas = self.canvas
        if not canvas.gv.isVisible() or not self.imgtrans_proj.img_valid:
            return
        available = canvas.gv.viewport().size()
        if self.referencePane.isVisible():
            available = available.boundedTo(self.referencePane.view.viewport().size())
        height, width = self.imgtrans_proj.img_array.shape[:2]
        scale = start_scale(available, QSize(width, height))
        canvas.scaleImage(scale / canvas.scale_factor)

    def on_zoom_requested(self, scale: float) -> None:
        self.canvas.scaleImage(scale / self.canvas.scale_factor)

    def on_canvas_scale_changed(self) -> None:
        self.modeBar.show_zoom(self.canvas.scale_factor)

    def on_run_blktrans(self, mode: int):
        blkitem_list = self.canvas.selected_text_items()
        self.translateBlkitemList(blkitem_list, mode)

    def on_blktrans_finished(self, run: SelectionRun) -> None:
        if run.stop_event.is_set() or (not run.successful and run.blocks):
            return
        # Closing the modal progress window dismisses an existing tooltip.
        # Queue only the notice. The commit must finish before the window closes.
        current = run.is_current(self)
        if not current:
            message = self.tr('页面或文字框已变化，本次结果未应用。')
        elif run.skipped:
            numbers = '、'.join(str(i + 1) for i in run.skipped)
            message = self.tr('第 {} 框没有原文，已跳过并保留原样。').format(numbers)
        else:
            message = ''
        if not current or not run.successful:
            if message:
                QTimer.singleShot(0, partial(self.st_manager._format_notice, message))
            return

        items = [run.targets[i] for i in run.indices]
        pairs = [self.st_manager.pairwidget_list[item.idx] for item in items]
        drawn = [(item, item.absBoundingRect(qrect=True)) for item in items
                 if run.mode in (-1, 1, 2) and (item.idx in run.drawn or item.idx in run.styled_drawn)]
        command = RunBlkTransCommand(self.canvas, items, pairs, run.mode, run.blocks, run.history)
        if run.history is not None:
            command.refresh_context = self.llmContextEditor.refresh_context
        if drawn:
            from .text_engine.editing.selected_layout import selected_layout_command
            layout = selected_layout_command(self, drawn, run, command)
            command = CommandSequence((command, layout))
        if run.replacements:
            from .text_engine.editing.manager import ReplaceOriginalsCommand
            replace = ReplaceOriginalsCommand(self.st_manager, run.replacements)
            command = CommandSequence((command, replace))
        # A simultaneous kept-art replacement can reorder the scene. Hold
        # references before the command and check the resulting visible text.
        checks = [(run.targets[i], self.st_manager.textblk_item_list[j])
                  for i, peers in run.redraw_peers.items() for j in peers]
        self.canvas.push_text_command(command)
        if checks:
            from .selected_overlap import overlapping_translations
            numbers = overlapping_translations(checks)
            if numbers:
                notice = self.tr('新译文与第 {} 框的译文可能重叠，旧框已保留。请检查位置。').format(numbers)
                message = (message + '\n' + notice).strip()
        if message:
            QTimer.singleShot(0, partial(self.st_manager._format_notice, message))

    def apply_auto_tate_chu_yoko_to_project(self) -> None:
        if (
            self.imgtrans_proj.is_empty
            or self.auto_tate_chu_yoko_thread.isRunning()
        ):
            return

        # Keep pending scene edits private even on cancellation or zero matches.
        view = self.on_req_update_pagetext()
        self._tate_targets = {}
        if view is not self.imgtrans_proj:
            self._tate_targets = {id(item.blk): block for item, block in zip(
                self.st_manager.textblk_item_list, view.current_block_list())}
        self.auto_tate_chu_yoko_progress.zero_progress()
        if self.auto_tate_chu_yoko_thread.start_processing(view.pages, pcfg.auto_tate_chu_yoko):
            self.auto_tate_chu_yoko_progress.show_fitted()
        else:
            self._tate_targets.clear()

    def on_auto_tate_chu_yoko_processing_finished(
        self,
        changed_count: int,
        changed_blocks: Tuple[TextBlock, ...],
    ) -> None:
        self.auto_tate_chu_yoko_progress.hide()
        targets, self._tate_targets = self._tate_targets, {}
        if not changed_count:
            return

        changed_ids = {id(block) for block in changed_blocks}
        for item in self.st_manager.textblk_item_list:
            block = targets.get(id(item.blk), item.blk)
            if id(block) not in changed_ids:
                continue
            if block is not item.blk:
                if item.toPlainText() != block.translation:
                    continue
                item.blk.rich_text = block.rich_text
            item.load_rich_text_html(block.rich_text)
            # Loading HTML resets the canvas document's undo stack. A stale
            # sidebar undo would leave the two editors at different offsets.
            edit = self.st_manager.pairwidget_list[item.idx].e_trans
            edit.document().clearUndoRedoStacks()
        # A change on any page invalidates the previous saved position.
        self.canvas.text_undo_stack.resetClean()
        self.canvas.setProjSaveState(True)

    def on_imgtrans_progressbox_showed(self):
        # Handles both the preparation dialog and the RUN progress dialog.
        msgbox = self.sender()
        if msgbox is None or not hasattr(msgbox, 'size'):
            msgbox = self.module_manager.progress_msgbox
        if hasattr(msgbox, 'fit_to_content'):
            msgbox.fit_to_content()
        msg_size = msgbox.size()
        size = self.size()
        p = self.mapToGlobal(QPoint(size.width() - msg_size.width(),
                                    size.height() - msg_size.height()))
        msgbox.move(p)

    def on_display_lang_changed(self, lang: str):
        if lang != pcfg.display_lang:
            pcfg.display_lang = lang
            self.set_display_lang(lang)
    
    def run_imgtrans(self) -> None:
        chapter = getattr(self, 'portable_chapter', None)
        if chapter is not None:
            chapter.run_mode()
            return
        dialog = RunPipelineDialog(
            self,
            project=self.imgtrans_proj,
            translator_metadata=self.module_manager.translator_metadata(),
        )
        dialog.translate_source_changed.connect(self.on_trans_src_changed)
        dialog.translate_target_changed.connect(self.on_trans_tgt_changed)
        dialog.module_selected.connect(self.on_run_module_selected)
        dialog.module_config_requested.connect(self.show_module_param_dialog)
        self.module_manager.module_selection_changed.connect(
            dialog.setModuleSelection
        )
        try:
            result = dialog.exec_()
            # Asked before a run changes anything: it clears page progress and, with
            # detection on, the pages' text blocks before it asks for its modules.
            # Rendering loads no model and stays available.
            if (result in (RunPipelineDialog.CONTINUE, RunPipelineDialog.RUN)
                    and self.module_manager.model_load_refused()):
                return
            if result == RunPipelineDialog.RENDER:
                self._run_imgtrans_wo_textstyle_update = (
                    dialog.render_without_text_style_update.isChecked()
                )
                self.on_run_imgtrans(render_only=True)
                return
            if result not in (RunPipelineDialog.RUN, RunPipelineDialog.CONTINUE):
                return
            options = ({'continue_mode': True} if result == RunPipelineDialog.CONTINUE
                       else {'pages_to_process': dialog.selected_pages()})

            def start() -> None:
                self._run_imgtrans_wo_textstyle_update = False
                self.on_run_imgtrans(**options)

            if (not pcfg.module.all_stages_disabled()
                    and self.module_manager.defer_for_inpaint_helper(start, same_page=True)):
                return
            start()
        finally:
            dialog.deleteLater()

    def _save_before_render(self) -> bool:
        self.st_manager.formatpanel.resolve_text_transform_edits_for_save()
        project = self.imgtrans_proj
        if not project.img_valid:
            return self.imsave_thread.wait_for_saves(self)
        current_paths = {
            osp.splitext(project.get_mask_path())[0],
            osp.splitext(project.get_inpainted_path())[0],
        }
        retry_background = bool(current_paths & self.imsave_thread.failed_paths)
        return self.saveCurrentPage(
            save_proj=self.canvas.projstate_unsaved or retry_background,
            save_rst_only=not (self.canvas.draw_change_unsaved() or retry_background),
            save_result=False, wait_for_write=True,
        )

    def on_run_imgtrans(
        self,
        continue_mode: bool = False,
        render_only: bool = False,
        pages_to_process: Optional[List[str]] = None,
    ) -> None:
        self.backup_blkstyles.clear()
        self._render_only = render_only
        self._render_global_format = (
            self.textPanel.formatpanel.global_format.deepcopy()
            if render_only
            else None
        )

        if self.modeBar.textblockChecker.isChecked():
            self.modeBar.textblockChecker.click()
        enable_detect = pcfg.module.enable_detect and not render_only
        enable_ocr = pcfg.module.enable_ocr and not render_only
        enable_translate = pcfg.module.enable_translate and not render_only
        enable_inpaint = pcfg.module.enable_inpaint and not render_only
        all_disabled = not (
            enable_detect or enable_ocr or enable_translate or enable_inpaint
        )
        
        all_page_names = list(self.imgtrans_proj.pages)
        # Continue always scans the whole project; the dialog range applies only
        # to a fresh run.
        has_explicit_range = pages_to_process is not None and not continue_mode
        requested_pages = (
            all_page_names
            if not has_explicit_range
            else [
                page
                for page in pages_to_process
                if page in self.imgtrans_proj.pages
            ]
        )
        if has_explicit_range and not requested_pages and not render_only:
            return

        pipeline_pages = None
        if continue_mode:
            pipeline_pages = [
                page_name
                for page_name in requested_pages
                if not self.imgtrans_proj.get_page_progress(page_name)
            ]
            if not pipeline_pages:
                return
            requested_pages = pipeline_pages
        elif not render_only:
            progress_mask = (
                RunStatus.FIN_ALL
                if enable_detect
                else pcfg.module.finish_code
            )
            chapter = getattr(self, 'portable_chapter', None)
            if os.environ.get('BT_STAGE_PAGES') or (chapter and chapter.translating):
                if enable_ocr:
                    progress_mask |= RunStatus.FIN_TRANSLATE | RunStatus.FIN_INPAINT
                elif enable_translate:
                    progress_mask |= RunStatus.FIN_INPAINT
            # A missing mask or repair can become present before the worker
            # reports completion. Do not let it revive a stale on-disk flag.
            queued = shared.HEADLESS and os.environ.get('BT_STAGE_PAGES')
            if (queued or (chapter and chapter.translating)) and (enable_detect or enable_inpaint):
                try:
                    self.imgtrans_proj.invalidate_file_stage(requested_pages, progress_mask)
                except Exception as error:
                    if not queued:
                        raise  # The editor's run_step handles errors before entering its wait loop.
                    LOGGER.error('无法保存本次任务的页面进度，已停止：%s', error)
                    QTimer.singleShot(0, lambda: self.app.exit(1))
                    return
            else:
                for page_name in requested_pages:
                    self.imgtrans_proj.clear_page_progress(page_name, progress_mask)
            if has_explicit_range:
                pipeline_pages = requested_pages

        if enable_detect:
            for page in requested_pages:
                if not pcfg.module.keep_exist_textlines and not continue_mode:
                    self.imgtrans_proj.pages[page].clear()
        elif enable_translate and not (enable_ocr or enable_inpaint):
            # Preserve the old rich text and direction until the new translation
            # succeeds. Only the editor has unsaved scene edits to collect.
            if not _queued_translation_only():
                self.st_manager.updateTextBlkList()
        else:
            if all_disabled:
                if not self._save_before_render():
                    self._render_only = False
                    self._render_global_format = None
                    return
            else:
                self.st_manager.updateTextBlkList()
            for page_name in requested_pages:
                blklist = self.imgtrans_proj.pages[page_name]
                ffmt_list = []
                self.backup_blkstyles.append(ffmt_list)
                for textblk in blklist:
                    ffmt_list.append(textblk.fontformat.deepcopy())
                    if enable_ocr:
                        # Keep colors: detection measured them, and OCR modules
                        # that measure colors replace them.
                        textblk.text = []
                    if enable_translate or (all_disabled and not self._run_imgtrans_wo_textstyle_update) or enable_ocr:
                        textblk.rich_text = ''
                    textblk.vertical = textblk.src_is_vertical

        self.module_manager.runImgtransPipeline(
            pipeline_pages,
            render_only=render_only,
        )

    def on_transpanel_changed(self) -> None:
        self.canvas.editor_index = self.rightComicTransStackPanel.currentIndex()
        if not self.canvas.textEditMode() and self.canvas.search_widget.isVisible():
            self.canvas.search_widget.hide()
        if not self.canvas.textEditMode():
            self.canvas.alpha_mask_edit_session.deactivate()
        self.canvas.updateLayers()

    def import_tstyles(self):
        ddir = osp.dirname(pcfg.text_styles_path)
        p = QFileDialog.getOpenFileName(self, self.tr("Import Text Styles"), ddir, None, "(.json)")
        if not isinstance(p, str):
            p = p[0]
        if p == '':
            return
        try:
            load_textstyle_from(p, raise_exception=True)
            save_config()
            self.textPanel.formatpanel.textstyle_panel.setStyles(text_styles)
        except Exception as e:
            create_error_dialog(e, self.tr(f'Failed to load from {p}'))

    def export_tstyles(self):
        ddir = osp.dirname(pcfg.text_styles_path)
        savep = QFileDialog.getSaveFileName(self, self.tr("Save Text Styles"), ddir, None, "(.json)")
        if not isinstance(savep, str):
            savep = savep[0]
        if savep == '':
            return
        suffix = Path(savep).suffix
        if suffix != '.json':
            if suffix == '':
                savep = savep + '.json'
            else:
                savep = savep.replace(suffix, '.json')
        oldp = pcfg.text_styles_path
        try:
            pcfg.text_styles_path = savep
            save_text_styles(raise_exception=True)
            save_config()
        except Exception as e:
            create_error_dialog(e, self.tr(f'Failed save to {savep}'))
            pcfg.text_styles_path = oldp

    def fold_textarea(self, fold: bool):
        pcfg.fold_textarea = fold
        self.textPanel.textEditList.setFoldTextarea(fold)

    def show_source_text(self, show: bool):
        pcfg.show_source_text = show
        self.textPanel.textEditList.setSourceVisible(show)

    def show_trans_text(self, show: bool):
        pcfg.show_trans_text = show
        self.textPanel.textEditList.setTransVisible(show)

    def on_export_doc(self) -> None:
        self.export_doc_thread.exportAsDoc(self.on_req_update_pagetext(detached=True))

    def on_import_doc(self):
        self.import_doc_thread.importDoc(self.imgtrans_proj)

    def on_export_txt(self, dump_target: str, suffix: str = '.txt') -> None:
        try:
            project = self.imgtrans_proj if shared.HEADLESS else self.on_req_update_pagetext()
            project.dump_txt(dump_target=dump_target, suffix=suffix, portable=is_portable())
            create_info_dialog(self.tr('Text file exported to ') + self.imgtrans_proj.dump_txt_path(dump_target, suffix))
        except Exception as e:
            create_error_dialog(e, self.tr('Failed to export as TEXT file'))

    def on_import_trans_txt(self) -> None:
        try:
            selected_file = ''
            dialog = QFileDialog()
            selected_file = str(dialog.getOpenFileUrl(self.parent(), self.tr('Import *.md/*.txt'), filter="*.txt *.md *.TXT *.MD")[0].toLocalFile())
            if not osp.exists(selected_file):
                return

            if is_portable():
                from .portable_text_io import import_translations
                import_translations(self, selected_file, pcfg.module.translate_target)
                return

            all_matched, match_rst = self.imgtrans_proj.load_translation_from_txt(
                selected_file,
                target_language=pcfg.module.translate_target,
            )
            matched_pages = match_rst['matched_pages']

            if self.imgtrans_proj.current_img in matched_pages:
                self.canvas.clear_undostack(update_saved_step=True)
                self.st_manager.updateSceneTextitems()

            if all_matched:
                msg = self.tr('Translation imported and matched successfully.')
            else:
                msg = self.tr('Imported txt file not fully matched with current project, please make sure source txt file structured like results from \"export TXT/markdown\"')
                if len(match_rst['missing_pages']) > 0:
                    msg += '\n' + self.tr('Missing pages: ') + '\n'
                    msg += '\n'.join(match_rst['missing_pages'])
                if len(match_rst['unexpected_pages']) > 0:
                    msg += '\n' + self.tr('Unexpected pages: ') + '\n'
                    msg += '\n'.join(match_rst['unexpected_pages'])
                if len(match_rst['unmatched_pages']) > 0:
                    msg += '\n' + self.tr('Unmatched pages: ') + '\n'
                    msg += '\n'.join(match_rst['unmatched_pages'])
                msg = msg.strip()

            for pagename in matched_pages:
                for blk in self.imgtrans_proj.pages[pagename]:
                    blk.translation = self.mtSubWidget.sub_text(blk.translation)
            
            create_info_dialog(msg)

        except Exception as e:
            create_error_dialog(e, self.tr('Failed to import translation from ') + selected_file)

    def on_reveal_file(self):
        current_img_path = self.imgtrans_proj.current_img_path()
        if sys.platform == 'win32':
            # qprocess seems to fuck up with "\""
            p = "\""+str(Path(current_img_path))+"\""
            subprocess.Popen("explorer.exe /select,"+p, shell=True)
        elif sys.platform == 'darwin':
            p = "\""+current_img_path+"\""
            subprocess.Popen("open -R "+p, shell=True)

    def on_set_gsearch_widget(self) -> None:
        setup = self.leftBar.globalSearchChecker.isChecked()
        if setup:
            self.leftBar.showPageListLabel.setChecked(False)
            self._set_left_panel_content(self.global_search_widget)
        else:
            self._set_left_panel_content(None)

    def on_fin_export_doc(self):
        msg = QMessageBox()
        msg.setText(self.tr('Export to ') + self.imgtrans_proj.doc_path())
        msg.exec_()

    def on_fin_import_doc(self):
        self.st_manager.updateSceneTextitems()

    def on_global_replace_finished(self):
        rt = self.global_search_widget.replace_thread
        self.canvas.push_text_command(
            GlobalRepalceAllCommand(rt.sceneitem_list, rt.background_list, rt.target_text, self.imgtrans_proj)
        )
        rt.sceneitem_list = None
        rt.background_list = None

    def on_darkmode_triggered(self):
        pcfg.darkmode = self.titleBar.darkModeAction.isChecked()
        self.resetStyleSheet()
        self.save_config()

    def on_copy_src(self):
        blks = self.canvas.selected_text_items()
        if len(blks) == 0:
            return

        try:
            if self.module_manager.translator is not None and hasattr(self.module_manager.translator, 'build_copy_prompt'):
                src_list = [self.st_manager.pairwidget_list[blk.idx].e_source.toPlainText() for blk in blks]
                translator = self.module_manager.translator
                if translator.name == 'LLMTranslator':
                    src_txt = translator.build_copy_prompt(src_list, project=self.imgtrans_proj)
                else:
                    src_txt = translator.build_copy_prompt(src_list)
            else:
                src_list = [self.st_manager.pairwidget_list[blk.idx].e_source.toPlainText().strip().replace('\n', ' ') for blk in blks]
                src_txt = '\n'.join(src_list)
        except Exception as e:
            create_error_dialog(
                e,
                self.tr('Failed to copy source text'),
            )
            return

        self.st_manager.app_clipborad.setText(src_txt, QClipboard.Mode.Clipboard)

    def on_paste_src(self):
        blks = self.canvas.selected_text_items()
        if len(blks) == 0:
            return

        src_widget_list = [self.st_manager.pairwidget_list[blk.idx].e_source for blk in blks]
        text_list = self.st_manager.app_clipborad.text().split('\n')
        
        n_paragraph = min(len(src_widget_list), len(text_list))
        if n_paragraph < 1:
            return
        
        src_widget_list = src_widget_list[:n_paragraph]
        text_list = text_list[:n_paragraph]

        self.canvas.push_undo_command(PasteSrcItemsCommand(src_widget_list, text_list))
    
    def run_batch(self, exec_dirs: Union[List, str], **kwargs):
        if not isinstance(exec_dirs, List):
            exec_dirs = [exec_dirs] if osp.isdir(exec_dirs) else exec_dirs.split(',')
        valid_dirs = []
        for d in exec_dirs:
            if osp.exists(d):
                valid_dirs.append(d)
            else:
                LOGGER.warning(f'target directory {d} does not exist.')
        self.exec_dirs = valid_dirs
        stop_file = os.environ.get('BT_STAGE_STOP')
        if stop_file and self._stage_stop_timer is None:
            self._stage_stop_file = stop_file
            self._stage_idle.connect(self._quit_paused_stage, Qt.ConnectionType.QueuedConnection)
            self._stage_stop_timer = QTimer(self)
            self._stage_stop_timer.timeout.connect(self._poll_stage_stop)
            self._stage_stop_timer.start(250)
        self.run_next_dir()

    def _poll_stage_stop(self) -> None:
        """Stop a queued stage at its next stop check once the chapter queue asks it to pause.

        Local models check between pages, so their page in progress is finished
        and saved. A job that starts after the request gets a fresh stop event,
        so the request is repeated until the process exits.
        """
        if not osp.exists(self._stage_stop_file):
            return
        if not self._stage_stop_seen:
            self._stage_stop_seen = True
            LOGGER.info('Pause requested by the chapter queue; stopping at the next stop check.')
        self.module_manager.imgtrans_thread.requestStop()
        if self._stage_is_idle():
            self._stage_idle.emit()

    def _stage_is_idle(self) -> bool:
        manager = self.module_manager
        return not (manager.imgtrans_thread.isRunning() or manager._module_preparation_running())

    def _quit_paused_stage(self) -> None:
        """Exit a paused stage that has nothing running and nobody left to report its end.

        A pause that arrives after the pipeline's last stop check finds no
        worker to report the stop, and the normal completion is skipped once a
        stop was requested: the process would sit idle until the queue killed it.
        """
        if not self._stage_is_idle():
            return
        self._stage_stop_timer.stop()
        LOGGER.info('The paused stage has nothing left running; exiting.')
        self._finish_headless_saves()
        self.app.quit()

    def _finish_headless_saves(self) -> None:
        """Write every queued image before a headless run exits or waits for its next folder.

        An image queued while the writer thread was exiting has no thread left
        to write it. wait_for_saves restarts the writer for it; waiting for the
        thread alone would leave that image, usually the last page's, unwritten.
        """
        self.imsave_thread.wait_for_saves(None)
        failed = sorted(self.imsave_thread.failed_paths)
        if failed:
            LOGGER.error('Images that could not be written (paths without extension): %s', ', '.join(failed))

    def run_next_dir(self):
        if len(self.exec_dirs) == 0:
            self._finish_headless_saves()
            LOGGER.info(f'finished translating all dirs, please enter next dirs to translate (separated by comma). enter "exit" to quit app.')
            new_exec_dirs = input()
            if new_exec_dirs.strip().lower() == 'exit':
                LOGGER.info(f'exiting app...')
                # A render-only or empty stage can finish during construction.
                # Qt ignores quit() before the application event loop starts.
                QTimer.singleShot(0, self.app.quit)
                return
            self.run_batch(new_exec_dirs)
            return
        d = self.exec_dirs.pop(0)
        
        LOGGER.info(f'translating {d} ...')
        if not self.openDir(d):
            self._finish_headless_saves()
            # First folder can fail before QApplication.exec() has started.
            QTimer.singleShot(0, lambda: self.app.exit(1))
            return
        shared.pbar = {}
        npages = len(self.imgtrans_proj.pages)
        if npages > 0:
            if pcfg.module.enable_detect:
                shared.pbar['detect'] = tqdm(range(npages), desc="Text Detection")
            if pcfg.module.enable_ocr:
                shared.pbar['ocr'] = tqdm(range(npages), desc="OCR")
            if pcfg.module.enable_translate:
                shared.pbar['translate'] = tqdm(range(npages), desc="Translation")
            if pcfg.module.enable_inpaint:
                shared.pbar['inpaint'] = tqdm(range(npages), desc="Inpaint")
        stage_pages = os.environ.get('BT_STAGE_PAGES')
        if stage_pages:
            import json
            requested = set(json.loads(Path(stage_pages).read_text(encoding='utf-8')))
            missing = [p for p in self.imgtrans_proj.pages if p in requested]
            if not missing:
                self.run_next_dir()
                return
            self.on_run_imgtrans(pages_to_process=missing)
        else:
            self.on_run_imgtrans()

    def on_create_errdialog(self, error_msg: str, detail_traceback: str = '', exception_type: str = ''):
        try:
            if exception_type != '':
                shared.showed_exception.add(exception_type)
            err = QMessageBox()
            err.setText(error_msg)
            err.setDetailedText(detail_traceback)
            err.exec()
            if exception_type != '':
                shared.showed_exception.remove(exception_type)
        except:
            if exception_type in shared.showed_exception:
                shared.showed_exception.remove(exception_type)
            LOGGER.error('Failed to create error dialog')
            LOGGER.error(traceback.format_exc())

    def on_create_infodialog(self, info_dict: dict):
        QMessageBox.StandardButton.NoButton
        dialog = MessageBox(**info_dict)
        dialog.show()   # exec_ will block main thread

    def setupRegisterWidget(self) -> None:
        # The portable editor exposes size adjustments only. Keep its old presets
        # on disk, but don't let a bare digit apply a hidden whole-text style.
        if self.portable_chapter is not None:
            self.canvas.text_style_shortcuts_enabled = False
            for action in self.titleBar.textStyleActions:
                self.titleBar.viewMenu.removeAction(action)
            collapse = self.titleBar.viewMenu.addAction(self.titleBar.tr('收起辅助面板'))
            collapse.setToolTip(self.titleBar.tr('收起页面摘要、记忆、进阶字体格式和文本变形，保留描边等文字特效'))
            collapse.triggered.connect(MainWindow.collapse_auxiliary_panels)
        self.titleBar.viewMenu.addSeparator()
        for cfg_name in shared.config_name_to_view_widget:
            d = shared.config_name_to_view_widget[cfg_name]
            widget: ViewWidget = d['widget']
            if self.portable_chapter is not None and cfg_name == 'show_text_style_preset':
                widget.hide()
                continue
            action = QAction(widget.action_name, self.titleBar)
            action.setCheckable(True)
            visible = getattr(pcfg, cfg_name)
            action.setChecked(visible)
            action.triggered.connect(self.action_set_view_visible)
            self.titleBar.viewMenu.addAction(action)
            d['action'] = action
            shared.action_to_view_config_name[action] = cfg_name
            widget.set_expend_area(expend=getattr(pcfg, widget.config_expand_name), set_config=False)
            widget.view_hide_btn_clicked.connect(self.on_hide_view_widget)
            widget.setVisible(visible)
        self._sync_llm_context_editor_visibility()

    @staticmethod
    def collapse_auxiliary_panels() -> None:
        """Fold secondary panels with their own controls, keeping visible titles and content."""
        for name in ('show_llm_page_summary', 'show_llm_compact_memory',
                     'text_advanced_format_panel', 'text_transform_panel'):
            entry = shared.config_name_to_view_widget.get(name)
            if entry and getattr(pcfg, name) and entry['widget'].title_label.expanded:
                entry['widget'].set_expend_area(False)

    def register_view_widget(self, widget: ViewWidget):
        assert widget.config_name not in shared.config_name_to_view_widget
        d = {'widget': widget}
        shared.config_name_to_view_widget[widget.config_name] = d

    def action_set_view_visible(self):
        action: QAction = self.sender()
        show = action.isChecked()
        cfg_name = shared.action_to_view_config_name[action]
        widget: ViewWidget = shared.config_name_to_view_widget[cfg_name]['widget']
        widget.setVisible(show)
        setattr(pcfg, cfg_name, show)
        self._sync_llm_context_editor_visibility()

    def on_hide_view_widget(self, cfg_name: str):
        d = shared.config_name_to_view_widget[cfg_name]
        widget: ViewWidget = d['widget']
        widget.setVisible(False)
        action: QAction = d['action']
        action.setChecked(False)
        setattr(pcfg, cfg_name, False)
        self._sync_llm_context_editor_visibility()
