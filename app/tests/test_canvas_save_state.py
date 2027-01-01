import gc
import json
import os
import tempfile
import threading
import unittest
import weakref
from itertools import product
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtCore import QCoreApplication, QEvent, QMimeData, QPoint, QPointF, QRectF, Qt, QTimer
from qtpy.QtGui import QCloseEvent, QColor, QDragEnterEvent, QDropEvent, QImage, QMouseEvent, QTextCharFormat, QTextCursor
from qtpy.QtTest import QSignalSpy, QTest
from qtpy.QtWidgets import QApplication, QHBoxLayout, QListWidget, QMessageBox, QStackedWidget, QTextEdit, QWidget

from tests._qt_fonts import CJK_FONT, ensure_test_fonts

from ballontranslator.modules.exceptions import PageTranslationError
from ballontranslator.ui import shared_widget as SW
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawing_commands import InpaintUndoCommand, RunBlkTransCommand, StrokeItemUndoCommand
from ballontranslator.ui.custom_widget import ImgtransProgressMessageBox, ProgressMessageBox
from ballontranslator.ui.io_thread import ImgSaveThread
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.mainwindowbars import CanvasModeBar
from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.ui.module_manager import ImgtransThread, ModuleManager, TranslateThread
from ballontranslator.ui.text_engine.editing.manager import (
    SceneTextManager, SceneTextReplacementReason, TextPanel,
)
from ballontranslator.ui.text_engine.editing.widgets import SourceTextEdit
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.ui.text_engine.annotations import (
    apply_ruby, apply_text_combine_upright, ruby_containers,
    text_combine_upright_ranges,
)
from ballontranslator.ui.text_engine.transforms import grid_control
from ballontranslator.ui.text_engine.transforms.controls import TransformParameterPanel
from ballontranslator.utils import config as C, shared
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.io_utils import imread, imwrite
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.utils.bubble_shape import BubbleShape


class CanvasSaveStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = ensure_test_fonts()

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        for name in ('01.png', '02.png'):
            Image.new('RGB', (400, 200), 'white').save(
                os.path.join(self.directory.name, name)
            )
        self.project = ProjImgTrans(self.directory.name)
        self.project.set_current_img('01.png')
        self.host = QWidget()
        # MainWindow's signal for saved pages, which the methods bound to this host emit.
        self.host.page_saved = Mock()
        self.canvas = Canvas(self.host)
        self.canvas.editor_index = 1
        self.canvas.imgtrans_proj = self.project
        canvas_patch = patch.object(SW, 'canvas', self.canvas)
        canvas_patch.start()
        self.addCleanup(canvas_patch.stop)
        self.addCleanup(setattr, C, 'active_format', C.active_format)
        with patch.object(shared, 'register_view_widget', create=True):
            self.panel = TextPanel(self.app, self.host)
        self.panel.formatpanel.global_format = FontFormat()
        self.manager = SceneTextManager(
            self.app, self.host, self.canvas, self.panel, parent=self.host,
        )
        block = TextBlock(
            [0, 0, 300, 120], _bounding_rect=[0, 0, 300, 120],
            translation='Hello\nworld', text=['source'],
            fontformat=FontFormat(font_family=CJK_FONT, font_size=24),
        )
        self.project.pages['01.png'] = [block]
        self.item = self.manager.addTextBlock(block)
        self.item.setSelected(True)
        self.manager._update_selection_panels([self.item])
        layout = QHBoxLayout(self.host)
        layout.addWidget(self.canvas.gv)
        layout.addWidget(self.panel)
        self.host.show()
        self.host.activateWindow()
        self.app.processEvents()
        self.host.canvas = self.canvas
        self.host.opening_dir = False
        self.host._saving_page = False
        self.host._llm_context_dirty = False
        # Exercise the actual page-change dirty check; isolate image rendering.
        self.host.saveCurrentPage = Mock(side_effect=self._save_page)
        self._save_page()

    def tearDown(self) -> None:
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.clearSceneTextitems()
        self.host.close()
        self.host.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def test_alignment_controls_switch_mode_and_follow_undo_and_save(self) -> None:
        panel = self.panel.formatpanel
        group = panel.alignBtnGroup
        self.assertTrue(group.alignLeftChecker.isVisible())
        self.assertFalse(group.alignTopChecker.isVisible())
        group.alignRightChecker.click()
        panel.verticalChecker.click()
        self.assertTrue(self.item.fontformat.vertical)
        self.assertTrue(group.alignTopChecker.isVisible())
        self.assertTrue(group.alignTopChecker.isChecked())
        self.assertFalse(group.alignRightChecker.isVisible())
        commands = self.canvas.text_undo_stack.count()
        document_steps = self.item.document().availableUndoSteps()
        group.alignBottomChecker.click()
        self.assertEqual(self.item.fontformat.vertical_alignment, 2)
        self.assertEqual(self.item.fontformat.alignment, 2)
        self.assertEqual(self.canvas.text_undo_stack.count(), commands + 1)
        self.assertEqual(self.item.document().availableUndoSteps(), document_steps)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.fontformat.vertical_alignment, 0)
        self.assertTrue(group.alignTopChecker.isChecked())
        self.canvas.redo_textedit()
        self.assertTrue(group.alignBottomChecker.isChecked())
        panel.verticalChecker.click()
        self.assertTrue(group.alignRightChecker.isVisible())
        self.assertTrue(group.alignRightChecker.isChecked())
        self.assertFalse(group.alignBottomChecker.isVisible())
        self.canvas.undo_textedit()
        self.assertTrue(panel.verticalChecker.isChecked())
        self.assertTrue(group.alignBottomChecker.isVisible())
        self._save_page()
        loaded = ProjImgTrans(self.directory.name).pages['01.png'][0]
        self.assertTrue(loaded.vertical)
        self.assertEqual(loaded.fontformat.vertical_alignment, 2)
        self.assertEqual(loaded.alignment, 2)
        self.assertEqual(loaded.translation, 'Hello\nworld')

    def test_alignment_controls_switch_global_defaults_without_selection(self) -> None:
        self.item.setSelected(False)
        self.manager._update_selection_panels([])
        panel = self.panel.formatpanel
        self.assertTrue(panel.global_mode())
        panel.verticalChecker.click()
        panel.alignBtnGroup.alignMiddleChecker.click()
        self.assertTrue(panel.global_format.vertical)
        self.assertEqual(panel.global_format.vertical_alignment, 1)
        self.assertFalse(self.item.fontformat.vertical)
        panel.verticalChecker.click()
        self.assertTrue(panel.alignBtnGroup.alignLeftChecker.isVisible())
        panel.verticalChecker.click()
        self.assertTrue(panel.alignBtnGroup.alignMiddleChecker.isChecked())

    def _save_page(
        self, update_scene_text: bool = True, save_proj: bool = True, **kwargs,
    ) -> None:
        if update_scene_text:
            self.manager.updateTextBlkList()
        if save_proj:
            self.project.save()
        self.canvas.update_saved_undostep()
        self.canvas.setProjSaveState(False)

    def _revisit_page(self) -> None:
        MainWindow.conditional_save(self.host)
        self.host.saveCurrentPage.assert_called_once()
        self.manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
        self.project.set_current_img('02.png')
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.populateSceneTextitems()
        self.manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
        self.project.set_current_img('01.png')
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.populateSceneTextitems()
        self.item = self.manager.textblk_item_list[0]

    def _edit(self, source: bool = False) -> SourceTextEdit:
        pair = self.manager.pairwidget_list[0]
        edit = pair.e_source if source else pair.e_trans
        edit.setFocus()
        self.app.processEvents()
        return edit

    def _add_transform(self, kind: str) -> TransformParameterPanel:
        self.panel.formatpanel.text_transform_session.add_transform(kind)
        panel = self.panel.formatpanel.texttransform_panel
        panel.set_expend_area(True, set_config=False)
        self.host.resize(1200, 900)
        self.app.processEvents()
        return panel.transform_panels[0]

    def _drag_canvas(self, start: QPoint, end: QPoint) -> None:
        viewport = self.canvas.gv.viewport()
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, start)
        # Qt 5's offscreen QTest move can omit the held mouse button.
        move = QMouseEvent(QEvent.Type.MouseMove, QPointF(end), QPointF(viewport.mapToGlobal(end)),
                           Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(viewport, move)
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier, end)
        self.app.processEvents()

    def test_koharu_auto_layout_is_one_undoable_canvas_action(self) -> None:
        self.item.blk.det_model = 'koharu'
        self.item.blk.bubble_shape = BubbleShape((0, 0, 300, 120), (
            (0, 0, 0, 0, 0, 0), (1, 0, 1, 0, 1, 0),
            (1, 1, 1, 1, 1, 1), (0, 1, 0, 1, 0, 1),
        ))
        self.item.set_bubble_shape(self.item.blk.bubble_shape, True, self.item.absBoundingRect(qrect=True))
        self.item.setVertical(True)
        old_html = self.item.toHtml()
        old_rect = self.item.absBoundingRect(qrect=True)
        count = self.canvas.text_undo_stack.count()
        with patch.object(C.pcfg, 'let_fntsize_flag', 0):
            self.manager.onAutoLayoutTextblks()
        self.app.processEvents()
        self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
        self.assertTrue(self.item.blk.bubble_layout)
        self.assertEqual(self.manager.pairwidget_list[0].e_trans.toPlainText(), 'Hello\nworld')
        self.canvas.text_undo_stack.undo()
        self.assertEqual(self.item.toHtml(), old_html)
        self.assertEqual(self.item.absBoundingRect(qrect=True), old_rect)
        self.assertTrue(self.item.blk.bubble_layout)
        self.canvas.text_undo_stack.redo()
        self.assertTrue(self.item.blk.bubble_layout)
        self._save_page()
        reloaded = ProjImgTrans(self.directory.name)
        self.assertTrue(reloaded.pages['01.png'][0].bubble_layout)
        self.assertEqual(reloaded.pages['01.png'][0].translation, 'Hello\nworld')

    def test_first_translation_of_drawn_box_undoes_and_redoes_its_page_format(self) -> None:
        self.item.setSelected(False)
        self.manager._update_selection_panels([])
        default = self.manager.formatpanel.global_format
        default.vertical, default.alignment, default.vertical_alignment = False, 2, 2
        frame = QRectF(120, 20, 140, 120)
        self.manager.onEndCreateTextBlock(frame)
        item = self.manager.textblk_item_list[-1]
        self.item.setVertical(True)
        editor = self.manager.pairwidget_list[item.idx].e_trans
        self.host.st_manager = self.manager

        def state() -> tuple:
            fmt = item.fontformat
            return (item.toPlainText(), editor.toPlainText(), fmt.vertical, item.blk.src_is_vertical,
                    fmt.alignment, fmt.vertical_alignment, fmt.font_size, item.absBoundingRect(qrect=True),
                    item.toHtml(), item.document().availableUndoSteps())

        def assert_saved(expected: tuple) -> None:
            self._save_page()
            saved = ProjImgTrans(self.directory.name).pages['01.png'][item.idx]
            self.assertEqual((saved.translation, saved.vertical, saved.src_is_vertical,
                              saved.alignment, saved.fontformat.vertical_alignment), (expected[0], *expected[2:6]))

        before = state()
        self.assertEqual(before[:6], ('', '', False, False, 2, 2))
        count = self.canvas.text_undo_stack.count()
        from ballontranslator.ui.selected_run import SelectionRun
        from threading import Event
        self.host.imgtrans_proj = self.project
        self.host.module_manager = SimpleNamespace(_helper_page_revision=0)
        run = SelectionRun.capture(self.host, [item], -1)
        run.blocks[0].translation = '初次翻译'
        run.stop_event = Event()
        run.successful = True
        MainWindow.on_blktrans_finished(self.host, run)
        after = state()
        # Laid out like the page pipeline: centred columns with level tops.
        self.assertEqual(after[:6], ('初次翻译', '初次翻译', True, True, 1, 3))
        self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
        self.canvas.undo_textedit()
        self.assertEqual(state(), before)
        assert_saved(before)
        self.canvas.redo_textedit()
        self.assertEqual(state(), after)
        assert_saved(after)

    def test_koharu_pipeline_fit_keeps_source_frame_and_obeys_auto_flag(self) -> None:
        block = TextBlock(
            [20, 20, 160, 80], _bounding_rect=[20, 20, 140, 60],
            det_model='koharu', translation='A long translation that initially grows beyond the source frame.',
            fontformat=FontFormat(font_family='Arial', font_size=24),
        )
        self.manager.auto_textlayout_flag = True
        with patch.object(C.pcfg, 'let_fntsize_flag', 0):
            item = self.manager.addTextBlock(block)
        self.assertEqual(item.absBoundingRect(qrect=True), QRectF(20, 20, 140, 60))
        self.assertEqual(item.toPlainText(), block.translation)
        self.manager.auto_textlayout_flag = False
        with patch('ballontranslator.ui.text_engine.editing.manager.fit_text_in_shape') as fitter:
            self.manager.addTextBlock(TextBlock(
                _bounding_rect=[0, 0, 100, 100], det_model='koharu', translation='Untouched',
            ))
        fitter.assert_not_called()

    def test_auto_layout_preserves_earlier_typing_and_paired_history(self) -> None:
        self.item.blk.set_lines_by_xywh([0, 0, 300, 120])
        original = self.item.toPlainText()
        editor = self.manager.pairwidget_list[0].e_trans
        for detector, size_flag, outside in (
            ('koharu', 0, False), ('koharu', 1, False),
            ('ctd', 0, False), ('ctd', 0, True),
        ):
            with self.subTest(detector=detector, size_flag=size_flag, outside=outside), \
                    patch.object(C.pcfg, 'let_fntsize_flag', size_flag), \
                    patch.object(C.pcfg.module, 'translate_target', '日本語'):
                self.item.blk.det_model = detector
                if outside:
                    self.item.setRect([500, 300, 300, 120])
                editor.setFocus()
                editor.insertPlainText('Added text. ')
                edited = self.item.toPlainText()
                self.assertNotEqual(original, edited)
                self.canvas.gv.setFocus()
                self.manager.onAutoLayoutTextblks()
                fitted = self.item.toHtml()
                fitted_text = self.item.toPlainText()
                self.canvas.undo_textedit()
                self.assertEqual(self.item.toPlainText(), edited)
                self.canvas.undo_textedit()
                self.assertEqual(self.item.toPlainText(), original)
                self.assertEqual(editor.toPlainText(), original)
                self.canvas.redo_textedit()
                self.canvas.redo_textedit()
                self.assertEqual(self.item.toHtml(), fitted)
                self.assertEqual(editor.toPlainText(), fitted_text)
                self.canvas.undo_textedit()
                self.canvas.undo_textedit()

    def _select_long_translation(
        self, text: str = 'A little fox 🦊 stepped out into the sunlight and looked around the garden.',
    ) -> TextBlkItem:
        rect = [90, 45, 140, 105]
        item = self.manager.addTextBlock(TextBlock(
            [100, 55, 220, 140], _bounding_rect=rect, text=['Original source'],
            translation=text,
            fontformat=FontFormat(font_family=CJK_FONT, font_size=20, alignment=1),
        ))
        self.item.setSelected(True)
        item.setSelected(True)
        return item

    def test_manual_reflow_preserves_words_formats_and_selection_history(self) -> None:
        item = self._select_long_translation()
        cursor = item.document().find('garden')
        fmt = cursor.charFormat()
        fmt.setForeground(QColor('red'))
        fmt.setFontPointSize(18)
        cursor.setCharFormat(fmt)
        pair = self.manager.pairwidget_list[item.idx]

        def state() -> list[tuple[str, QRectF, str]]:
            return [(i.toHtml(), i.absBoundingRect(qrect=True), p.e_trans.toPlainText())
                    for i, p in zip(self.manager.textblk_item_list, self.manager.pairwidget_list)]

        before = state()
        count = self.canvas.text_undo_stack.count()
        with patch.object(C.pcfg.module, 'translate_target', 'English'):
            self.manager.onAutoLayoutTextblks()
        after = state()
        self.assertGreater(item.document().blockCount(), 1)
        self.assertEqual(item.toPlainText().split(), before[1][2].split())
        self.assertEqual(pair.e_trans.toPlainText(), item.toPlainText())
        self.assertEqual(pair.e_source.toPlainText(), 'Original source')
        cursor = item.document().find('garden')
        self.assertEqual(cursor.charFormat().foreground().color(), QColor('red'))
        self.assertEqual(cursor.charFormat().fontPointSize(), 18)
        self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
        self.canvas.undo_textedit()
        self.assertEqual(state(), before)
        self.canvas.redo_textedit()
        self.assertEqual(state(), after)

    def test_manual_reflow_writes_normalized_fitter_output_to_both_editors(self) -> None:
        text = '😀测试A。这是Ｂ，最后  结束。'
        item = self._select_long_translation(text)
        self.item.setSelected(False)
        pair = self.manager.pairwidget_list[item.idx].e_trans
        cursor = item.document().find('最后')
        fmt = cursor.charFormat()
        fmt.setFontUnderline(True)
        cursor.setCharFormat(fmt)
        original = item.toHtml()
        # Model the Chinese segmenter's width conversion without needing its model files.
        words = ['😀', '测试', 'A.', '这是', 'B,', '最后 结束.']
        with patch.object(C.pcfg.module, 'translate_target', '简体中文'), patch(
            'ballontranslator.ui.text_engine.editing.manager.seg_text', return_value=(words, '')
        ):
            self.manager.onAutoLayoutTextblks()
        fitted = item.toPlainText()
        self.assertIn('\n', fitted)
        self.assertEqual(fitted.replace('\n', ''), '😀测试A.这是B,最后 结束.')
        self.assertEqual(pair.toPlainText(), fitted)
        self.assertTrue(item.document().find('最后').charFormat().fontUnderline())
        self.canvas.undo_textedit()
        self.assertEqual(item.toHtml(), original)
        self.assertEqual(pair.toPlainText(), text)
        self.canvas.redo_textedit()
        self.assertEqual(item.toPlainText(), fitted)
        self.assertEqual(pair.toPlainText(), fitted)

    def test_manual_reflow_skips_off_page_block_in_selection(self) -> None:
        item = self._select_long_translation()
        self.item.setRect([500, 300, 300, 120])
        outside_frame = self.item.absBoundingRect(qrect=True)
        outside_html = self.item.toHtml()
        original_html = item.toHtml()
        with patch.object(C.pcfg.module, 'translate_target', 'English'):
            self.canvas.layout_textblks.emit()
        self.assertGreater(item.document().blockCount(), 1)
        self.assertEqual(self.item.toHtml(), outside_html)
        self.assertEqual(self.item.absBoundingRect(qrect=True), outside_frame)
        self.canvas.undo_textedit()
        self.assertEqual(item.toHtml(), original_html)

    def test_manual_layout_keeps_overflow_result_and_fits_other_selected_blocks(self) -> None:
        frame = (50, 10, 22, 30)
        source = [52, 12, 62, 22]
        text = 'x' * 100
        item = self.manager.addTextBlock(TextBlock(
            source.copy(), _bounding_rect=list(frame), translation=text,
            bubble_layout=True, bubble_shape=BubbleShape.rectangle(frame),
            fontformat=FontFormat(font_family=CJK_FONT, font_size=18, alignment=1),
        ))
        self.item.setSelected(True)
        item.setSelected(True)
        original_frame = self.item.absBoundingRect(qrect=True)
        original_size = item.layout.max_font_size(to_px=True)
        history = self.canvas.text_undo_stack.index()
        for size_flag, expected_size in ((1, original_size), (0, 9.0)):
            with self.subTest(size_flag=size_flag), patch.object(C.pcfg, 'let_fntsize_flag', size_flag), patch.object(
                C.pcfg.module, 'translate_target', 'English'
            ), patch('ballontranslator.ui.text_engine.bubble_layout.LOGGER.warning') as warning:
                self.canvas.layout_textblks.emit()
                warning.assert_called_once()
                self.assertNotEqual(self.item.absBoundingRect(qrect=True), original_frame)
                self.assertEqual(item.absBoundingRect(qrect=True), QRectF(*frame))
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), expected_size, delta=.1)
                self.assertEqual(item.toPlainText(), text)
                self.assertEqual(self.manager.pairwidget_list[item.idx].e_trans.toPlainText(), text)
                fitted_box = list(item.blk.xyxy)
                self.assertEqual(fitted_box, [50, 10, 72, 40])
                self.assertEqual(self.canvas.text_undo_stack.index(), history + 1)
                self.canvas.undo_textedit()
                self.assertEqual(self.item.absBoundingRect(qrect=True), original_frame)
                self.assertEqual(item.blk.xyxy, fitted_box)
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), original_size)
                self.canvas.redo_textedit()
                self.assertEqual(item.blk.xyxy, fitted_box)
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), expected_size, delta=.1)
                self.canvas.undo_textedit()

    def test_render_only_preserves_ordinary_block_paragraphs(self) -> None:
        self.item.setPlainText('One paragraph.\n\nAnother paragraph.')
        self.manager.updateTextBlkList()
        before = self.item.toPlainText()
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = self.panel.formatpanel.global_format
        with patch.object(C.pcfg, 'let_autolayout_flag', True), \
                patch.object(self.manager, 'layout_textblk', wraps=self.manager.layout_textblk) as layout:
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.item = self.manager.textblk_item_list[0]
        layout.assert_not_called()
        self.assertEqual(self.item.toPlainText(), before)

    def test_plain_panel_pipeline_overrides_white_stroke_and_keeps_paragraphs_on_reload(self) -> None:
        from ballontranslator.utils.fontformat import TextAlignment, VerticalAlignment
        from ballontranslator.utils.text_effects import primary_stroke, with_primary_stroke

        self.item.setPlainText('第一段\n第二段')
        self.item.setVertical(True)
        self.manager.updateTextBlkList()
        block = self.project.current_block_list()[0]
        block.det_model, block.label = 'koharu', 'text'
        block.src_is_vertical = block.plain_text_panel = True
        block._detected_font_size = 20.
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        style = self.host._render_global_format = FontFormat(font_family=CJK_FONT)
        style.text_effects = with_primary_stroke(style.text_effects, width=.2)
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0, let_fntstroke_flag=1,
                            let_alignment_flag=0, let_writing_mode_flag=0, let_fnteffect_flag=1):
            # Detection sets the initial column alignment. A later render retains it.
            self.host._render_only = False
            self.host.module_manager.imgtrans_thread = SimpleNamespace(kept_lines={})
            with patch.multiple(C.pcfg.module, enable_detect=True, enable_ocr=False,
                                enable_translate=False, enable_inpaint=False):
                self.host.on_pagtrans_finished(0)
            self.assertTrue(writer.wait(10000))
            self.host._render_only = True
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.manager.updateTextBlkList()
        self.manager.updateSceneTextitems()
        item, = self.manager.textblk_item_list
        self.assertEqual(item.toPlainText(), '第一段\n第二段')
        self.assertEqual(item.fontformat.alignment, TextAlignment.Right)
        self.assertEqual(item.fontformat.vertical_alignment, VerticalAlignment.Top)
        self.assertEqual(primary_stroke(item.fontformat.text_effects).width, 0)
        self.assertEqual(primary_stroke(style.text_effects).width, .2)
        self.assertLessEqual(item.layout.max_font_size(to_px=True), 20.)

    def test_render_only_keeps_manual_panel_and_overlay_alignment_and_outline(self) -> None:
        from ballontranslator.utils.fontformat import TextAlignment, VerticalAlignment

        panel = self._light_title(vertical=True)
        panel.plain_text_panel = True
        overlay = self._light_title(70, vertical=True)
        overlay.overlay_columns = [overlay.xyxy.copy()]
        for b in (panel, overlay):
            b.alignment = TextAlignment.Left
            b.fontformat.vertical_alignment = VerticalAlignment.Bottom
            b.stroke_width = .15
        writer = self._title_pipeline(panel, overlay)
        with patch.multiple(C.pcfg, let_alignment_flag=0, let_fntstroke_flag=0, let_fnt_scolor_flag=0):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        for b in ProjImgTrans(self.directory.name).pages['01.png']:
            self.assertEqual(b.alignment, TextAlignment.Left)
            self.assertEqual(b.fontformat.vertical_alignment, VerticalAlignment.Bottom)
            self.assertAlmostEqual(b.stroke_width, .15)

    def test_overlay_pipeline_keeps_measured_ink_and_rim_despite_global_overrides(self) -> None:
        from ballontranslator.utils.text_effects import primary_stroke

        block = TextBlock(
            [225, 5, 265, 113], translation='流星', det_model='koharu', label='text', src_is_vertical=True,
            lines=[[[225, 5], [265, 5], [265, 113], [225, 113]]],
            overlay_columns=[[225, 5, 265, 113]], _detected_font_size=24.,
            fontformat=FontFormat(font_family=CJK_FONT, font_size=24., vertical=True),
        )
        block.set_font_colors([234, 241, 249], [26, 34, 47])
        block.stroke_width = .18
        self.project.pages['01.png'] = [block]
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = FontFormat(
            font_family=CJK_FONT, frgb=[22, 24, 26], srgb=[255, 255, 255], stroke_width=.32,
        )
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0,
                            let_fntcolor_flag=1, let_fnt_scolor_flag=1, let_fntstroke_flag=1,
                            let_alignment_flag=0, let_writing_mode_flag=0, let_fnteffect_flag=1):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.manager.updateTextBlkList()
        self.manager.updateSceneTextitems()
        item, = self.manager.textblk_item_list
        self.assertEqual(item.fontformat.frgb, [234, 241, 249])
        rim = primary_stroke(item.fontformat.text_effects)
        self.assertEqual(rim.paint.color, (26, 34, 47))
        self.assertAlmostEqual(rim.width, .18)
        self.assertEqual(QTextCursor(item.document()).charFormat().foreground().color(), QColor(234, 241, 249))

    def test_global_white_rim_preserves_contrast_only_for_automatic_light_scene_ink(self) -> None:
        from ballontranslator.utils.text_effects import primary_stroke

        blocks = []
        for i in range(2):
            x = i * 85 + 12
            block = TextBlock(
                [x, 5, x + 40, 113], translation='星', det_model='koharu', label='text',
                lines=[[[x, 5], [x + 40, 5], [x + 40, 113], [x, 113]]],
                src_is_vertical=True, _detected_font_size=24.,
                fontformat=FontFormat(font_family=CJK_FONT, font_size=24., vertical=True),
            )
            block.stroke_width = .15
            block.set_font_colors([242, 245, 249] if i == 0 else [16, 16, 16], [26, 34, 47])
            blocks.append(block)
        self.project.pages['01.png'] = blocks
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = FontFormat(
            font_family=CJK_FONT, srgb=[255, 255, 255], stroke_width=.25,
        )
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0,
                            let_fntcolor_flag=0, let_fnt_scolor_flag=1, let_fntstroke_flag=1):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.manager.updateTextBlkList()
        self.manager.updateSceneTextitems()
        light, dark = self.manager.textblk_item_list
        self.assertEqual(light.fontformat.frgb, [242, 245, 249])
        self.assertEqual(primary_stroke(light.fontformat.text_effects).paint.color, (26, 34, 47))
        self.assertEqual(primary_stroke(dark.fontformat.text_effects).paint.color, (255, 255, 255))

    def _light_title(self, y=8, *, ink=(250, 245, 242), rim=None, vertical=False):
        box = [10, y, 180, y + 36]
        block = TextBlock(
            box, text=['夜の駅'], translation='夜间车站', label='text', det_model='koharu',
            lines=[[[10, y], [180, y], [180, y + 36], [10, y + 36]]],
            src_is_vertical=vertical, _detected_font_size=22.,
            fontformat=FontFormat(font_family=CJK_FONT, font_size=22., vertical=vertical),
        )
        block.set_font_colors(list(ink), list(rim or ink))
        return block

    def _title_pipeline(self, *blocks, page='01.png', backing=(12, 15, 20)):
        pixels = np.full((200, 400, 3), backing, np.uint8)
        for block in blocks:
            x, y, u, v = block.xyxy
            pixels[y + 5:v - 5, x + 6:u - 6:7] = block.fg_colors
        imwrite(os.path.join(self.directory.name, page), pixels)
        self.project.pages[page] = list(blocks)
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = FontFormat(
            font_family=CJK_FONT, srgb=[255] * 3, stroke_width=.2,
        )
        flags = patch.multiple(
            C.pcfg, let_fntcolor_flag=0, let_fnt_scolor_flag=1, let_fntstroke_flag=1,
            let_fntsize_flag=0, let_autolayout_flag=True, let_writing_mode_flag=0,
        )
        flags.start()
        self.addCleanup(flags.stop)
        return writer

    def test_title_uses_arriving_page_and_persists_no_white_outline(self):
        title = self._light_title()
        writer = self._title_pipeline(title, page='02.png')
        self.assertEqual(self.project.current_img, '01.png')
        self.assertTrue(np.all(self.project.img_array == 255))
        self.host.on_pagtrans_finished(1)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(self.project.current_img, '02.png')
        item, = self.manager.textblk_item_list
        self.assertEqual(item.fontformat.stroke_width, 0.)
        self.assertEqual(item.blk.fg_colors, [250, 245, 242])
        self.assertEqual(self.host._render_global_format.stroke_width, .2)
        reloaded = ProjImgTrans(self.directory.name)
        self.assertEqual(reloaded.pages['02.png'][0].stroke_width, 0.)
        self.assertEqual(reloaded.pages['02.png'][0].translation, title.translation)
        self.assertEqual(len(reloaded.pages['01.png']), 1)

    def test_red_backing_restores_source_rim_through_separate_page_steps(self):
        dark = [112, 13, 38]
        title = self._light_title(rim=dark)
        plain = self._light_title(58)
        kept = self._light_title(108)
        writer = self._title_pipeline(title, plain, kept, backing=(170, 21, 44))
        self.host._render_only = False
        self.host.module_manager.imgtrans_thread = SimpleNamespace(kept_lines={id(kept): kept})
        self.project.update_page_progress('01.png', C.RunStatus.FIN_TRANSLATE)
        for stage in ('detect', 'ocr', 'translate', 'inpaint'):
            with self.subTest(stage=stage), patch.multiple(
                    C.pcfg.module, enable_detect=stage == 'detect', enable_ocr=stage == 'ocr',
                    enable_translate=stage == 'translate', enable_inpaint=stage == 'inpaint'):
                self.host.on_pagtrans_finished(0)
                self.assertTrue(writer.wait(10000))
                self.assertEqual(title.bg_colors, dark)
                self.assertEqual(title.stroke_width, .2)
                self.assertEqual(plain.stroke_width, 0.)
                if stage == 'detect':
                    self.assertEqual(kept.stroke_width, .2)
                reopened = ProjImgTrans(self.directory.name)
                self.assertEqual(reopened.pages['01.png'][0].bg_colors, dark)
                self.assertEqual(reopened.pages['01.png'][1].stroke_width, 0.)

    def test_dark_bubble_and_title_avoid_white_on_white_but_skip_sound_effect_and_kept_text(self):
        white = self._light_title()
        bubble = self._light_title(52)
        bubble.bubble_layout = True
        bubble.bubble_shape = BubbleShape.rectangle((5, 48, 185, 44))
        sound = self._light_title(102)
        sound.label = 'onomatopoeia'
        original = self._light_title(152)
        original.keep_original = True
        original.translation = ''
        writer = self._title_pipeline(white, bubble, sound, original)
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(white.stroke_width, 0.)
        self.assertEqual(bubble.stroke_width, 0.)
        for protected in (sound, original):
            self.assertEqual(protected.stroke_width, .2)
            self.assertEqual(protected.bg_colors, [255] * 3)

    def test_dark_caption_detected_as_bubble_has_the_same_rim_on_page_and_selection(self):
        from contextlib import ExitStack
        from copy import deepcopy
        from ballontranslator.ui.text_engine.editing.selected_layout import _fit

        title = self._light_title(vertical=True)
        title.bubble_layout = True
        title.bubble_shape = BubbleShape.rectangle((5, 4, 185, 184))
        title.xyxy = [10, 8, 180, 180]
        writer = self._title_pipeline(title)
        self.host.postprocess_translations = MethodType(MainWindow.postprocess_translations, self.host)
        self.panel.formatpanel.global_format = self.host._render_global_format
        for colour in (0, 1):
            with self.subTest(colour=colour), patch.object(C.pcfg, 'let_fnt_scolor_flag', colour), ExitStack() as stack:
                title.set_font_colors([250] * 3, [250] * 3)
                source = deepcopy(title)
                self.host.on_pagtrans_finished(0)
                self.assertTrue(writer.wait(10000))
                item, = self.manager.textblk_item_list
                trial = _fit(self.host, stack, item, QRectF(10, 8, 170, 172), source)
                self.assertEqual(item.fontformat.stroke_width, 0.)
                self.assertEqual(trial.fontformat.stroke_width, item.fontformat.stroke_width)
                self.assertEqual(item.fontformat.frgb, [250] * 3)

    def test_title_correction_leaves_same_size_dialogue_layout_and_pixels_unchanged(self):
        from copy import deepcopy

        title = self._light_title()
        dialogue = self._light_title(103, ink=(10, 10, 10))
        dialogue.bubble_layout = True
        dialogue.bubble_shape = BubbleShape.rectangle((5, 82, 305, 106))
        dialogue.translation = '相邻气泡共用字号'
        reference = deepcopy([title, dialogue])
        writer = self._title_pipeline(title, dialogue)
        page = Path(self.directory.name) / '01.png'
        pixels = imread(str(page))
        pixels[75:] = 255
        imwrite(str(page), pixels)
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.stroke_width, 0.)
        result = self.project.get_result_path('01.png')
        after = imread(result)[76:].copy()
        state = (dialogue.rich_text, dialogue.font_size, dialogue.stroke_width, dialogue._bounding_rect)
        # A light backing keeps the global outline and exercises the original size negotiation.
        pixels[:65] = 235
        imwrite(str(page), pixels)
        self.project.pages['01.png'] = reference
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        caption, other = reference
        self.assertEqual(caption.stroke_width, .2)
        self.assertEqual(state, (other.rich_text, other.font_size, other.stroke_width, other._bounding_rect))
        self.assertTrue(np.array_equal(after, imread(result)[76:]))

    def test_title_respects_explicit_colours_and_render_without_restyling(self):
        title = self._light_title()
        writer = self._title_pipeline(title)
        style = self.host._render_global_format
        style.frgb = [252, 248, 250]
        with patch.object(C.pcfg, 'let_fntcolor_flag', 1):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.fg_colors, style.frgb)
        self.assertEqual(title.stroke_width, .2)
        self.host._run_imgtrans_wo_textstyle_update = True
        self.host.backup_blkstyles = [[title.fontformat.deepcopy()], []]
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.stroke_width, .2)
        self.host._run_imgtrans_wo_textstyle_update = False
        style.srgb = [31, 43, 58]
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.bg_colors, style.srgb)
        self.assertEqual(title.stroke_width, .2)

    def test_title_on_pale_paper_and_dark_ink_on_dark_art_keep_global_rim(self):
        pale = self._light_title()
        dark = self._light_title(62, ink=(20, 25, 34))
        other = self._light_title(108)
        other.det_model = None
        writer = self._title_pipeline(pale, dark, other)
        page = Path(self.directory.name) / '01.png'
        pixels = imread(str(page))
        pixels[:49] = 219
        imwrite(str(page), pixels)
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        for block in (pale, dark, other):
            self.assertEqual(block.stroke_width, .2)
            self.assertEqual(block.bg_colors, [255] * 3)

    def test_dark_title_and_rectangle_without_dialogue_layout_avoid_white_rim(self):
        title = self._light_title(vertical=True)
        title.xyxy = [12, 8, 52, 170]
        title.lines = [[[12, 8], [52, 8], [52, 170], [12, 170]]]
        shape = self._light_title(55)
        shape.bubble_shape = BubbleShape.rectangle((8, 50, 175, 50))
        shape.bubble_layout = False
        writer = self._title_pipeline(title, shape)
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.stroke_width, 0.)
        self.assertTrue(title.vertical)
        self.assertEqual(shape.stroke_width, 0.)
        self.assertFalse(shape.bubble_layout)
        self.assertFalse(shape.vertical)

    def test_title_outline_is_not_rewritten_during_repair_or_with_both_overrides_off(self):
        title = self._light_title()
        title.stroke_width = .14
        writer = self._title_pipeline(title)
        self.host._render_only = False
        with patch.multiple(C.pcfg.module, enable_detect=False, enable_ocr=False,
                            enable_translate=False, enable_inpaint=True):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.stroke_width, .14)
        self.host._render_only = True
        with patch.multiple(C.pcfg, let_fntstroke_flag=0, let_fnt_scolor_flag=0):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.assertEqual(title.stroke_width, .14)
        self.assertEqual(title.bg_colors, [250, 245, 242])

    def test_selected_light_title_keeps_corrected_stroke_across_scene_change(self):
        title = self._light_title()
        title.stroke_width = .2
        writer = self._title_pipeline(title)
        self.manager.updateSceneTextitems()
        item, = self.manager.textblk_item_list
        item.setSelected(True)
        self.manager._update_selection_panels([item])
        self.assertIs(self.panel.formatpanel.textblk_item, item)
        self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.manager.updateTextBlkList()
        self.manager.updateSceneTextitems()
        item, = self.manager.textblk_item_list
        self.assertEqual(item.fontformat.stroke_width, 0.)
        self.assertEqual(item.blk.fg_colors, [250, 245, 242])

    def test_selected_panel_inpaint_reuses_only_the_saved_strokes(self) -> None:
        worker = self._queue_worker()
        panel = TextBlock(xyxy=[40, 40, 80, 80], label='text', src_is_vertical=True, plain_text_panel=True)
        mask = np.zeros((120, 120), np.uint8)
        mask[38:41, 35:83] = 255
        mask[50:71, 50:55] = mask[50:71, 68:74] = 255
        saved = mask.copy()
        image = np.full((120, 120, 3), 220, np.uint8)
        worker.imgtrans_proj = SimpleNamespace(img_array=image, mask_array=mask, inpainted_array=image)
        paint = Mock(side_effect=lambda img, local: img.copy())
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=paint)
        worker._inpaint_selected(worker.imgtrans_proj, '01.png', [panel])
        paint.assert_called_once()
        np.testing.assert_array_equal(panel.region_inpaint_dict['mask'], saved[40:80, 40:80])
        self.assertEqual(np.count_nonzero(paint.call_args.args[1]), np.count_nonzero(saved[40:80, 40:80]))
        np.testing.assert_array_equal(mask, saved)

    def test_selected_panel_follows_edge_ink_and_preserves_other_masks_through_undo(self) -> None:
        worker = self._queue_worker()
        panel = self.item.blk
        panel.xyxy, panel.label = [40, 40, 80, 80], 'text'
        panel.src_is_vertical = panel.plain_text_panel = True
        other = TextBlock(xyxy=[53, 25, 59, 35])
        self.project.pages['01.png'] = [panel, other]
        mask = self.project.mask_array
        mask[29:53, 53:59] = 255
        mask[35:37, 65:68] = 127
        saved = mask.copy()
        before = self.project.inpainted_array.copy()
        worker.imgtrans_proj = self.project
        paint = Mock(side_effect=lambda img, local: np.full_like(img, 44))
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=paint)
        worker._inpaint_selected(worker.imgtrans_proj, '01.png', [panel])
        paint.assert_called_once()
        self.assertEqual(np.count_nonzero(paint.call_args.args[1]), (53 - 35) * 6)
        np.testing.assert_array_equal(mask, saved)
        np.testing.assert_array_equal(self.project.inpainted_array, before)
        self.canvas.push_text_command(RunBlkTransCommand(
            self.canvas, [self.item], self.manager.pairwidget_list, 3,
        ))
        expected = before.copy()
        expected[35:53, 53:59] = 44
        np.testing.assert_array_equal(self.project.inpainted_array, expected)
        np.testing.assert_array_equal(mask, saved)
        self.canvas.undo()
        np.testing.assert_array_equal(self.project.inpainted_array, before)
        np.testing.assert_array_equal(mask, saved)
        self.canvas.redo()
        np.testing.assert_array_equal(self.project.inpainted_array, expected)
        np.testing.assert_array_equal(mask, saved)
        self.assertEqual(panel.xyxy, [40, 40, 80, 80])

    def test_overlapping_panel_selection_repairs_each_stroke_once_and_replays_both(self) -> None:
        worker = self._queue_worker()
        first = self.item.blk
        first.xyxy, first.label = [40, 40, 80, 80], 'text'
        first.src_is_vertical = first.plain_text_panel = True
        second = TextBlock(xyxy=[70, 20, 110, 60], _bounding_rect=[70, 20, 40, 40],
                           label='text', src_is_vertical=True, plain_text_panel=True)
        other_item = self.manager.addTextBlock(second)
        self.project.pages['01.png'] = [first, second]
        mask = self.project.mask_array
        mask[46:50, 66:75] = mask[32:36, 90:94] = 255
        before = self.project.inpainted_array.copy()
        worker.imgtrans_proj = self.project
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=lambda img, local: img - 10)
        worker._inpaint_selected(worker.imgtrans_proj, '01.png', [first, second])
        np.testing.assert_array_equal(self.project.inpainted_array, before)
        self.canvas.push_text_command(RunBlkTransCommand(
            self.canvas, [self.item, other_item], self.manager.pairwidget_list, 3,
        ))
        expected = before.copy()
        expected[mask > 0] -= 10
        np.testing.assert_array_equal(self.project.inpainted_array, expected)
        self.canvas.undo()
        np.testing.assert_array_equal(self.project.inpainted_array, before)
        self.canvas.redo()
        np.testing.assert_array_equal(self.project.inpainted_array, expected)

    def test_selected_panel_recovers_missing_mask_but_respects_a_saved_empty_one(self) -> None:
        worker = self._queue_worker()
        panel = TextBlock(xyxy=[40, 40, 80, 80], label='text', src_is_vertical=True, plain_text_panel=True)
        image = np.full((120, 120, 3), 210, np.uint8)
        image[45:76:10, 52:62] = 0
        worker.imgtrans_proj = SimpleNamespace(
            img_array=image, mask_array=np.zeros(image.shape[:2], np.uint8),
            inpainted_array=image, get_mask_path=Mock(return_value=__file__),
        )
        paint = Mock(side_effect=lambda img, mask: img.copy())
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=paint)
        worker._inpaint_selected(worker.imgtrans_proj, '01.png', [panel])
        paint.assert_not_called()
        worker.imgtrans_proj.get_mask_path.return_value = __file__ + '.missing'
        worker._inpaint_selected(worker.imgtrans_proj, '01.png', [panel])
        paint.assert_called_once()
        self.assertTrue(panel.region_inpaint_dict['mask'][5:36:10, 12:22].all())
        self.assertFalse(worker.imgtrans_proj.mask_array.any())

    def test_selected_overlay_repairs_detached_ends_but_not_a_neighbour_through_undo(self) -> None:
        worker = self._queue_worker()
        overlay = self.item.blk
        overlay.xyxy, overlay.label, overlay.src_is_vertical = [80, 42, 112, 110], 'text', True
        overlay.overlay_columns = [[85, 8, 109, 158]]
        other = TextBlock(xyxy=[85, 166, 109, 189], label='text', src_is_vertical=True,
                          overlay_columns=[[85, 145, 109, 192]])
        self.project.pages['01.png'] = [overlay, other]
        mask = self.project.mask_array
        mask[15:22, 92:99] = mask[118:130, 90:98] = 255
        mask[150:155, 92:96] = mask[27:30, 83:85] = 255
        saved, before = mask.copy(), self.project.inpainted_array.copy()
        worker.imgtrans_proj = self.project
        paint = Mock(side_effect=lambda img, local: np.full_like(img, 44))
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=paint)
        worker._inpaint_selected(worker.imgtrans_proj, '01.png', [overlay])
        self.assertEqual(np.count_nonzero(paint.call_args.args[1]), 7 * 7 + 12 * 8)
        self.canvas.push_text_command(RunBlkTransCommand(
            self.canvas, [self.item], self.manager.pairwidget_list, 3,
        ))
        expected = before.copy()
        expected[15:22, 92:99] = expected[118:130, 90:98] = 44
        np.testing.assert_array_equal(self.project.inpainted_array, expected)
        np.testing.assert_array_equal(mask, saved)
        self.canvas.undo()
        np.testing.assert_array_equal(self.project.inpainted_array, before)
        self.canvas.redo()
        np.testing.assert_array_equal(self.project.inpainted_array, expected)
        np.testing.assert_array_equal(mask, saved)
        self.assertEqual(overlay.xyxy, [80, 42, 112, 110])

    def test_recovered_emphasis_marks_follow_the_mask_through_undo_and_reuse(self) -> None:
        worker = self._queue_worker()
        blk = self.item.blk
        blk.xyxy, blk.label, blk.src_is_vertical = [80, 42, 112, 110], 'text', True
        blk.overlay_columns = [[85, 8, 109, 158]]
        self.project.pages['01.png'] = [blk]
        worker.imgtrans_proj = self.project
        paint = Mock(side_effect=lambda img, mask: np.full_like(img, 44))
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=paint)
        marks = [[111, y, 118, y + 7] for y in (45, 70, 95)]
        recovered = SimpleNamespace(box=[80, 40, 120, 110], mask=np.zeros((70, 40), np.uint8), marks=marks)
        recovered.mask[4:68, 9:20] = 255
        for _, y, _, _ in marks:
            recovered.mask[y - 40:y - 33, 31:38] = 255
        with patch('ballontranslator.modules.textdetector.detector_koharu._overlay_ink_region',
                   return_value=recovered) as rebuild:
            worker._inpaint_selected(worker.imgtrans_proj, '01.png', [blk])
            rebuild.assert_called_once()
            self.assertFalse(blk.overlay_marks)
            self.canvas.push_text_command(RunBlkTransCommand(
                self.canvas, [self.item], self.manager.pairwidget_list, 3,
            ))
            self.assertEqual(blk.overlay_marks, marks)
            self.assertEqual(self.project.mask_array[48, 114], 255)
            self.canvas.undo()
            self.assertFalse(blk.overlay_marks)
            self.assertFalse(self.project.mask_array[48, 114])
            self.canvas.redo()
            self.assertEqual(blk.overlay_marks, marks)
            worker._inpaint_selected(worker.imgtrans_proj, '01.png', [blk])
            rebuild.assert_called_once()
            self.assertEqual(np.count_nonzero(paint.call_args.args[1]), 64 * 11 + 3 * 49)

    def test_selected_overlay_rebuilds_only_a_missing_mask(self) -> None:
        worker = self._queue_worker()
        overlay = TextBlock(xyxy=[40, 40, 80, 80], label='text', src_is_vertical=True,
                            overlay_columns=[[45, 26, 65, 102]])
        image = np.full((120, 120, 3), 210, np.uint8)
        worker.imgtrans_proj = SimpleNamespace(
            img_array=image, mask_array=np.zeros(image.shape[:2], np.uint8),
            inpainted_array=image, get_mask_path=Mock(return_value=__file__),
        )
        paint = Mock(side_effect=lambda img, mask: img.copy())
        worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=paint)
        region = SimpleNamespace(box=[32, 23, 84, 105], mask=np.zeros((82, 52), np.uint8), marks=[])
        region.mask[68:78, 14:26] = 255
        with patch('ballontranslator.modules.textdetector.detector_koharu._overlay_ink_region',
                   return_value=region) as recover:
            worker._inpaint_selected(worker.imgtrans_proj, '01.png', [overlay])
            recover.assert_not_called()
            paint.assert_not_called()
            worker.imgtrans_proj.get_mask_path.return_value = __file__ + '.missing'
            worker._inpaint_selected(worker.imgtrans_proj, '01.png', [overlay])
            recover.assert_called_once_with(image, overlay, None)
        self.assertEqual(np.count_nonzero(paint.call_args.args[1]), 120)
        self.assertEqual(overlay.region_inpaint_dict['inpaint_rect'], [40, 40, 80, 101])
        self.assertFalse(worker.imgtrans_proj.mask_array.any())

    def test_pipeline_fit_does_not_leak_into_later_scene_reloads(self) -> None:
        self.item.blk.det_model = 'koharu'
        self.manager.updateTextBlkList()
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = self.panel.formatpanel.global_format
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0):
            self.host.on_pagtrans_finished(0)  # A selected-page run can end before the last page.
        self.assertTrue(writer.wait(10000))
        item = self.manager.textblk_item_list[0]
        item.setFontSize(10)
        manual_size = item.layout.max_font_size(to_px=True)
        self.manager.updateTextBlkList()
        with patch('ballontranslator.ui.text_engine.editing.manager.fit_text_in_shape') as fitter:
            self.manager.updateSceneTextitems()
        fitter.assert_not_called()
        self.assertAlmostEqual(self.manager.textblk_item_list[0].layout.max_font_size(to_px=True), manual_size)
        with patch.object(C.pcfg, 'let_autolayout_flag', True), \
                patch.object(self.manager, 'updateSceneTextitems', side_effect=RuntimeError('reload failed')), \
                self.assertRaisesRegex(RuntimeError, 'reload failed'):
            self.host.on_pagtrans_finished(0)
        self.assertFalse(self.manager.auto_textlayout_flag)

    def test_pipeline_fixed_size_overrides_saved_rich_text_sizes(self) -> None:
        self.item.blk.det_model = 'koharu'
        self.item.setPlainText('東京12\n\nHello')
        self.item.setVertical(True)
        cursor = QTextCursor(self.item.document())
        cursor.setPosition(0)
        cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        apply_ruby(cursor, 'group', 'とうきょう')
        color = cursor.charFormat()
        color.setForeground(QColor('red'))
        cursor.mergeCharFormat(color)
        cursor.setPosition(2)
        cursor.setPosition(4, QTextCursor.MoveMode.KeepAnchor)
        apply_text_combine_upright(cursor, True)
        self.manager.updateTextBlkList()
        writer = self._setup_render_pipeline()
        self.host._render_only = True
        self.host._run_imgtrans_wo_textstyle_update = False
        self.host._render_global_format = FontFormat(font_family=CJK_FONT, font_size=12, vertical=True)
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=1,
                            let_fntcolor_flag=0), \
                patch.object(C.pcfg.module, 'translate_target', '日本語'):
            self.host.on_pagtrans_finished(0)
        self.assertTrue(writer.wait(10000))
        self.item = self.manager.textblk_item_list[0]
        self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), 12, delta=.1)
        self.assertEqual(self.item.toPlainText(), '東京12\n\nHello')
        self.assertEqual(len(ruby_containers(self.item.document())), 1)
        self.assertEqual(len(text_combine_upright_ranges(self.item.document().firstBlock())), 1)
        cursor = QTextCursor(self.item.document())
        cursor.setPosition(1)
        self.assertEqual(cursor.charFormat().foreground().color(), QColor('red'))

    def test_translation_only_pipeline_preserves_koharu_fit_area(self) -> None:
        writer = self._setup_render_pipeline()
        block = self.item.blk
        block.det_model = 'koharu'
        block.bubble_shape = BubbleShape((0, 0, 300, 120), (
            (0, 0, 0, 0, 0, 0), (1, 0, 1, 0, 1, 0),
            (1, 1, 1, 1, 1, 1), (0, 1, 0, 1, 0, 1),
        ))
        block.bubble_layout = True
        before = self.item.absBoundingRect(qrect=True)
        self.host._render_only = False
        self.host._render_global_format = FontFormat(font_family='Arial')
        self.host._run_imgtrans_wo_textstyle_update = False
        with patch.multiple(C.pcfg, let_autolayout_flag=True, let_fntsize_flag=0), \
                patch.multiple(C.pcfg.module, enable_detect=False, enable_ocr=False,
                               enable_translate=True, enable_inpaint=False):
            try:
                self.host.on_pagtrans_finished(0)
            finally:
                self.assertTrue(writer.wait(5000))
        item = self.manager.textblk_item_list[0]
        self.assertTrue(item.blk.bubble_layout)
        self.assertEqual(item.absBoundingRect(qrect=True), before)
        self.assertEqual(item.toPlainText(), 'Hello\nworld')

    def test_portable_translation_step_records_new_warning_before_returning_to_editor(self) -> None:
        writer = self._setup_render_pipeline()
        host = self.host
        host._render_only = False
        host._render_global_format = self.panel.formatpanel.global_format
        host.portable_chapter = SimpleNamespace(translating=True, rendered_pages=set())
        self.item.blk.det_model = 'koharu'
        self.item.setPlainText('译文カ')
        self.manager.updateTextBlkList()
        self.project.update_page_progress('01.png', C.RunStatus.FIN_TRANSLATE)
        path = Path(self.directory.name) / '排版复核.json'
        other = [{'文字框': 2, '请检查': ['原有提示']}]
        path.write_text(json.dumps({'01.png': [], '02.png': other}), encoding='utf-8')
        with patch.object(shared, 'HEADLESS', False), patch.multiple(C.pcfg.module, enable_detect=False,
                enable_ocr=False, enable_translate=True, enable_inpaint=False):
            try:
                host.on_pagtrans_finished(0)
            finally:
                self.assertTrue(writer.wait(5000))
        report = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(report['02.png'], other)
        self.assertTrue(any(n['文字框'] == 1 and '本框中文译文含假名，请确认是否有意保留' in n['请检查']
                            for n in report['01.png']))
        self.assertEqual(host.portable_chapter.rendered_pages, set())

    def test_transform_enter_keeps_focus_and_both_controls(self) -> None:
        control = self._add_transform('projective').controls['rotation_x']
        initial = self.item.blk.fontformat.text_transform
        control.editor.setFocus()
        control.editor.selectAll()
        QTest.keyClicks(control.editor, '12')
        self.assertTrue(self.canvas.txtblkProjectiveControl.isVisible())
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        QTest.keyClick(control.editor, Qt.Key.Key_Return)
        changed = self.item.blk.fontformat.text_transform
        self.assertEqual(changed[0].rotation_x, 12)
        self.assertTrue(control.editor.hasFocus())
        self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
        self.assertTrue(self.canvas.txtblkProjectiveControl.isVisible())
        self.assertEqual(self.panel.formatpanel.text_transform_session.selected_index, 0)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        self.canvas.redo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, changed)
        control.editor.selectAll()
        QTest.keyClicks(control.editor, '15')
        self.assertTrue(self.canvas.txtblkProjectiveControl.isVisible())
        QTest.keyClick(control.editor, Qt.Key.Key_Escape)
        self.assertEqual(self.item.blk.fontformat.text_transform, changed)

    def test_transform_panel_drag_keeps_both_controls(self) -> None:
        control = self._add_transform('grid').controls['horizontal_divisions']
        initial = self.item.blk.fontformat.text_transform
        label = control.label
        QTest.mousePress(label, Qt.MouseButton.LeftButton)
        label.size_ctrl_changed.emit(8)
        self.assertTrue(self.canvas.txtblkGridControl.isVisible())
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        QTest.mouseRelease(label, Qt.MouseButton.LeftButton)
        changed = self.item.blk.fontformat.text_transform
        self.assertNotEqual(changed, initial)
        self.assertTrue(self.canvas.txtblkGridControl.isVisible())
        self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
        self.assertEqual(self.panel.formatpanel.text_transform_session.selected_index, 0)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, initial)
        self.canvas.redo_textedit()
        self.assertEqual(self.item.blk.fontformat.text_transform, changed)

    def test_pending_transform_value_preserves_clicked_canvas_handle(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        cases = (
            ('projective', 'rotation_x', '12'),
            ('projective', 'rotation_x', '0'),
            ('grid', 'horizontal_divisions', '2'),
            ('grid', 'horizontal_divisions', '1'),
        )
        for kind, parameter, value in cases:
            with self.subTest(kind=kind, value=value):
                control = self._add_transform(kind).controls[parameter]
                control.editor.setFocus()
                control.editor.selectAll()
                QTest.keyClicks(control.editor, value)
                self.app.processEvents()
                if kind == 'projective':
                    overlay = self.canvas.txtblkProjectiveControl
                    point = overlay.mapToScene(
                        overlay.rings['z'].path().pointAtPercent(0.0)
                    )
                else:
                    overlay = self.canvas.txtblkGridControl
                    point = overlay.handles[0].scenePos()
                view = self.canvas.gv
                view.centerOn(overlay)
                self.app.processEvents()
                start = view.mapFromScene(point)
                self.assertTrue(view.viewport().rect().contains(start))
                self.assertTrue(control.editor.hasFocus())
                before_position = QPointF(self.item.pos())
                before_angle = self.item.rotation()
                self._drag_canvas(start, start + QPoint(20, 20))
                self.assertEqual(self.item.pos(), before_position)
                self.assertEqual(self.item.rotation(), before_angle)
                transform = self.item.blk.fontformat.text_transform[0]
                self.assertEqual(getattr(transform, parameter), int(value))
                if kind == 'projective':
                    self.assertNotEqual(transform.rotation_z, 0)
                else:
                    self.assertNotEqual(transform.control_points[0], (0, 0))
                self.canvas.undo_textedit()
                transform = self.item.blk.fontformat.text_transform[0]
                self.assertEqual(getattr(transform, parameter), int(value))
                if kind == 'projective':
                    self.assertEqual(transform.rotation_z, 0)
                else:
                    self.assertEqual(transform.control_points[0], (0, 0))
                session.remove_transform(0)

    def test_text_editing_suspends_gizmo_without_deselecting_card(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        for kind in ('projective', 'grid'):
            with self.subTest(kind=kind):
                self._add_transform(kind)
                overlay = self.canvas.active_text_transform_control()
                view = self.canvas.gv
                view.centerOn(overlay)
                self.app.processEvents()
                self.item.startEdit()
                self.app.processEvents()
                self.assertTrue(self.item.isEditing())
                self.assertEqual(session.selected_index, 0)
                self.assertFalse(overlay.isVisible())
                before = self.item.toPlainText()
                view.setFocus()
                QTest.keyClicks(view.viewport(), 'gsr')
                self.assertNotEqual(self.item.toPlainText(), before)
                self.assertFalse(overlay.isVisible())
                self.item.endEdit(keep_focus=False)
                self.assertEqual(session.selected_index, 0)
                self.assertTrue(overlay.isVisible())
                self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
                self.assertTrue(all(handle.isVisible() for handle in
                                    self.canvas.txtblkShapeControl.ctrlblock_group))
                session.remove_transform(0)

    def test_rectangle_gestures_keep_selected_transform(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        for kind in ('projective', 'grid'):
            self._add_transform(kind)
            overlay = self.canvas.active_text_transform_control()
            view = self.canvas.gv
            view.centerOn(overlay)
            self.app.processEvents()
            for gesture in ('resize', 'rotate'):
                with self.subTest(kind=kind, gesture=gesture):
                    shape = self.canvas.txtblkShapeControl
                    handle = shape.ctrlblock_group[1]
                    local = handle.visible_rect.center()
                    if gesture == 'rotate':
                        local.setX(handle.rect().right() - 2)
                    point = handle.mapToScene(local)
                    if kind == 'projective':
                        self.assertTrue(any(ring.contains(ring.mapFromScene(point))
                                            for ring in overlay.rings.values()))
                    start = view.mapFromScene(point)
                    initial = self.item.blk.fontformat.text_transform
                    before = (self.item.rotation(), tuple(self.item.absBoundingRect()))
                    self._drag_canvas(start, start + QPoint(20, -20))
                    after = (self.item.rotation(), tuple(self.item.absBoundingRect()))
                    self.assertNotEqual(after, before)
                    self.assertEqual(after[0] == before[0], gesture == 'resize')
                    self.assertEqual(self.item.blk.fontformat.text_transform, initial)
                    self.assertEqual(session.selected_index, 0)
                    self.assertTrue(overlay.isVisible())
                    self.assertTrue(shape.isVisible())
                    self.canvas.undo_textedit()
                    self.assertEqual((self.item.rotation(),
                                      tuple(self.item.absBoundingRect())), before)
            session.remove_transform(0)

    def test_save_preserves_text_editing_and_selected_eraser(self) -> None:
        self.project.inpainted_array = self.project.img_array.copy()
        self.canvas.updateCanvas()
        self.item.setSelected(True)
        self.manager._update_selection_panels([self.item])
        self.host.st_manager = self.manager
        self.host.imgtrans_proj = self.project
        self.host.rightComicTransStackPanel = Mock()
        self.host.rightComicTransStackPanel.isHidden.return_value = False
        self.host.imsave_thread = Mock()
        session = self.panel.formatpanel.text_transform_session
        eraser = self.panel.formatpanel.texteffect_panel.mask_brush_button
        for kind, erasing in product(('projective', 'grid'), (False, True)):
            with self.subTest(kind=kind, erasing=erasing):
                self._add_transform(kind)
                overlay = self.canvas.active_text_transform_control()
                self.item.startEdit()
                self.assertTrue(self.item.isEditing())
                if erasing:
                    eraser.click()
                    self.assertTrue(self.canvas.alpha_mask_edit_session.active)
                with (
                    patch.object(C.pcfg, 'imgtrans_textblock', False),
                    patch.object(grid_control, 'GridControlPointItem',
                                 wraps=grid_control.GridControlPointItem) as handles,
                ):
                    MainWindow.saveCurrentPage(self.host, restore_interface=True)
                    handles.assert_not_called()
                self.app.processEvents()
                self.assertTrue(self.item.isEditing())
                self.assertEqual(session.selected_index, 0)
                self.assertFalse(overlay.isVisible())
                self.assertEqual(self.canvas.alpha_mask_edit_session.active, erasing)
                self.item.endEdit()
                self.assertEqual(overlay.isVisible(), not erasing)
                self.canvas.alpha_mask_edit_session.deactivate()
                session.remove_transform(0)

    def _setup_render_pipeline(self) -> ImgSaveThread:
        self.host.imgtrans_proj = self.project
        self.host.st_manager = self.manager
        self.host.textPanel = self.panel
        self.host.backup_blkstyles = []
        self.host._run_imgtrans_wo_textstyle_update = True
        self.host.save_on_page_changed = True
        self.host.rightComicTransStackPanel = self.panel
        self.host.modeBar = Mock()
        self.host.modeBar.textblockChecker.isChecked.return_value = False
        self.host.llmContextEditor = Mock()
        self.host.titleBar = Mock()
        self.host.drawingPanel = Mock()
        self.host.pageList = QListWidget(self.host)
        self.host.pageList.addItems(self.project.pages)
        self.host.pageList.setCurrentRow(0)
        self.host.imsave_thread = writer = ImgSaveThread(self.host)
        self.host.module_manager = ModuleManager(self.project, self.host)
        self.host.module_manager.terminateRunningThread = Mock()
        self.host.module_manager.handle_page_changed = Mock()
        for name in (
            'saveCurrentPage', 'conditional_save', 'pageListCurrentItemChanged',
            'on_pagtrans_finished', 'postprocess_translations',
            '_save_before_render', '_restore_page_selection',
        ):
            setattr(self.host, name, MethodType(getattr(MainWindow, name), self.host))
        self.host.pageList.currentItemChanged.connect(self.host.pageListCurrentItemChanged)
        self.host.module_manager.page_trans_finished.connect(self.host.on_pagtrans_finished)
        return writer

    def _manual_page(self) -> ImgSaveThread:
        writer = self._setup_render_pipeline()
        self.host.portable_chapter = None
        self.host.page_changing = False
        self.host.leftBar = Mock()
        self.host.global_search_widget = Mock()
        for name in ('openDir', 'updatePageList', 'generate_tif_thumbnails', 'manual_save'):
            setattr(self.host, name, MethodType(getattr(MainWindow, name), self.host))
        self.canvas.updateCanvas()
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'XYZ')
        self.assertTrue(self.canvas.text_change_unsaved())
        return writer

    def _page_navigator(self) -> QWidget:
        with patch.dict(os.environ, BT_PORTABLE_TOOLS=str(Path(__file__).resolve().parents[2] / 'tools')):
            from ballontranslator.ui.portable_workspace import PageNavigator

        self._manual_page()
        self.host.comicTransSplitter = self.canvas.gv
        self.host.centralStackWidget = Mock()
        self.host.centralStackWidget.currentWidget.return_value = self.canvas.gv
        nav = PageNavigator(self.host.pageList, self.host, self.host)
        self.host.layout().addWidget(nav)
        self.canvas.gv.setFocus()
        self.app.processEvents()
        return nav

    def test_page_keys_and_buttons_keep_the_current_page_on_save_failure_then_retry(self) -> None:
        nav = self._page_navigator()
        for trigger in ('mouse', 'D'):
            with (self.subTest(trigger=trigger),
                  patch.object(self.project, 'save', side_effect=PermissionError('locked')),
                  patch('ballontranslator.ui.mainwindow.create_error_dialog') as report):
                if trigger == 'mouse':
                    QTest.mouseClick(nav.next, Qt.MouseButton.LeftButton)
                else:
                    QTest.keyClick(self.canvas.gv, Qt.Key.Key_D)
                self.app.processEvents()
                report.assert_called_once()
                self.assertEqual((self.project.current_img, nav.position.text()), ('01.png', '1 / 2'))
                self.assertTrue(nav.next.isEnabled())
                self.assertFalse(nav.previous.isEnabled())
                self.assertTrue(self.canvas.projstate_unsaved)
        QTest.mouseClick(nav.next, Qt.MouseButton.LeftButton)
        self.assertEqual((self.project.current_img, nav.position.text()), ('02.png', '2 / 2'))
        self.assertEqual(ProjImgTrans(self.directory.name).pages['01.png'][0].translation, 'Hello\nworldXYZ')
        self.assertFalse(nav.next.isEnabled())
        # Rendering the saved page can take activation away from the offscreen test window.
        self.host.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(self.host))
        self.canvas.gv.setFocus()
        QTest.keyClick(self.canvas.gv, Qt.Key.Key_D)
        self.assertEqual(self.project.current_img, '02.png')
        QTest.keyClick(self.canvas.gv, Qt.Key.Key_A)
        self.assertEqual(self.project.current_img, '01.png')

    def test_page_keys_leave_canvas_and_side_panel_typing_intact(self) -> None:
        self._page_navigator()
        for source in (True, False):
            edit = self._edit(source)
            edit.moveCursor(QTextCursor.MoveOperation.End)
            QTest.keyClicks(edit, 'ad')
            self.assertTrue(edit.toPlainText().endswith('ad'))
            self.assertEqual(self.project.current_img, '01.png')
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        self.canvas.gv.setFocus()
        self.app.processEvents()
        before = self.item.toPlainText()
        QTest.keyClicks(self.canvas.gv.viewport(), 'ad')
        self.assertEqual(self.item.toPlainText(), before + 'ad')
        self.assertEqual(self.project.current_img, '01.png')

    def test_failed_save_keeps_actual_thumbnail_and_edits_then_retries(self) -> None:
        writer = self._manual_page()
        pages = self.host.pageList
        self.host.layout().addWidget(pages)
        self.app.processEvents()
        before = Path(self.project.proj_path).read_bytes()
        steps = self.canvas.text_undo_stack.index()
        with patch.object(self.project, 'save', side_effect=PermissionError('locked')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as report, \
                patch.object(writer, 'saveImg', wraps=writer.saveImg) as enqueue:
            QTest.mouseClick(pages.viewport(), Qt.MouseButton.LeftButton,
                             pos=pages.visualItemRect(pages.item(1)).center())
            self.app.processEvents()
            report.assert_called_once()
            enqueue.assert_not_called()
            self.assertEqual(Path(self.project.proj_path).read_bytes(), before)
            self.assertEqual(pages.currentRow(), 0)
            self.assertEqual(pages.selectedItems(), [pages.item(0)])
            self.assertEqual(self.project.current_img, '01.png')
            self.assertIs(self.manager.textblk_item_list[0], self.item)
            self.assertEqual(self.canvas.text_undo_stack.index(), steps)
            self.assertTrue(self.canvas.projstate_unsaved)
            self.assertFalse(self.host.page_changing)
            self.host.page_saved.emit.assert_not_called()
        pages.setCurrentRow(1)
        self.assertEqual(self.project.current_img, '02.png')
        reopened = ProjImgTrans(self.directory.name)
        self.assertEqual(reopened.pages['01.png'][0].translation, 'Hello\nworldXYZ')
        self.assertTrue(Path(self.project.get_result_path('01.png')).is_file())

    def test_rejected_snapshot_preserves_images_backup_and_edit_for_retry(self) -> None:
        self._manual_page()
        self.canvas.push_draw_command(InpaintUndoCommand(
            self.canvas, np.full((10, 10, 3), 80, np.uint8),
            np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
        ))
        project = Path(self.project.proj_path)
        backup = Path(str(project) + '.backup')
        backup.write_bytes(b'older backup')
        paths = [Path(self.project.get_mask_path()), Path(self.project.get_inpainted_path()),
                 Path(self.project.get_result_path('01.png'))]
        for file in paths:
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(b'old image')
        before = {p: p.read_bytes() for p in [project, backup, *paths]}
        replace = os.replace

        def reject_one(source: str, destination: str) -> None:
            if Path(destination) == locked:
                raise PermissionError('locked')
            replace(source, destination)

        for locked in [*paths, backup, project]:
            with self.subTest(locked=locked), patch('os.replace', side_effect=reject_one), \
                    patch('ballontranslator.ui.mainwindow.create_error_dialog'), \
                    patch('ballontranslator.ui.io_thread.create_error_dialog'):
                self.assertFalse(self.host.saveCurrentPage(wait_for_write=True, keep_exist_as_backup=True))
                self.assertEqual({p: p.read_bytes() for p in before}, before)
                self.assertTrue(self.canvas.projstate_unsaved)
                self.host.page_saved.emit.assert_not_called()
        self.assertTrue(self.host.saveCurrentPage(wait_for_write=True, keep_exist_as_backup=True))
        self.assertEqual(backup.read_bytes(), before[project])
        self.assertEqual(ProjImgTrans(self.directory.name).pages['01.png'][0].translation, 'Hello\nworldXYZ')
        for file in paths:
            self.assertIsNotNone(imread(str(file)))
        self.assertFalse(list(project.parent.glob('.project-save-*')))

    def test_failed_or_cancelled_writer_does_not_publish_new_text(self) -> None:
        writer = self._manual_page()
        path = Path(self.project.proj_path)
        before = path.read_bytes()
        result = Path(self.project.get_result_path('01.png'))
        result.parent.mkdir(exist_ok=True)
        result.write_bytes(b'old')
        with patch('ballontranslator.ui.io_thread.imwrite', side_effect=OSError('disk full')), \
                patch('ballontranslator.ui.io_thread.create_error_dialog'):
            self.assertFalse(self.host.saveCurrentPage(wait_for_write=True))
        self.assertEqual(path.read_bytes(), before)
        with patch.object(writer, 'wait_for_saves', return_value=False):
            self.assertFalse(self.host.saveCurrentPage(wait_for_write=True))
        self.assertTrue(writer.wait(5000))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(result.read_bytes(), b'old')
        self.assertTrue(self.host.saveCurrentPage(wait_for_write=True))
        self.assertNotEqual(result.read_bytes(), b'old')

    def test_queue_stale_progress_is_invalidated_before_recreating_missing_input(self) -> None:
        self._setup_render_pipeline()
        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(shared, 'HEADLESS', True), \
                patch.object(self.host.module_manager, 'runImgtransPipeline') as start:
            for detect, expected in [(True, 0), (False, 11)]:
                self.project.update_page_progress('01.png', 15)
                self.project.save()
                with self.subTest(detect=detect), patch.multiple(
                        C.pcfg.module, enable_detect=detect, enable_ocr=False, enable_translate=False,
                        enable_inpaint=not detect, finish_code=1 if detect else 4):
                    MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
                    data = json.loads(Path(self.project.proj_path).read_bytes())
                    self.assertEqual(data['image_info']['01.png']['finish_code'], expected)
            self.assertEqual(start.call_count, 2)

    def test_editor_redetection_waits_for_progress_save_and_can_retry(self) -> None:
        self._setup_render_pipeline()
        self.host.portable_chapter = SimpleNamespace(translating=True)
        self.project.update_page_progress('01.png', 15)
        self.project.save()
        with patch.object(self.host.module_manager, 'runImgtransPipeline') as start, \
                patch.multiple(C.pcfg.module, enable_detect=True, enable_ocr=False,
                               enable_translate=False, enable_inpaint=False):
            with patch.object(self.project, 'save', side_effect=PermissionError('locked')), \
                    self.assertRaises(PermissionError):
                MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
            start.assert_not_called()
            self.assertTrue(self.project.get_page_progress('01.png', 15))
            self.assertTrue(self.project.pages['01.png'])
            MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
            start.assert_called_once()
            stored = json.loads(Path(self.project.proj_path).read_bytes())
            self.assertEqual(stored['image_info']['01.png']['finish_code'], 0)
            self.assertTrue(stored['pages']['01.png'])

    def test_new_pipeline_job_uses_a_new_event_without_reviving_old_cancellation(self) -> None:
        from ballontranslator.ui.module_manager import ImgtransThread, InpaintThread, OCRThread, TextDetectThread, TranslateThread
        from ballontranslator.utils.proj_imgtrans import ProjImgTrans
        workers = [TextDetectThread(), OCRThread(), TranslateThread(), InpaintThread()]
        with patch('ballontranslator.ui.module_manager.register_global_callback'):
            thread = ImgtransThread(*workers)
        self.addCleanup(thread.deleteLater)
        for worker in workers:
            self.addCleanup(worker.deleteLater)
        with patch.object(thread, 'start'):
            thread.runImgtransPipeline(ProjImgTrans())
            first = thread.stop_event
            thread.requestStop()
            thread.runBlktransPipeline(Mock())
            second = thread.stop_event
            self.assertIsNot(second, first)
            self.assertTrue(first.is_set())
            self.assertFalse(second.is_set())
            thread.runImgtransPipeline(ProjImgTrans())
            self.assertIsNot(thread.stop_event, second)

    def _queue_worker(self) -> ImgtransThread:
        self._setup_render_pipeline()
        self.host._render_only = False
        self.host._render_global_format = None
        manager = self.host.module_manager
        manager.last_finished_index = -1
        manager.progress_msgbox = Mock()
        worker = manager.imgtrans_thread = ImgtransThread(
            SimpleNamespace(), SimpleNamespace(), TranslateThread(manager),
            SimpleNamespace(inpainter=None), manager,
        )
        worker.update_inpaint_progress.connect(manager.on_update_inpaint_progress)
        worker.pipeline_stopped.connect(manager.on_imgtrans_thread_stopped)
        return worker

    def test_pending_original_is_listed_and_editable_but_not_overprinted(self) -> None:
        from ballontranslator.ui.text_engine.local_review import record_layout_review
        self.canvas.updateCanvas()
        block = self.item.blk
        before = self.canvas.render_result_img()
        self.item.setSelected(True)
        block.keep_original, block.kept_mask = False, []
        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(shared, 'HEADLESS', True):
            pending = self.canvas.render_result_img()
        self.assertNotEqual(before, pending)
        self.assertTrue(self.item.isSelected())
        self.assertTrue(self.item.isVisible())
        self.assertEqual(self.item.toPlainText(), 'Hello\nworld')
        notes = record_layout_review(self.project, [self.item])
        self.assertEqual(notes[0]['文字框'], 1)
        self.assertIn('单独修补', notes[0]['请检查'][0])
        for headless, pages in ((True, ''), (False, 'pages.json')):
            with patch.dict(os.environ, BT_STAGE_PAGES=pages), patch.object(shared, 'HEADLESS', headless):
                self.assertEqual(self.canvas.render_result_img(), before)
        block.erase_mask = []
        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(shared, 'HEADLESS', True):
            self.assertEqual(self.canvas.render_result_img(), before)
        self.assertNotIn('单独修补', str(record_layout_review(self.project, [self.item])))

    def test_editor_saves_hand_drawn_translation_before_and_after_brushing_and_moving(self) -> None:
        from ballontranslator.ui.text_engine.editing.commands import MoveByKeyCommand
        from ballontranslator.ui.text_engine.local_review import record_layout_review

        self._setup_render_pipeline()
        self.project.inpainted_array[150:163, 36:40] = 0
        self.canvas.updateCanvas()
        self.canvas.clearSelection()
        self.manager.onEndCreateTextBlock(QRectF(20, 130, 120, 60))
        item = self.manager.textblk_item_list[-1]
        pair = self.manager.pairwidget_list[-1]
        # OCR kept the punctuation but the detector supplied no ink.
        pair.e_source.setPlainText('！？')
        item.blk.text = ['！？']
        item.blk.keep_original, item.blk.kept_mask = True, []
        pair.e_trans.setFocus()
        pair.e_trans.insertPlainText('什么')
        self.app.processEvents()

        def save_ink() -> np.ndarray:
            self.assertTrue(self.host.saveCurrentPage(wait_for_write=True))
            self.assertTrue(item.blk.needs_source_repair)
            result = imread(self.project.get_result_path('01.png'))
            return np.any(result[125:] != self.project.inpainted_array[125:], axis=2)

        self.assertTrue(save_ink()[:, :180].any())
        self.canvas.push_draw_command(InpaintUndoCommand(
            self.canvas, np.full((60, 120, 3), 255, np.uint8),
            np.full((60, 120), 255, np.uint8), [20, 130, 140, 190],
        ))
        ink = save_ink()
        self.assertTrue(ink[:, :180].any())
        self.assertNotIn('成图保留原字', str(record_layout_review(self.project, [item])))
        self.canvas.push_text_command(MoveByKeyCommand([item], QPointF(200, 0)))
        moved = save_ink()
        self.assertFalse(moved[:, :180].any())
        np.testing.assert_array_equal(moved[:, 200:], ink[:, :200])

    def test_queue_first_result_locked_continues_to_second_page_and_finishes_once(self) -> None:
        worker = self._queue_worker()
        finished = QSignalSpy(self.host.module_manager.imgtrans_pipeline_finished)
        first, second = [Path(self.project.get_result_path(name)) for name in self.project.pages]
        first.parent.mkdir(exist_ok=True)
        first.write_bytes(b'old preview')
        for name in self.project.pages:
            self.project.set_page_progress(name, 11)
        self.project.save()
        replace = os.replace

        def lock_first(source: str, destination: str) -> None:
            if Path(destination) == first:
                raise PermissionError('locked')
            replace(source, destination)

        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(shared, 'HEADLESS', True), \
                patch.multiple(C.pcfg.module, enable_detect=False, enable_ocr=False, enable_translate=False,
                               enable_inpaint=True, inpainter='opencv-tela'), \
                patch('os.replace', side_effect=lock_first), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
            worker.runImgtransPipeline(self.project)
            # Reproduce a fast worker that exits before Qt delivers the page callbacks.
            self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            self.assertEqual(report.call_count, 1)
            self.assertEqual(len(finished), 1)
            self.assertFalse(worker.isStopRequested())
            self.assertEqual(self.project.current_img, '02.png')
            self.assertEqual(first.read_bytes(), b'old preview')
            self.assertIsNotNone(imread(str(second)))
            info = json.loads(Path(self.project.proj_path).read_bytes())['image_info']
            self.assertEqual([info[name]['finish_code'] for name in self.project.pages], [11, 15])
            self.host.page_saved.emit.assert_called_once()
            worker.requestStop()
            self.app.processEvents()
            self.assertEqual(len(finished), 1)

    def test_queue_page_io_error_reports_page_and_exits_once(self) -> None:
        worker = self._queue_worker()
        manager = self.host.module_manager
        worker.update_detect_progress.connect(manager.on_update_detect_progress)
        worker.update_ocr_progress.connect(manager.on_update_ocr_progress)
        worker.textdetect_thread.textdetector = SimpleNamespace(
            detect=lambda image, project: (np.zeros(image.shape[:2], np.uint8), []),
        )
        self.host.app = Mock()
        self.host.run_next_dir = Mock()
        self.host._finish_headless_saves = MethodType(MainWindow._finish_headless_saves, self.host)
        manager.imgtrans_pipeline_finished.connect(MethodType(MainWindow.on_imgtrans_pipeline_finished, self.host))
        finished = QSignalSpy(manager.imgtrans_pipeline_finished)
        stopped = QSignalSpy(worker.pipeline_stopped)
        # A damaged source and an unwritable mask destination exercise real
        # read and replace failures without depending on filesystem ACLs.
        source = Path(self.directory.name, '01.png')
        source.write_bytes(source.read_bytes()[:20])
        Path(self.project.get_mask_path('02.png')).mkdir(parents=True)
        args = SimpleNamespace(export_translation_txt=False, export_source_txt=False)
        for n, page in enumerate(('01.png', '02.png'), 1):
            with self.subTest(page=page), patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), \
                    patch.multiple(shared, HEADLESS=True, args=args), \
                    patch.multiple(C.pcfg.module, enable_detect=n == 2, enable_ocr=n == 1,
                                   enable_translate=False, enable_inpaint=False, keep_exist_textlines=False), \
                    patch('ballontranslator.ui.module_manager.create_error_dialog') as report:
                worker.runImgtransPipeline(self.project, [page])
                self.assertTrue(worker.wait(5000))
                self.app.processEvents()
                report.assert_called_once()
                self.assertIsInstance(report.call_args.args[0], OSError)
                self.assertIn(page, report.call_args.args[1])
                self.assertTrue(worker.isStopRequested())
                self.assertEqual((len(stopped), len(finished), self.host.app.quit.call_count), (n, n, n))
                self.host.run_next_dir.assert_not_called()

    def _editor_translation_worker(self) -> ImgtransThread:
        worker = self._queue_worker()
        worker.portable_chapter_run = True
        self.host.portable_chapter = SimpleNamespace(translating=True, rendered_pages=set())
        self.host._run_imgtrans_wo_textstyle_update = False
        manager = self.host.module_manager
        manager.progress_msgbox = ImgtransProgressMessageBox(self.host)
        manager.progress_msgbox.stop_clicked.connect(manager.stopImgtransPipeline)
        worker.update_translate_progress.connect(manager.on_update_translate_progress)
        worker.translate_thread.module = worker.translate_thread.translator = SimpleNamespace(
            translate_textblk_lst=Mock(), lang_target='简体中文', on_page_translation_finished=Mock(),
            low_vram_mode=False, is_computational_intensive=lambda: True,
        )
        self.enterContext(patch.object(manager, '_prepare_modules_then',
                                       lambda modules, start, on_failure=None: start()))
        self.enterContext(patch.object(shared, 'HEADLESS', False))
        self.enterContext(patch.object(C.pcfg, 'let_autolayout_flag', False))
        self.enterContext(patch.multiple(
            C.pcfg.module, enable_detect=False, enable_ocr=False, enable_translate=True,
            enable_inpaint=False, finish_code=C.RunStatus.FIN_TRANSLATE,
        ))
        return worker

    def test_page_escape_stops_and_blocks_editing_until_worker_exits(self) -> None:
        worker = self._editor_translation_worker()
        manager = self.host.module_manager
        dialog = manager.progress_msgbox
        stops = QSignalSpy(dialog.stop_clicked)
        finished = QSignalSpy(manager.imgtrans_pipeline_finished)
        published = QSignalSpy(manager.page_trans_finished)
        entered, release = threading.Event(), threading.Event()
        fmt = QTextCharFormat()
        fmt.setFontUnderline(True)
        self.item.document().find('world').mergeCharFormat(fmt)
        self._save_page()
        original_html = self.item.blk.rich_text
        self.assertTrue(original_html)

        def translate(blocks: list[TextBlock], **kwargs: object) -> None:
            entered.set()
            release.wait(5)
            # A model that cannot interrupt inference still returns normally.
            blocks[0].translation = 'late result'
            blocks[0].rich_text = ''

        worker.translator.translate_textblk_lst.side_effect = translate
        MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
        try:
            self.assertTrue(entered.wait(5))
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.app.processEvents()
            self.assertTrue(worker.isStopRequested())
            self.assertTrue(worker.isRunning())
            self.assertTrue(dialog.isVisible() and dialog.isModal())
            self.assertFalse(dialog.stop_button.isEnabled())
            self.assertEqual((len(stops), len(finished)), (1, 0))
        finally:
            release.set()
            self.assertTrue(worker.wait(5000))
        self.app.processEvents()
        self.assertFalse(dialog.isVisible())
        self.assertEqual((len(published), len(finished)), (0, 1))
        worker.translator.on_page_translation_finished.assert_not_called()
        self.assertFalse(self.project.get_page_progress('01.png', C.RunStatus.FIN_TRANSLATE))
        block = self.project.pages['01.png'][0]
        self.assertEqual(block.translation, 'Hello\nworld')
        self.assertEqual(block.rich_text, original_html)
        self.host.activateWindow()
        editor = self._edit()
        editor.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(editor, ' HAND')
        self.app.processEvents()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworld HAND')

    def test_failed_editor_translation_preserves_local_format_until_successful_retry(self) -> None:
        worker = self._editor_translation_worker()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor('red'))
        fmt.setFontWeight(900)
        self.item.document().find('world').mergeCharFormat(fmt)
        self.item.blk.src_is_vertical = not self.item.blk.vertical
        self.project.set_page_progress('01.png', C.RunStatus.FIN_ALL)
        self._save_page()
        path = Path(self.project.proj_path)
        before = json.loads(path.read_bytes())['pages']['01.png']
        self.assertIn('#ff0000', before[0]['rich_text'])

        def partial_translation(blocks: list[TextBlock], **kwargs: object) -> None:
            blocks[0].translation = 'partial result'
            blocks[0].rich_text = ''
            raise PageTranslationError('译文格式异常', 1)

        worker.translator.translate_textblk_lst.side_effect = partial_translation
        with patch('ballontranslator.ui.module_manager.create_error_dialog') as report:
            MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
            self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            report.assert_called_once()
        worker.translator.on_page_translation_finished.assert_not_called()
        saved = json.loads(path.read_bytes())
        self.assertEqual(saved['pages']['01.png'], before)
        self.assertFalse(saved['image_info']['01.png']['finish_code'] & C.RunStatus.FIN_TRANSLATE)
        document = self.manager.textblk_item_list[0].document()
        self.assertEqual(document.toPlainText(), 'Hello\nworld')
        self.assertEqual(document.find('world').charFormat().foreground().color(), QColor('red'))
        self.assertEqual(document.find('world').charFormat().fontWeight(), 900)
        self.assertNotEqual(document.find('Hello').charFormat().foreground().color(), QColor('red'))

        def translate(blocks: list[TextBlock], **kwargs: object) -> None:
            blocks[0].translation = '新译文'

        worker.translator.translate_textblk_lst.side_effect = translate
        MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
        self.assertTrue(worker.wait(5000))
        self.app.processEvents()
        self.assertTrue(self.host.imsave_thread.wait(5000))
        worker.translator.on_page_translation_finished.assert_called_once_with(self.project, '01.png')
        loaded = ProjImgTrans(self.directory.name)
        self.assertTrue(loaded.get_page_progress('01.png', C.RunStatus.FIN_TRANSLATE))
        self.assertEqual(loaded.pages['01.png'][0].translation, '新译文')
        self.assertNotIn('#ff0000', loaded.pages['01.png'][0].rich_text)
        self.assertEqual(self.manager.textblk_item_list[0].toPlainText(), '新译文')

    def test_stop_after_worker_exit_ends_only_the_pending_page_run_once(self) -> None:
        worker = self._queue_worker()
        stopped = QSignalSpy(worker.pipeline_stopped)
        finished = QSignalSpy(self.host.module_manager.imgtrans_pipeline_finished)
        worker.requestStop()
        self.app.processEvents()
        self.assertFalse(stopped)
        with patch.object(worker, '_imgtrans_pipeline', return_value=None):
            worker.runImgtransPipeline(self.project)
            self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            worker.requestStop()
            worker.requestStop()
            self.assertFalse(stopped)  # No reentry into the page callback.
            self.app.processEvents()
            self.assertEqual((len(stopped), len(finished)), (1, 1))

    def test_stop_between_last_check_and_thread_exit_finishes_after_exit(self) -> None:
        worker = self._queue_worker()
        stopped = QSignalSpy(worker.pipeline_stopped)
        release = threading.Event()
        with patch.object(worker, '_imgtrans_pipeline', side_effect=lambda: release.wait(5)):
            worker.runImgtransPipeline(self.project)
            try:
                worker.requestStop()
                self.app.processEvents()
                self.assertFalse(stopped)
            finally:
                release.set()
                self.assertTrue(worker.wait(5000))
            self.app.processEvents()
            self.assertEqual(len(stopped), 1)

    def test_failed_queue_translation_keeps_previous_preview_and_format(self) -> None:
        writer = self._setup_render_pipeline()
        self.host._render_only = False
        self.host._render_global_format = FontFormat(font_family=CJK_FONT, font_size=42)
        result = Path(self.project.get_result_path('01.png'))
        result.parent.mkdir(exist_ok=True)
        result.write_bytes(b'old preview')
        self.item.blk.rich_text = '<b>Old text</b>'
        self.item.blk.vertical = not self.item.blk.src_is_vertical
        self.project.set_page_progress('01.png', 15)
        self.project.save()
        project = Path(self.project.proj_path)
        before = json.loads(project.read_bytes())['pages']['01.png']
        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(shared, 'HEADLESS', True), \
                patch.multiple(C.pcfg.module, enable_detect=False, enable_ocr=False, enable_translate=True,
                               enable_inpaint=False, finish_code=8), patch.object(C.pcfg, 'let_fntsize_flag', 1), \
                patch.object(self.host.module_manager, 'runImgtransPipeline'):
            try:
                MainWindow.on_run_imgtrans(self.host, pages_to_process=['01.png'])
                self.host.on_pagtrans_finished(0)
            finally:
                self.assertTrue(writer.wait(5000))
        saved = json.loads(project.read_bytes())
        self.assertEqual(saved['image_info']['01.png']['finish_code'], 3)
        self.assertEqual(result.read_bytes(), b'old preview')
        self.assertEqual(saved['pages']['01.png'], before)

    def test_queue_commits_result_with_finish_bit_and_retains_old_preview_on_error(self) -> None:
        self._setup_render_pipeline()
        self.host._render_only = False
        self.host._render_global_format = None
        result = Path(self.project.get_result_path('01.png'))
        result.parent.mkdir(exist_ok=True)
        result.write_bytes(b'old preview')
        self.project.clear_page_progress('01.png', 4)
        self.project.save()
        project = Path(self.project.proj_path)
        before = project.read_bytes()
        replace = os.replace

        def reject_one(source: str, destination: str) -> None:
            if Path(destination) == locked:
                raise PermissionError('locked')
            replace(source, destination)

        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(shared, 'HEADLESS', True), \
                patch.multiple(C.pcfg.module, enable_detect=False, enable_ocr=False, enable_translate=False,
                               enable_inpaint=True), patch('ballontranslator.ui.mainwindow.create_error_dialog'), \
                patch('ballontranslator.ui.io_thread.create_error_dialog'):
            for locked in [result, project]:
                with self.subTest(locked=locked), patch('os.replace', side_effect=reject_one):
                    self.host.on_pagtrans_finished(0)
                    self.assertTrue(self.host.imsave_thread.wait(5000))
                    self.assertFalse(self.project.get_page_progress('01.png', 4))
                    self.assertEqual(project.read_bytes(), before)
                    self.assertEqual(result.read_bytes(), b'old preview')
                    self.host.page_saved.emit.assert_not_called()
            self.host.on_pagtrans_finished(0)
            self.assertTrue(ProjImgTrans(self.directory.name).get_page_progress('01.png', 4))
            self.assertIsNotNone(imread(str(result)))

    def test_failed_image_keeps_stroke_undo_and_retries_before_release(self) -> None:
        writer = self._manual_page()
        self.canvas.push_draw_command(InpaintUndoCommand(
            self.canvas, np.full((10, 10, 3), 80, np.uint8),
            np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
        ))
        with patch.object(C.pcfg, 'intermediate_imgsave_ext', '.png'):
            expected = self.project.inpainted_array.copy()
            with patch('ballontranslator.ui.io_thread.imwrite', side_effect=OSError('full')), \
                    patch('ballontranslator.ui.io_thread.create_error_dialog') as error:
                self.host.pageList.setCurrentRow(1)
            self.assertTrue(error.called)
            self.assertTrue(writer.failed_paths)
            self.assertTrue(self.canvas.projstate_unsaved and self.canvas.draw_change_unsaved())
            self.assertTrue(self.canvas.draw_undo_stack.canUndo())
            self.assertEqual(self.project.current_img, '01.png')
            self.host.page_saved.emit.assert_not_called()
            self.host.pageList.setCurrentRow(1)
            self.assertFalse(writer.failed_paths)
            self.assertEqual(self.project.current_img, '02.png')
            np.testing.assert_array_equal(imread(self.project.get_inpainted_path('01.png')), expected)

    def test_cancelled_write_or_late_stroke_prevents_page_change(self) -> None:
        writer = self._manual_page()

        def release(_parent: QWidget) -> bool:
            self.assertTrue(writer.wait(5000))
            self.canvas.push_draw_command(InpaintUndoCommand(
                self.canvas, np.full((10, 10, 3), 75, np.uint8),
                np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
            ))
            return True

        with patch.object(writer, 'wait_for_saves', return_value=False):
            self.host.pageList.setCurrentRow(1)
        self.assertTrue(writer.wait(5000))
        self.assertEqual(self.project.current_img, '01.png')
        self.assertTrue(self.canvas.projstate_unsaved)
        with patch.object(writer, 'wait_for_saves', side_effect=release):
            self.host.pageList.setCurrentRow(1)
        self.assertEqual(self.host.pageList.currentRow(), 0)
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.host.page_saved.emit.assert_not_called()

    def test_declining_discard_does_not_start_shutdown_or_clear_history(self) -> None:
        self._manual_page()
        chapter = self.host.portable_chapter = Mock()
        chapter._models_running.return_value = False
        chapter.ui.manual = True
        self.host.font_refresh = Mock()
        self.host.font_change_detector = Mock()
        event = QCloseEvent()
        with patch.object(self.project, 'save', side_effect=OSError('full')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog'), \
                patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as ask:
            MainWindow.closeEvent(self.host, event)
        self.assertFalse(event.isAccepted())
        self.assertEqual(ask.call_args.args[-1], QMessageBox.StandardButton.No)
        chapter.close_allowed.assert_not_called()
        self.host.font_refresh.shutdown.assert_not_called()
        self.host.font_change_detector.stop.assert_not_called()
        self.assertTrue(self.canvas.projstate_unsaved and self.canvas.text_undo_stack.canUndo())

    def test_failed_open_and_hidden_save_cannot_target_another_chapter(self) -> None:
        self._manual_page()
        path = Path(self.project.proj_path)
        with tempfile.TemporaryDirectory() as other:
            Image.new('RGB', (400, 200), 'white').save(Path(other) / '01.png')
            other_json = Path(ProjImgTrans(other).proj_path)
            other_json.write_bytes(b'{"pages":')
            with patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
                with patch.object(self.project, 'save', side_effect=PermissionError('locked')):
                    self.assertFalse(self.host.openDir(other))
                    self.assertTrue(self.canvas.projstate_unsaved)
                self.assertFalse(self.host.openDir(other))
                self.assertFalse(self.host.openDir(other, json_path=str(other_json)))
                self.assertEqual(report.call_count, 3)
            self.assertEqual(Path(self.project.proj_path), path)
            self.assertIs(self.manager.textblk_item_list[0], self.item)
            self.assertFalse(self.host.opening_dir)
            self.host.portable_chapter = SimpleNamespace(ui=SimpleNamespace(manual=False))
            with patch.object(self.project, 'save') as save:
                self.host.manual_save()
                save.assert_not_called()
            self.assertEqual(other_json.read_bytes(), b'{"pages":')
            self.assertFalse((Path(other) / 'result').exists())

    def test_unreadable_page_does_not_clear_the_current_scene(self) -> None:
        self._manual_page()
        target = Path(self.directory.name) / '02.png'
        target.write_bytes(b'not a png')
        with patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
            MainWindow.on_search_result_item_clicked(self.host, '02.png', 200, False, 0, 1)
        report.assert_called_once()
        self.assertEqual(self.host.pageList.currentRow(), 0)
        self.assertEqual(self.project.current_img, '01.png')
        self.assertIs(self.manager.textblk_item_list[0], self.item)
        self.assertTrue(self.canvas.text_undo_stack.canUndo())

    def test_only_partially_built_scene_cannot_be_saved_over_complete_page(self) -> None:
        self._manual_page()
        self._save_page()
        path = Path(self.project.proj_path)
        data = json.loads(path.read_bytes())
        data['pages']['01.png'].append(dict(data['pages']['01.png'][0]))
        path.write_text(json.dumps(data), encoding='utf8')
        expected = path.read_bytes()
        first = self.manager.addTextBlock

        def fail_second(block: TextBlock) -> None:
            if self.manager.textblk_item_list:
                raise ValueError('invalid second text block')
            first(block)

        with patch.object(self.manager, 'addTextBlock', side_effect=fail_second), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
            self.assertFalse(self.host.openDir(self.directory.name))
        report.assert_called_once()
        self.host.manual_save()
        self.assertFalse(self.project.img_valid)
        self.assertEqual(path.read_bytes(), expected)
        self.assertTrue(self.host.openDir(self.directory.name))
        self.assertEqual(len(self.manager.textblk_item_list), 2)

    def test_summary_save_failure_keeps_dirty_and_prevents_navigation(self) -> None:
        self._setup_render_pipeline()
        self.host._llm_context_dirty = True
        self.canvas.setProjSaveState(True)
        with patch.object(self.project, 'save', side_effect=OSError('full')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
            self.host.pageList.setCurrentRow(1)
        report.assert_called_once()
        self.assertTrue(self.host._llm_context_dirty and self.canvas.projstate_unsaved)
        self.assertEqual(self.project.current_img, '01.png')
        self.host.pageList.setCurrentRow(1)
        self.assertFalse(self.host._llm_context_dirty)
        self.assertEqual(self.project.current_img, '02.png')

    def test_replace_rerender_save_failure_restores_autosave_and_cancels(self) -> None:
        self._manual_page()
        self.canvas.update_saved_undostep()
        self.canvas.setProjSaveState(False)
        with patch.object(self.project, 'save', side_effect=PermissionError('locked')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog'):
            MainWindow.on_req_move_page(self.host, '02.png', True)
        self.host.global_search_widget.cancel_rerender.assert_called_once()
        self.assertTrue(self.host.save_on_page_changed)
        self.assertFalse(self.host.page_changing)
        self.assertTrue(self.canvas.projstate_unsaved)
        self.assertEqual(self.host.pageList.currentRow(), 0)
        self.host.pageList.setCurrentRow(1)
        reopened = ProjImgTrans(self.directory.name)
        self.assertEqual(reopened.pages['01.png'][0].translation, 'Hello\nworldXYZ')

    def _check_render_preserves_manual_edits(
        self, page: str, *, pending_save: bool = False, render_only: bool = True,
    ) -> None:
        writer = self._setup_render_pipeline()
        with patch.multiple(
            C.pcfg, intermediate_imgsave_ext='.png', imgsave_ext='.png',
            imgtrans_textblock=False,
        ), patch.multiple(
            C.pcfg.module, enable_detect=render_only, enable_ocr=render_only,
            enable_translate=render_only, enable_inpaint=render_only,
        ):
            if page != '01.png':
                self.project.pages[page] = [self.project.pages['01.png'].pop()]
                self.host.pageList.setCurrentRow(self.project.pagename2idx(page))
            self.item = self.manager.textblk_item_list[0]
            self.project.inpainted_array[:] = 210
            self.project.mask_array[:] = 255
            self.project.save_inpainted(page, self.project.inpainted_array)
            self.project.save_mask(page, self.project.mask_array)
            self.canvas.updateCanvas()
            # Restore one region, erase another, and paint a translucent stroke.
            for x, color, mask in ((10, 255, 0), (30, 90, 255)):
                self.canvas.push_draw_command(InpaintUndoCommand(
                    self.canvas, np.full((10, 10, 3), color, np.uint8),
                    np.full((10, 10), mask, np.uint8), [x, 150, x + 10, 160],
                ))
            stroke = QImage(10, 10, QImage.Format.Format_ARGB32_Premultiplied)
            stroke.fill(QColor(200, 30, 50, 128))
            self.canvas.push_draw_command(StrokeItemUndoCommand(
                self.canvas.drawingLayer, (50, 150, 10, 10), stroke,
            ))
            self.item.setPos(24, 16)
            self.item.setPlainText('Manually edited translation')
            expected_rect = self.item.absBoundingRect()
            expected_mask = self.project.mask_array.copy()
            expected = pixmap2ndarray(self.canvas.render_result_img(), keep_alpha=False)

            started = threading.Event()
            release = threading.Event()
            wait = writer.wait
            timer = QTimer(self.host)
            timer.setSingleShot(True)
            timer.timeout.connect(release.set)

            def delayed_write(*args, **kwargs) -> None:
                started.set()
                if not release.wait(5):
                    raise TimeoutError('Image save was not released')
                imwrite(*args, **kwargs)

            with patch('ballontranslator.ui.io_thread.imwrite', side_effect=delayed_write), \
                    patch.object(writer, 'saveImg', wraps=writer.saveImg) as enqueue:
                try:
                    if pending_save:
                        self.host.saveCurrentPage()
                        self.assertTrue(started.wait(5))
                        self.assertFalse(self.canvas.projstate_unsaved)
                        enqueue.reset_mock()
                    timer.start(10)
                    MainWindow.on_run_imgtrans(self.host, render_only=render_only)
                    self.assertTrue(release.is_set(), 'Qt must keep processing events while saving')
                finally:
                    release.set()
                    self.assertTrue(wait(5000))

                paths = [call.args[0] for call in enqueue.call_args_list]
                self.assertEqual(paths.count(self.project.get_result_path(page)), 1)
                self.assertEqual(paths.count(self.project.get_inpainted_path(page)), int(not pending_save))
                self.assertEqual(paths.count(self.project.get_mask_path(page)), int(not pending_save))

            np.testing.assert_array_equal(imread(self.project.get_result_path(page)), expected)
            self.host.pageList.setCurrentRow(self.project.pagename2idx(page))
            np.testing.assert_array_equal(self.project.mask_array, expected_mask)
            np.testing.assert_array_equal(self.project.inpainted_array[140:], expected[140:])
            np.testing.assert_array_equal(
                pixmap2ndarray(self.canvas.render_result_img(), keep_alpha=False), expected,
            )
            self.assertEqual(self.manager.textblk_item_list[0].absBoundingRect(), expected_rect)
            reloaded = ProjImgTrans(self.directory.name)
            reloaded.set_current_img(page)
            np.testing.assert_array_equal(reloaded.mask_array, expected_mask)
            np.testing.assert_array_equal(reloaded.inpainted_array[140:], expected[140:])
            self.assertTrue(np.all(reloaded.img_array == 255))

    def test_render_only_preserves_manual_edits_on_first_page(self) -> None:
        self._check_render_preserves_manual_edits('01.png')

    def test_render_only_preserves_manual_edits_on_later_page(self) -> None:
        self._check_render_preserves_manual_edits('02.png')

    def test_render_only_waits_for_pending_save_on_clean_page(self) -> None:
        self._check_render_preserves_manual_edits('01.png', pending_save=True)

    def test_render_with_all_modules_disabled_preserves_manual_edits(self) -> None:
        self._check_render_preserves_manual_edits('01.png', render_only=False)

    def test_render_aborts_on_save_failure_and_can_retry(self) -> None:
        writer = self._setup_render_pipeline()
        self.canvas.updateCanvas()
        self.canvas.push_draw_command(InpaintUndoCommand(
            self.canvas, np.full((10, 10, 3), 80, np.uint8),
            np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
        ))
        expected = self.project.inpainted_array.copy()
        with patch.object(self.host.module_manager, 'runImgtransPipeline') as pipeline, \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as project_error, \
                patch('ballontranslator.ui.io_thread.create_error_dialog') as image_error:
            with patch.object(self.project, 'save', side_effect=OSError('Disk full')):
                self.assertFalse(self.host.saveCurrentPage())
                self.assertTrue(writer.wait(5000))
                self.assertTrue(self.canvas.draw_change_unsaved())
                self.assertTrue(self.canvas.projstate_unsaved)
                MainWindow.on_run_imgtrans(self.host, render_only=True)
            project_error.assert_called_once()
            pipeline.assert_not_called()
            self.assertTrue(self.canvas.draw_change_unsaved())
            np.testing.assert_array_equal(self.project.inpainted_array, expected)

            with patch('ballontranslator.ui.io_thread.imwrite', side_effect=OSError('Disk full')):
                MainWindow.on_run_imgtrans(self.host, render_only=True)
            self.assertTrue(image_error.called)
            pipeline.assert_not_called()
            self.assertTrue(self.canvas.projstate_unsaved)
            self.assertTrue(writer.failed_paths)
            np.testing.assert_array_equal(self.project.inpainted_array, expected)

            MainWindow.on_run_imgtrans(self.host, render_only=True)
            pipeline.assert_called_once()
            self.assertFalse(writer.failed_paths)
            self.assertFalse(self.canvas.projstate_unsaved)
            reloaded = ProjImgTrans(self.directory.name)
            reloaded.set_current_img('01.png')
            np.testing.assert_array_equal(reloaded.inpainted_array, expected)

    def test_render_cancels_if_worker_edits_arrive_while_saving(self) -> None:
        writer = self._setup_render_pipeline()
        self.canvas.updateCanvas()
        self.canvas.setProjSaveState(True)
        self.canvas.draw_undo_stack.resetClean()
        command = InpaintUndoCommand(
            self.canvas, np.full((10, 10, 3), 80, np.uint8),
            np.full((10, 10), 255, np.uint8), [10, 150, 20, 160],
        )

        def finish_with_edit(parent: QWidget) -> bool:
            self.assertTrue(writer.wait(5000))
            self.canvas.push_draw_command(command)
            return True

        with patch.object(writer, 'wait_for_saves', side_effect=finish_with_edit), \
                patch.object(self.host.module_manager, 'runImgtransPipeline') as pipeline:
            MainWindow.on_run_imgtrans(self.host, render_only=True)
        pipeline.assert_not_called()
        self.assertTrue(self.canvas.draw_change_unsaved())
        np.testing.assert_array_equal(self.project.inpainted_array[150:160, 10:20], 80)

    def test_render_save_wait_drains_queue_and_releases_dialog(self) -> None:
        image = np.full((8, 8, 3), 80, np.uint8)
        first = os.path.join(self.directory.name, 'saved.png')
        second = os.path.join(self.directory.name, 'queued.png')
        for headless in (False, True):
            with self.subTest(headless=headless):
                writer = ImgSaveThread(self.host)
                drained, release = threading.Event(), threading.Event()
                save = writer._save_img
                dialogs = []

                def progress(*args) -> ProgressMessageBox:
                    dialog = ProgressMessageBox(*args)
                    dialogs.append(weakref.ref(dialog))
                    return dialog

                def finish_later() -> None:
                    save()
                    drained.set()
                    if not release.wait(5):
                        raise TimeoutError('Writer was not released')

                with patch.object(writer, '_save_img', side_effect=finish_later), \
                        patch.object(shared, 'HEADLESS', headless), \
                        patch('ballontranslator.ui.io_thread.ProgressMessageBox', side_effect=progress):
                    try:
                        writer.saveImg(first, image)
                        self.assertTrue(drained.wait(5))
                        writer.saveImg(second, image + 1)
                        if headless:
                            release.set()
                        else:
                            QTimer.singleShot(10, release.set)
                        self.assertTrue(writer.wait_for_saves(self.host))
                        self.assertFalse(writer.im_save_list)
                    finally:
                        release.set()
                        self.assertTrue(writer.wait(5000))
                np.testing.assert_array_equal(imread(first), image)
                np.testing.assert_array_equal(imread(second), image + 1)
                self.assertEqual(len(dialogs), int(not headless))
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                gc.collect()
                self.assertTrue(all(ref() is None for ref in dialogs))
                self.assertEqual(writer.receivers(writer.finished), 0)

    def test_explicit_transform_edits_exit_eraser(self) -> None:
        session = self.panel.formatpanel.text_transform_session
        eraser = self.panel.formatpanel.texteffect_panel.mask_brush_button
        for kind, parameter, value in (
            ('projective', 'rotation_x', '12'),
            ('grid', 'horizontal_divisions', '2'),
        ):
            with self.subTest(kind=kind):
                card = self._add_transform(kind)
                overlay = self.canvas.active_text_transform_control()
                eraser.click()
                self.assertTrue(self.canvas.alpha_mask_edit_session.active)
                card.card_clicked.emit(0)
                self.assertTrue(self.canvas.alpha_mask_edit_session.active)
                card.card_clicked.emit(0)
                self.assertFalse(self.canvas.alpha_mask_edit_session.active)
                self.assertTrue(overlay.isVisible())
                eraser.click()
                control = card.controls[parameter]
                control.editor.setFocus()
                control.editor.selectAll()
                QTest.keyClicks(control.editor, value)
                QTest.keyClick(control.editor, Qt.Key.Key_Return)
                self.assertFalse(self.canvas.alpha_mask_edit_session.active)
                self.assertTrue(overlay.isVisible())
                self.assertEqual(getattr(self.item.blk.fontformat.text_transform[0],
                                         parameter), int(value))
                session.remove_transform(0)

    def test_leaving_text_mode_clears_transform_controls(self) -> None:
        self.project.inpainted_array = self.project.img_array.copy()
        self.canvas.updateCanvas()
        self.host.st_manager = self.manager
        self.host.modeBar = CanvasModeBar(self.host)
        self.host.drawingPanel = Mock()
        self.host.rightComicTransStackPanel = QStackedWidget(self.host)
        self.host.rightComicTransStackPanel.addWidget(QWidget())
        self.host.rightComicTransStackPanel.addWidget(self.panel)
        self.host.rightComicTransStackPanel.setCurrentIndex(1)
        self.host.layout().addWidget(self.host.rightComicTransStackPanel)
        self.host.layout().addWidget(self.host.modeBar)
        self.host.setTextEditMode = MethodType(MainWindow.setTextEditMode, self.host)
        self.host.setTextBlockMode = MethodType(MainWindow.setTextBlockMode, self.host)
        self.host.setPaintMode = MethodType(MainWindow.setPaintMode, self.host)
        self.host.modeBar.textedit_checkchanged.connect(self.host.setTextEditMode)
        self.host.modeBar.paintmode_checkchanged.connect(self.host.setPaintMode)
        self.host.rightComicTransStackPanel.currentChanged.connect(
            MethodType(MainWindow.on_transpanel_changed, self.host)
        )
        checker = self.host.modeBar.texteditChecker
        self.host.resize(1200, 900)
        session = self.panel.formatpanel.text_transform_session
        shape = self.canvas.txtblkShapeControl
        view = self.canvas.gv
        with (
            patch.object(C.pcfg, 'imgtrans_textedit', True),
            patch.object(C.pcfg, 'imgtrans_textblock', False),
            patch.object(C.pcfg, 'imgtrans_paintmode', False),
        ):
            checker.setChecked(True)
            # 修图 is the only way out of 文字: one mode is always on.
            for kind, editing in product(('projective', 'grid'), (False, True)):
                with self.subTest(kind=kind, editing=editing):
                    self.manager._update_selection_panels([self.item])
                    self._add_transform(kind)
                    handle = shape.ctrlblock_group[1]
                    start = view.mapFromScene(
                        handle.mapToScene(handle.visible_rect.center())
                    )
                    before = tuple(self.item.absBoundingRect())
                    if editing:
                        self.item.startEdit()
                        self.assertTrue(self.item.isEditing())
                    QTest.mouseClick(self.host.modeBar.paintChecker, Qt.MouseButton.LeftButton)
                    self.app.processEvents()
                    self.assertFalse(self.canvas.textLayer.isVisible())
                    self.assertFalse(shape.isVisible())
                    self.assertIsNone(shape.blk_item)
                    self.assertIsNone(self.canvas.active_text_transform_control())
                    self.assertFalse(self.item.isEditing())
                    QTest.mouseClick(checker, Qt.MouseButton.LeftButton)
                    self.item.setSelected(True)
                    self.manager._update_selection_panels([self.item])
                    session.remove_transform(0)

    def test_transform_hover_and_deselection_restore_rectangle_owner(self) -> None:
        other = self.manager.addTextBlock(TextBlock(
            [320, 0, 400, 100], _bounding_rect=[320, 0, 80, 100],
            translation='Other block', fontformat=FontFormat(font_size=18),
        ))
        session = self.panel.formatpanel.text_transform_session
        shape = self.canvas.txtblkShapeControl
        for kind in ('projective', 'grid'):
            with self.subTest(kind=kind):
                self._add_transform(kind)
                for hovered in (self.item, other, self.item, other):
                    self.manager.onTextBlkItemHoverEnter(hovered.idx)
                    self.assertIs(shape.blk_item, hovered)
                    self.assertTrue(shape.isVisible())
                    self.assertIs(self.canvas.active_transform_control_item(), self.item)
                session.select_transform(-1)
                self.assertIsNone(self.canvas.active_text_transform_control())
                self.assertIs(shape.blk_item, self.item)
                self.assertTrue(shape.isVisible())
                session.remove_transform(0)

    def test_failed_export_does_not_rebuild_suspended_grid(self) -> None:
        self.project.inpainted_array = self.project.img_array.copy()
        self.canvas.updateCanvas()
        self._add_transform('grid')
        self.item.startEdit()
        self.assertTrue(self.item.isEditing())
        with (
            patch.object(self.canvas, 'render', side_effect=RuntimeError('export failed')),
            patch.object(grid_control, 'GridControlPointItem',
                         wraps=grid_control.GridControlPointItem) as handles,
        ):
            with self.assertRaisesRegex(RuntimeError, 'export failed'):
                self.canvas.render_result_img()
            handles.assert_not_called()
        self.assertTrue(self.canvas.txtblkShapeControl.isVisible())
        self.assertFalse(self.canvas.txtblkGridControl.isVisible())
        self.assertEqual(self.panel.formatpanel.text_transform_session.selected_index, 0)
        self.item.startEdit()
        self.item.endEdit()
        self.assertTrue(self.canvas.txtblkGridControl.isVisible())

    def test_rectangle_press_batches_multi_selection_refresh(self) -> None:
        items = [self.item]
        for index in range(1, 40):
            items.append(self.manager.addTextBlock(TextBlock(
                [20 * index, 0, 20 * index + 150, 80],
                _bounding_rect=[20 * index, 0, 150, 80],
                translation='Some comic text', fontformat=FontFormat(font_size=18),
            )))
        self.manager.set_blkitems_selection(True, items)
        shape = self.canvas.txtblkShapeControl
        shape.setBlkItem(self.item)
        view = self.canvas.gv
        view.setFocus()
        self.app.processEvents()
        handle = shape.ctrlblock_group[0]
        point = view.mapFromScene(handle.mapToScene(handle.visible_rect.center()))
        with patch.object(self.manager, '_update_selection_panels',
                          wraps=self.manager._update_selection_panels) as refresh:
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier, point)
            self.assertEqual(self.canvas.selected_text_items(), [self.item])
            self.assertLessEqual(refresh.call_count, 2)

    def _drop_text(self, edit: SourceTextEdit, position: int, text: str) -> None:
        cursor = QTextCursor(edit.document())
        cursor.setPosition(position)
        point = edit.cursorRect(cursor).center()
        mime = QMimeData()
        mime.setText(text)
        enter = QDragEnterEvent(
            point, Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        self.app.sendEvent(edit.viewport(), enter)
        event = QDropEvent(
            QPointF(point), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        self.app.sendEvent(edit.viewport(), event)
        self.assertTrue(event.isAccepted())

    def test_unfocused_drops_are_saved_and_undoable(self) -> None:
        for source in (False, True):
            with self.subTest(source=source):
                edit = self._edit(source)
                before = edit.toPlainText()
                self.canvas.gv.setFocus()
                self.app.processEvents()
                self.assertFalse(edit.hasFocus())
                self._save_page()
                count = self.canvas.text_undo_stack.count()
                self._drop_text(edit, 0, '\U0001f600new\n')
                after = '\U0001f600new\n' + before
                self.assertEqual(edit.toPlainText(), after)
                self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
                self.assertTrue(self.canvas.projstate_unsaved)
                if not source:
                    self.assertEqual(self.item.toPlainText(), after)
                self.canvas.undo_textedit()
                self.assertEqual(edit.toPlainText(), before)
                self.assertFalse(self.canvas.projstate_unsaved)
                if not source:
                    self.assertEqual(self.item.toPlainText(), before)
                self.canvas.redo_textedit()
                self._save_page()
                reopened = ProjImgTrans(self.directory.name).pages['01.png'][0]
                saved = reopened.get_text() if source else reopened.translation
                self.assertEqual(saved, after)

    def test_internal_drops_keep_paired_undo_and_redo_synchronized(self) -> None:
        def move_selection(edit: QTextEdit, event: QDropEvent) -> None:
            target = QTextCursor(edit.document())
            target.movePosition(QTextCursor.MoveOperation.End)
            target.beginEditBlock()
            edit.textCursor().removeSelectedText()
            edit.setTextCursor(target)
            edit.insertFromMimeData(event.mimeData())
            target.endEditBlock()
            event.acceptProposedAction()

        edit = self._edit()
        for before, after in (('abcd', 'bcda'), ('aaaa', 'aaaa')):
            with self.subTest(before=before):
                previous = edit.toPlainText()
                edit.selectAll()
                edit.insertPlainText(before)
                cursor = edit.textCursor()
                cursor.setPosition(0)
                cursor.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
                edit.setTextCursor(cursor)
                # Offscreen Qt cannot start native drags; retain its grouped move.
                with patch.object(QTextEdit, 'dropEvent', move_selection):
                    self._drop_text(edit, len(before), before[0])
                for operation, expected in (
                    (self.canvas.undo_textedit, before),
                    (self.canvas.undo_textedit, previous),
                    (self.canvas.redo_textedit, before),
                    (self.canvas.redo_textedit, after),
                ):
                    operation()
                    self.assertEqual(edit.toPlainText(), expected)
                    self.assertEqual(self.item.toPlainText(), expected)

    def test_repeated_text_drop_preserves_inline_formatting(self) -> None:
        edit = self._edit()
        edit.selectAll()
        edit.insertPlainText('aabb')
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.setPosition(1)
        cursor.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        self.item.setTextCursor(cursor)
        self.item.setFontColor((255, 0, 0), set_selected=True)
        self.item.endEdit()
        edit.setFocus()
        self.app.processEvents()
        self._drop_text(edit, 1, 'a')
        self.assertEqual(self.item.toPlainText(), 'aaabb')
        for position, color in enumerate(('black', 'black', 'red', 'black', 'black')):
            cursor.setPosition(position)
            cursor.setPosition(position + 1, QTextCursor.MoveMode.KeepAnchor)
            self.assertEqual(cursor.charFormat().foreground().color(), QColor(color))

    def test_replacement_color_is_saved_when_undo_branch_is_replaced(self) -> None:
        self.item.setFontColor((255, 0, 0))
        self._save_page()
        self.canvas.undo()
        self.item.setFontColor((0, 0, 255))
        self.assertTrue(self.canvas.text_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)
        self._revisit_page()
        self.assertEqual(self.item.get_fontformat().frgb, [0, 0, 255])
        reopened = ProjImgTrans(self.directory.name)
        self.assertIn('#0000ff', reopened.pages['01.png'][0].rich_text)

    def test_deleted_newline_is_saved_after_undo_and_replacement_edit(self) -> None:
        self.item.setFontColor((255, 0, 0))
        self._save_page()
        self.canvas.undo()
        edit = self._edit()
        cursor = edit.textCursor()
        cursor.setPosition(5)
        edit.setTextCursor(cursor)
        QTest.keyClick(edit, Qt.Key.Key_Delete)
        self.assertEqual(self.item.toPlainText(), 'Helloworld')
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Helloworld')
        reopened = ProjImgTrans(self.directory.name)
        self.assertEqual(reopened.pages['01.png'][0].translation, 'Helloworld')

    def test_editor_shortcuts_update_save_state_and_redo_to_saved_state(self) -> None:
        self.item.setFontColor((255, 0, 0))
        self._save_page()
        edit = self._edit()
        QTest.keyClick(edit, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertTrue(self.canvas.projstate_unsaved)
        self.assertTrue(self.canvas.text_change_unsaved())
        QTest.keyClick(edit, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(self.canvas.projstate_unsaved)
        self.assertFalse(self.canvas.text_change_unsaved())

    def test_merged_typing_after_save_stays_dirty_through_undo_and_redo(self) -> None:
        for source in (False, True):
            with self.subTest(source=source):
                edit = self._edit(source)
                edit.moveCursor(QTextCursor.MoveOperation.End)
                QTest.keyClicks(edit, 'abc')
                self._save_page()
                command_count = self.canvas.text_undo_stack.count()
                QTest.keyClicks(edit, 'd')
                self.assertEqual(self.canvas.text_undo_stack.count(), command_count)
                self.assertTrue(self.canvas.text_change_unsaved())
                self.assertTrue(self.canvas.projstate_unsaved)
                self.canvas.undo_textedit()
                self.assertTrue(self.canvas.projstate_unsaved)
                self.canvas.redo_textedit()
                self.assertTrue(self.canvas.projstate_unsaved)
                self._save_page()
                self.assertFalse(self.canvas.text_change_unsaved())

    def test_merged_typing_can_undo_to_an_earlier_saved_state(self) -> None:
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        self.canvas.undo()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworld')
        self.assertFalse(self.canvas.text_change_unsaved())
        self.assertFalse(self.canvas.projstate_unsaved)

    def test_canvas_typing_after_save_is_saved_on_page_change(self) -> None:
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        self.canvas.gv.setFocus()
        self.app.processEvents()
        QTest.keyClicks(self.canvas.gv.viewport(), 'abc')
        self._save_page()
        QTest.keyClicks(self.canvas.gv.viewport(), 'd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworldabcd')

    def test_typing_after_whole_style_reset_is_saved_and_undoable(self) -> None:
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        QTest.keyClick(edit, Qt.Key.Key_Return)
        QTest.keyClicks(edit, 'xyz')
        self.host.setFocus()
        self.app.processEvents()
        self.manager.apply_fontformat(FontFormat(font_size=26))
        self._save_page()
        edit = self._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self.canvas.undo_textedit()
        self.assertEqual(edit.toPlainText(), 'Hello\nworldabc\nxyz')
        self.assertFalse(self.canvas.text_change_unsaved())
        self.canvas.redo_textedit()
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworldabc\nxyzd')

    def test_canvas_typing_after_style_undo_restores_document_history_baseline(self) -> None:
        self.item.startEdit()
        self.canvas.gv.setFocus()
        self.app.processEvents()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        QTest.keyClicks(self.canvas.gv.viewport(), 'abc')
        self.item.endEdit(keep_focus=False)
        self.host.setFocus()
        self.app.processEvents()
        before_style = self.canvas.text_undo_stack.count()
        self.manager.apply_fontformat(FontFormat(font_size=26))
        self.assertEqual(self.canvas.text_undo_stack.count(), before_style + 1)
        self.item.startEdit()
        self.canvas.gv.setFocus()
        self.app.processEvents()
        self.canvas.undo()
        self.assertEqual(self.canvas.text_undo_stack.count(), before_style + 1)
        self.assertEqual(self.canvas.text_undo_stack.index(), before_style)
        self.canvas.redo()
        self.assertEqual(self.canvas.text_undo_stack.index(), before_style + 1)
        self.canvas.undo()
        self._save_page()
        self.item.startEdit()
        self.canvas.gv.setFocus()
        self.app.processEvents()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.item.setTextCursor(cursor)
        QTest.keyClicks(self.canvas.gv.viewport(), 'd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self._revisit_page()
        self.assertEqual(self.item.toPlainText(), 'Hello\nworldabcd')

    def test_block_inpaint_replay_saves_pixels_and_survives_drawing_history_clear(self) -> None:
        self.project.mask_array = np.zeros((200, 400), np.uint8)
        self.project.inpainted_array = np.full_like(self.project.img_array, 255)
        self.item.blk.region_inpaint_dict = {
            'inpaint_rect': [0, 0, 10, 10],
            'inpainted': np.zeros((10, 10, 3), np.uint8),
            'mask': np.full((10, 10), 255, np.uint8),
        }
        self.canvas.push_text_command(RunBlkTransCommand(
            self.canvas, [self.item], self.manager.pairwidget_list, 3,
        ))
        self._save_page()
        self.canvas.undo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertEqual(self.project.inpainted_array[0, 0, 0], 255)
        self.assertEqual(self.project.mask_array[0, 0], 0)
        MainWindow.conditional_save(self.host)
        self.assertFalse(self.host.saveCurrentPage.call_args.kwargs['save_rst_only'])
        self.canvas.clear_draw_stack()
        self.canvas.redo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertEqual(self.project.inpainted_array[0, 0, 0], 0)
        self.assertEqual(self.project.mask_array[0, 0], 255)
        command_ref = weakref.ref(self.canvas.text_undo_stack.command(0))
        self.canvas.clear_text_stack()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        self.assertIsNone(command_ref())

    def test_merged_typing_below_another_canvas_command_invalidates_saved_state(self) -> None:
        edit = self._edit(source=True)
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        self._save_page()
        self.item.setFontColor((255, 0, 0))
        QTest.keyClicks(edit, 'd')
        self.canvas.undo()
        self.assertEqual(edit.toPlainText(), 'sourceabcd')
        self.assertTrue(self.canvas.text_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)

    def test_text_deletion_pixel_restore_stays_dirty_outside_draw_history(self) -> None:
        self.project.mask_array = np.full((200, 400), 255, np.uint8)
        self.project.inpainted_array = np.zeros_like(self.project.img_array)
        self.manager.onDeleteBlkItems(1)
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertEqual(self.project.mask_array[10, 10], 0)
        self._save_page()
        self.canvas.undo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)
        self.assertEqual(self.project.mask_array[10, 10], 255)
        MainWindow.conditional_save(self.host)
        self.assertFalse(self.host.saveCurrentPage.call_args.kwargs['save_rst_only'])
        self.canvas.redo()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.assertTrue(self.canvas.projstate_unsaved)

    def test_empty_history_shortcuts_do_not_dirty_saved_state(self) -> None:
        for mode in (0, 1):
            self.canvas.editor_index = mode
            self.canvas.undo()
            self.canvas.redo()
        self.canvas.undo_textedit()
        self.canvas.redo_textedit()
        self.assertFalse(self.canvas.projstate_unsaved)
        self.assertFalse(self.canvas.text_change_unsaved())
        self.assertFalse(self.canvas.draw_change_unsaved())

    def test_drawing_branch_is_dirty_and_history_clear_preserves_unsaved_edits(self) -> None:
        self.canvas.editor_index = 0
        image = QImage(5, 5, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(QColor('red'))
        self.canvas.push_draw_command(StrokeItemUndoCommand(
            self.canvas.drawingLayer, (0, 0, 5, 5), image,
        ))
        self._save_page()
        self.canvas.undo()
        self.canvas.redo()
        self.assertFalse(self.canvas.projstate_unsaved)
        self.canvas.undo()
        self.canvas.push_draw_command(StrokeItemUndoCommand(
            self.canvas.drawingLayer, (10, 10, 5, 5), image,
        ))
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.canvas.clear_draw_stack()
        self.assertTrue(self.canvas.draw_change_unsaved())
        self.canvas.editor_index = 1
        self.item.setFontColor((0, 255, 0))
        self.canvas.clear_text_stack()
        self.assertTrue(self.canvas.text_change_unsaved())
        self.canvas.clear_undostack(update_saved_step=True)
        self.assertFalse(self.canvas.draw_change_unsaved())
        self.assertFalse(self.canvas.text_change_unsaved())


if __name__ == '__main__':
    unittest.main()
