"""Whole-style history through the real canvas, translation editor and page saves."""

import unittest
from unittest.mock import patch

import numpy as np
import tests.test_selected_run as selected
from qtpy.QtGui import QTextCursor
from qtpy.QtTest import QTest

from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.utils import config
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.io_utils import imread
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class TextStyleHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        selected.SelectedRunTests.setUpClass()

    def setUp(self) -> None:
        self.case = selected.SelectedRunTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.t = self.case.t
        self.editor = self.t.manager.pairwidget_list[0].e_trans

    def _check_text(self, text: str) -> None:
        self.assertEqual(self.t.item.toPlainText(), text)
        self.assertEqual(self.editor.toPlainText(), text)

    def test_sidebar_edits_on_both_sides_of_style_keep_separate_undo_steps(self) -> None:
        t = self.t
        old = t.item.toPlainText()
        edit = t._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'first')
        t.host.setFocus()
        t.manager.apply_fontformat(FontFormat(font_size=28, vertical=True))
        edit = t._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'second')
        self.assertEqual(t.canvas.text_undo_stack.count(), 3)
        for _ in range(2):
            t.canvas.undo_textedit()
            self._check_text(old + 'first')
            self.assertTrue(t.item.fontformat.vertical)
            t.canvas.undo_textedit()
            self._check_text(old + 'first')
            self.assertFalse(t.item.fontformat.vertical)
            self.assertTrue(t.canvas.projstate_unsaved)
            t.canvas.undo_textedit()
            self._check_text(old)
            self.assertFalse(t.canvas.projstate_unsaved)
            t.canvas.redo_textedit()
            self._check_text(old + 'first')
            t.canvas.redo_textedit()
            self._check_text(old + 'first')
            t.canvas.redo_textedit()
            self._check_text(old + 'firstsecond')
        with patch.object(t.host, 'saveCurrentPage', wraps=t.host.saveCurrentPage):
            t._revisit_page()
        self.assertEqual(t.item.toPlainText(), old + 'firstsecond')

    def test_canvas_typing_before_style_restores_saved_text_and_redoes(self) -> None:
        t = self.t
        old = t.item.toPlainText()
        t.item.startEdit()
        t.canvas.gv.setFocus()
        t.app.processEvents()
        cursor = t.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        t.item.setTextCursor(cursor)
        QTest.keyClicks(t.canvas.gv.viewport(), 'x')
        t.manager.apply_fontformat(FontFormat(font_size=30))
        self.assertEqual(t.canvas.text_undo_stack.count(), 2)
        t.canvas.undo()
        self._check_text(old + 'x')
        t.canvas.undo()
        self._check_text(old)
        self.assertFalse(t.canvas.projstate_unsaved)
        t.canvas.redo()
        t.canvas.redo()
        self._check_text(old + 'x')
        self.assertTrue(t.canvas.projstate_unsaved)

    def test_style_restores_local_colour_and_earlier_bold_across_writing_modes(self) -> None:
        t = self.t
        original = t.item.toHtml()
        t.panel.formatpanel.boldButton.click()
        bold = t.item.toHtml()
        self.assertNotEqual(bold, original)
        t.item.startEdit()
        t.item.setTextCursor(t.item.document().find('world'))
        t.item.setFontColor((255, 0, 0), set_selected=True)
        t.item.endEdit()
        coloured = t.item.toHtml()
        self.assertNotEqual(coloured, bold)
        style = FontFormat(font_size=26, vertical=True, letter_spacing=1.2, frgb=[0, 0, 255])
        t.manager.apply_fontformat(style)
        styled = t.item.toHtml()
        self.assertNotEqual(styled, coloured)
        style.font_size = 50
        for expected in (coloured, bold, original):
            t.canvas.undo()
            self.assertEqual(t.item.toHtml(), expected)
        self.assertFalse(t.canvas.projstate_unsaved)
        for expected in (bold, coloured, styled):
            t.canvas.redo()
            self.assertEqual(t.item.toHtml(), expected)
        self.assertEqual(t.item.fontformat.font_size, 26)

    def test_style_after_selected_translation_keeps_text_and_pixel_history_together(self) -> None:
        t = self.t
        before = self.case._state()[:-1]
        MainWindow.on_blktrans_finished(t.host, self.case._process())
        translated = self.case._state()[:-1]
        self._check_text('new translation')
        t.manager.apply_fontformat(FontFormat(font_size=32))
        self.assertEqual(t.canvas.text_undo_stack.count(), 2)
        styled = self.case._state()
        t.canvas.undo()
        self.assertEqual(self.case._state()[:-1], translated)
        t.canvas.undo()
        self.assertEqual(self.case._state()[:-1], before)
        t.canvas.redo()
        self.assertEqual(self.case._state()[:-1], translated)
        t.canvas.redo()
        self.assertEqual(self.case._state(), styled)

    def test_saved_bubble_style_can_undo_past_layout_and_save_the_earlier_text(self) -> None:
        t = self.t
        frame = t.item.absBoundingRect(qrect=True)
        shape = BubbleShape.rectangle(frame.getRect())
        t.item.set_bubble_shape(shape, True, frame)
        old = t.item.toPlainText()
        edit = t._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'abc')
        t.canvas.gv.setFocus()
        typed = t.item.toHtml()
        with patch.object(config.pcfg, 'let_fntsize_flag', 0):
            t.manager.onAutoLayoutTextblks()
        fitted = t.item.toHtml()
        t.manager.apply_fontformat(FontFormat(font_size=32, vertical=True))
        t._save_page()
        t.canvas.undo()
        self.assertEqual(t.item.toHtml(), fitted)
        self.assertTrue(t.canvas.projstate_unsaved)
        t.canvas.undo()
        self.assertEqual(t.item.toHtml(), typed)
        t.canvas.undo()
        self._check_text(old)
        self.assertTrue(t.canvas.projstate_unsaved)
        self.assertTrue(t.host.conditional_save())
        saved = ProjImgTrans(t.directory.name).pages['01.png'][0]
        self.assertEqual(saved.translation, old)
        self.assertEqual(saved.bubble_shape, shape)
        self.assertTrue(saved.bubble_layout)
        self.assertFalse(saved.vertical)

    def _check_style_after_deselect(self, *, redo: bool) -> None:
        t = self.t
        t.canvas.updateCanvas()
        t.item.setSelected(True)
        t.app.processEvents()
        self.assertIs(t.manager.formatpanel.textblk_item, t.item)

        def effects(fmt: FontFormat) -> tuple:
            return fmt.stroke_width, tuple(fmt.srgb), fmt.opacity

        before = effects(t.item.fontformat)
        original = t.canvas.render_result_img()
        style = FontFormat(font_size=24, stroke_width=.2, srgb=[18, 92, 205], opacity=.5)
        t.manager.apply_fontformat(style)
        t.app.processEvents()
        styled = t.canvas.render_result_img()
        self.assertNotEqual(original, styled)
        self.assertEqual(effects(t.item.fontformat), effects(style))

        t.canvas.undo_textedit()
        t.app.processEvents()
        if redo:
            t.canvas.redo_textedit()
            t.app.processEvents()
        expected = effects(style) if redo else before
        image = styled if redo else original
        self.assertEqual(effects(t.item.fontformat), expected)
        self.assertEqual(t.canvas.render_result_img(), image)
        t.canvas.gv.setFocus()
        t.canvas.clearSelection()
        t.app.processEvents()
        self.assertIsNone(t.manager.formatpanel.textblk_item)
        self.assertEqual(effects(t.item.fontformat), expected)
        self.assertEqual(t.canvas.render_result_img(), image)
        self.assertEqual(t.canvas.projstate_unsaved, redo)
        self.assertEqual(t.canvas.text_undo_stack.count(), 1)
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        saved = ProjImgTrans(t.directory.name).pages['01.png'][0]
        self.assertEqual(effects(saved.fontformat), expected)
        np.testing.assert_array_equal(
            imread(t.project.get_result_path('01.png')), pixmap2ndarray(image, keep_alpha=False),
        )

    def test_style_undo_survives_deselection_and_save(self) -> None:
        self._check_style_after_deselect(redo=False)

    def test_style_redo_survives_deselection_and_save(self) -> None:
        self._check_style_after_deselect(redo=True)

    def test_style_undo_restores_detection_inside_larger_frame(self) -> None:
        t = self.t
        detected = [38, 26, 142, 80]
        t.item.blk.xyxy = detected.copy()
        frame = t.item.absBoundingRect()
        t.manager.apply_fontformat(FontFormat(font_size=32, vertical=True))
        t.canvas.undo_textedit()
        self.assertEqual(t.item.absBoundingRect(), frame)
        self.assertEqual(t.item.blk.xyxy, detected)

    def test_empty_frame_recovers_insertion_format_and_previous_deletion(self) -> None:
        t = self.t
        old = t.item.toPlainText()
        edit = t._edit()
        edit.selectAll()
        edit.textCursor().removeSelectedText()
        self._check_text('')
        before = t.item.document().firstBlock().charFormat()
        t.manager.apply_fontformat(FontFormat(font_size=32, italic=True))
        after = t.item.document().firstBlock().charFormat()
        self.assertNotEqual(before, after)
        t.canvas.undo_textedit()
        self._check_text('')
        self.assertEqual(t.item.document().firstBlock().charFormat(), before)
        t.canvas.undo_textedit()
        self._check_text(old)
        t.canvas.redo_textedit()
        t.canvas.redo_textedit()
        self._check_text('')
        self.assertEqual(t.item.document().firstBlock().charFormat(), after)
