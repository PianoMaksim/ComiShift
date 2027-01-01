"""First-translation geometry with the real scene, paired editors and page state."""

from qtpy.QtCore import Qt
from qtpy.QtTest import QTest

import tests.test_selected_run as selected
from tests._qt_fonts import CJK_FONT
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.selected_run import SelectionRun
from ballontranslator.utils import shared
from ballontranslator.utils.fontformat import TextAlignment
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class DrawnGeometryTests(selected.DrawnCase):
    def setUp(self) -> None:
        super().setUp()
        t = self.t
        t.host.textPanel = t.panel
        t.item.setSelected(False)
        t.manager._update_selection_panels([])
        t.item.setVertical(True)
        t.app.processEvents()

    def _translate_and_undo(self, item) -> None:
        t = self.t
        frame = item.absBoundingRect(qrect=True)
        count = t.canvas.text_undo_stack.index()
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        self.assertIn(item.idx, run.drawn)
        self.assertEqual(run.drawn[item.idx], frame.getCoords())
        self.assertEqual(run.blocks[0].xyxy, self.source.xyxy)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertTrue(item.fontformat.vertical)
        self.assertTrue(frame.adjusted(-1, -1, 1, 1).contains(item.absBoundingRect(qrect=True)))
        self.assertEqual(item.toPlainText(), 'new translation')
        self.assertEqual(t.canvas.text_undo_stack.index(), count + 1)
        t.canvas.undo()
        t.app.processEvents()
        self.assertEqual(item.toPlainText(), '')
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        self.assertIn(item.idx, SelectionRun.capture(t.host, [item], 2).drawn)
        t.canvas.redo()
        t.app.processEvents()
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.toPlainText(), 'new translation')

    def _style_then_translate(self, *, colour=None, points=None, bold: bool = False,
                              italic: bool = False, family: str = '') -> None:
        t = self.t
        item = self.case._draw()
        t.manager._update_selection_panels([item])
        panel = t.panel.formatpanel
        if family:
            self.assertNotEqual(item.get_fontformat().font_family, family)
            panel.update_font_entries([shared.FONT_REGISTRY.picker_entry_for_family(family)])
            panel.familybox.setCurrentIndex(0)
            panel.familybox.activated.emit(0)
        if bold:
            panel.boldButton.click()
        if italic:
            panel.formatBtnGroup.italicBtn.click()
        if colour is not None:
            item.setFontColor(colour)
        if points is not None:
            item.setFontSize(points)
        t.app.processEvents()
        original = item.get_fontformat()

        def check_font() -> None:
            actual = item.get_fontformat()
            for name in ('frgb', 'font_family', 'font_weight', 'italic'):
                self.assertEqual(getattr(actual, name), getattr(original, name), name)

        if bold:
            self.assertGreaterEqual(original.font_weight, 600)
        if italic:
            self.assertTrue(original.italic)
        if family:
            self.assertEqual(original.font_family, family)
        frame = item.absBoundingRect(qrect=True)
        count = t.canvas.text_undo_stack.index()
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        self.assertNotIn(item.idx, run.drawn)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertEqual(t.canvas.text_undo_stack.index(), count + 1)
        for replay in (False, True):
            if replay:
                t.canvas.redo()
                t.app.processEvents()
            self.assertTrue(item.fontformat.vertical)
            self.assertEqual(item.toPlainText(), 'new translation')
            self.assertTrue(frame.adjusted(-1, -1, 1, 1).contains(item.absBoundingRect(qrect=True)))
            t.manager._update_selection_panels([])
            t.app.processEvents()
            self.assertTrue(item.fontformat.vertical)
            check_font()
            self.assertEqual(item.fontformat.frgb, original.frgb)
            size = item.get_fontformat().font_size
            if points is None and colour is not None:
                self.assertGreater(size, original.font_size)
            if points == 9:
                self.assertAlmostEqual(size, original.font_size, delta=.05)
            if points == 30:
                self.assertLess(size, original.font_size)
            t.manager._update_selection_panels([item])
            t.canvas.undo()
            t.app.processEvents()
            t.manager._update_selection_panels([])
            self.assertEqual(item.toPlainText(), '')
            self.assertEqual(item.absBoundingRect(qrect=True), frame)
            check_font()
            self.assertAlmostEqual(item.get_fontformat().font_size, original.font_size, delta=.05)
            self.assertFalse(item.fontformat.vertical)
            t.manager._update_selection_panels([item])

    def test_colour_only_keeps_ink_and_uses_page_direction(self) -> None:
        self.t.panel.formatpanel.global_format.font_size = 9
        self._style_then_translate(colour=[199, 4, 23])

    def test_small_manual_size_is_not_enlarged_to_page_median(self) -> None:
        self._style_then_translate(points=9)

    def test_large_size_can_shrink_without_losing_colour(self) -> None:
        self._style_then_translate(colour=[21, 30, 142], points=30)

    def test_bold_keeps_weight_and_uses_page_direction(self) -> None:
        self._style_then_translate(bold=True)

    def test_italic_keeps_slant_and_uses_page_direction(self) -> None:
        self._style_then_translate(italic=True)

    def test_family_keeps_face_and_uses_page_direction(self) -> None:
        self._style_then_translate(family=CJK_FONT)

    def test_combined_font_edits_keep_colour_and_size_limit(self) -> None:
        self._style_then_translate(family=CJK_FONT, bold=True, italic=True, colour=[12, 34, 56], points=9)

    def test_bold_does_not_override_explicit_vertical_on_horizontal_page(self) -> None:
        t = self.t
        t.item.setVertical(False)
        item = self.case._draw(width=80, height=170)
        t.manager._update_selection_panels([item])
        panel = t.panel.formatpanel
        panel.boldButton.click()
        panel.verticalChecker.click()
        t.app.processEvents()
        self.assertTrue(item.fontformat.vertical)
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertEqual(item.toPlainText(), 'new translation')
        self.assertTrue(item.fontformat.vertical)
        self.assertGreaterEqual(item.get_fontformat().font_weight, 600)

    def test_manual_right_alignment_survives_first_translation_on_vertical_page(self) -> None:
        t = self.t
        item = self.case._draw()
        t.manager._update_selection_panels([item])
        t.panel.formatpanel.alignBtnGroup.alignRightChecker.click()
        t.app.processEvents()
        self.assertEqual(item.fontformat.alignment, TextAlignment.Right)
        run, _ = self.case._dispatch([item], mode=1)
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertEqual(item.toPlainText(), 'new translation')
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.fontformat.alignment, TextAlignment.Right)
        t._save_page()
        saved = ProjImgTrans(t.directory.name).pages['01.png'][item.idx]
        self.assertEqual(saved.alignment, TextAlignment.Right)

    def test_manual_spacing_and_colour_survive_page_fitting(self) -> None:
        t = self.t
        item = self.case._draw()
        frame = item.absBoundingRect(qrect=True)
        item.setLetterSpacing(1.45)
        item.setFontColor([73, 45, 6])
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        self.assertAlmostEqual(item.fontformat.letter_spacing, 1.45)
        self.assertEqual(item.get_fontformat().frgb, [73, 45, 6])

    def test_styled_frame_fits_after_saving_and_reopening_with_new_defaults(self) -> None:
        t = self.t
        item = self.case._draw()
        frame = item.absBoundingRect(qrect=True)
        item.setLineSpacing(1.4)
        item.setFontColor([179, 15, 6])
        item.setStrokeWidth(.15)
        t._save_page()
        t.panel.formatpanel.global_format.font_size = 30
        t.project.pages['01.png'] = ProjImgTrans(t.directory.name).pages['01.png']
        t.manager.updateSceneTextitems()
        t.project.img_array[50:65, 340:350] = 0
        item = t.manager.textblk_item_list[-1]
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        run.blocks[0].translation = '这是一句比较长的中文译文用来检查排版'
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        self.assertEqual(item.get_fontformat().frgb, [179, 15, 6])
        self.assertAlmostEqual(item.fontformat.line_spacing, 1.4)
        self.assertAlmostEqual(item.fontformat.stroke_width, .15)
        t.canvas.undo()
        self.assertFalse(item.toPlainText())
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        t.canvas.redo()
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.absBoundingRect(qrect=True), frame)

    def test_typing_size_in_panel_keeps_the_empty_ocr_region(self) -> None:
        t = self.t
        item = self.case._draw()
        item.setSelected(True)
        t.manager._update_selection_panels([item])
        panel = t.panel.formatpanel
        panel.show()
        self.addCleanup(panel.hide)
        frame = item.absBoundingRect(qrect=True)
        edit = panel.fontsizebox.fcombobox
        edit.setFocus()
        t.app.processEvents()
        edit.lineEdit().selectAll()
        QTest.keyClicks(edit.lineEdit(), '12')
        QTest.keyClick(edit.lineEdit(), Qt.Key.Key_Return)
        t.app.processEvents()
        self.assertAlmostEqual(item.get_fontformat().font_size, 12, delta=.05)
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        t.manager._update_selection_panels([])
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.toPlainText(), 'new translation')
        self.assertAlmostEqual(item.get_fontformat().font_size, 12, delta=.05)
        self.assertEqual(item.absBoundingRect(qrect=True), frame)

    def test_move_from_blank_to_text_uses_live_frame(self) -> None:
        item = self.case._draw(180, 20)
        item.moveBy(126, 4)
        self._translate_and_undo(item)

    def test_moved_onto_blank_skips_all_models(self) -> None:
        item = self.case._draw()
        item.moveBy(-130, 0)
        for restyled in (False, True):
            if restyled:
                item.setLetterSpacing(1.4)
            with self.subTest(restyled=restyled):
                before = self.case._state()
                run, modules = self.case._dispatch([item])
                self.assertEqual(run.skipped, [item.idx])
                self.assertEqual(modules, [])
                self.assertEqual(self.case.calls, [])
                self.detector.detect.assert_not_called()
                self.assertEqual(before, self.case._state())

    def test_dragging_edge_keeps_first_layout_and_undo_returns_to_resized_frame(self) -> None:
        item = self.case._draw()
        item.startReshape()
        item.setRect(item.absBoundingRect(qrect=True).adjusted(-4, 0, 4, 10))
        item.endReshape()
        self._translate_and_undo(item)

    def test_switching_pages_then_returning_keeps_default_empty_frame(self) -> None:
        t = self.t
        self.case._draw()
        t._save_page()
        for page in ('02.png', '01.png'):
            t.project.set_current_img(page)
            t.manager.updateSceneTextitems()
        t.project.img_array[50:65, 340:350] = 0
        self._translate_and_undo(t.manager.textblk_item_list[-1])

    def test_reload_distinguishes_default_styled_and_measured_items(self) -> None:
        t = self.t
        self.case._draw()
        styled = self.case._draw(180, 20)
        styled.setLetterSpacing(1.6)
        measured = self.case._draw(90, 20)
        measured.blk.det_model = 'koharu'
        t._save_page()
        saved = ProjImgTrans(t.directory.name)
        t.project.pages['01.png'] = saved.pages['01.png']
        t.manager.updateSceneTextitems()
        default, styled, measured = t.manager.textblk_item_list[-3:]
        self.assertAlmostEqual(styled.fontformat.letter_spacing, 1.6)
        run = SelectionRun.capture(t.host, [default, styled, measured], 2)
        self.assertEqual(list(run.drawn), [default.idx])
        self.assertEqual(list(run.styled_drawn), [styled.idx])
        self.assertNotIn(measured.idx, run.hand_regions)
        self._translate_and_undo(default)
