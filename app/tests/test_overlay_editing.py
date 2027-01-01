"""User edits of detected vertical artwork lettering and narration panels."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import tests.test_bubble_editing as fixture
from tests._qt_fonts import CJK_FONT

from qtpy.QtCore import QRectF

from ballontranslator.ui.text_engine.bubble_layout import _ink_fits, fit_text_in_shape
from ballontranslator.ui.text_engine.editing.commands import MoveBlkItemsCommand
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import FontFormat, TextAlignment, VerticalAlignment
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class OverlayEditingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture.BubbleEditingTests.setUpClass()

    def setUp(self) -> None:
        t = self.t = fixture.BubbleEditingTests()
        self.addCleanup(t.doCleanups)
        t.setUp()
        self.addCleanup(t.tearDown)
        self.enterContext(patch.object(pcfg, 'let_fntsize_flag', 0))
        self.panel = t.panel.formatpanel

    def add_item(self, *, panel: bool = False) -> TextBlkItem:
        t = self.t
        frame = [10, 20, 330, 200] if panel else [10, 20, 240, 370]
        block = TextBlock(
            [10, 20, 10 + frame[2], 20 + frame[3]], _bounding_rect=frame,
            translation=('从那以后过了三年，\n他再也没有回到过这座城市。\n只有雨声还和从前一样。'
                         if panel else '春夏秋\n闲云潭影日悠悠物换星移几度秋'),
            det_model='koharu', label='text', src_is_vertical=True,
            plain_text_panel=panel, panel_column_pitch=60. if panel else 0.,
            overlay_columns=[] if panel else [[198, 28, 239, 139], [111, 51, 151, 205], [26, 24, 65, 382]],
            overlay_marks=[] if panel else [[242, 36, 246, 44]],
            _detected_font_size=28., text_layout_version=1,
            fontformat=FontFormat(font_family=CJK_FONT, font_size=28., vertical=True,
                                  alignment=TextAlignment.Right, vertical_alignment=VerticalAlignment.Top),
        )
        if not panel:
            block.stroke_width = .18
        item = t.manager.addTextBlock(block)
        self.assertFalse(fit_text_in_shape(item, auto_size=True).overflow)
        t.canvas.clearSelection()
        item.setSelected(True)
        t.manager._update_selection_panels([item])
        t.canvas.text_undo_stack.clear()
        return item

    def reopen(self, item: TextBlkItem) -> TextBlkItem:
        self.t.manager.updateTextBlkList()
        self.t.project.save()
        block = ProjImgTrans(self.t.directory.name).pages['01.png'][item.idx]
        result = TextBlkItem(block, item.idx)
        self.addCleanup(result.deleteLater)
        return result

    @staticmethod
    def source(item: TextBlkItem) -> tuple:
        return deepcopy((item.blk.xyxy, item.blk.overlay_columns, item.blk.overlay_marks))

    @staticmethod
    def placement(item: TextBlkItem) -> tuple:
        lines = []
        block = item.document().firstBlock()
        while block.isValid():
            for n in range(block.layout().lineCount()):
                line = block.layout().lineAt(n)
                lines.append((line.textStart(), line.position()))
            block = block.next()
        return item.absBoundingRect(qrect=True), item.layout.overlay_columns, lines

    def test_size_field_steps_and_squeeze_preserve_frame_and_undo_positions(self) -> None:
        item = self.add_item()
        before = self.placement(item)
        source = self.source(item)
        self.assertEqual(len(before[1]), 3)
        self.t.manager.onSqueezeBlk()
        self.assertEqual(self.t.canvas.text_undo_stack.count(), 0)
        self.panel.fontsizebox.downBtn.click()
        self.panel.on_param_changed('font_size', 24.)
        self.assertEqual(self.t.canvas.text_undo_stack.count(), 2)
        self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 24., delta=.1)
        after = self.placement(item)
        self.assertEqual(before[:2], after[:2])
        self.assertEqual(self.source(item), source)
        self.assertTrue(_ink_fits(item, before[0]))
        self.t.canvas.undo_textedit()
        self.t.canvas.undo_textedit()
        self.assertEqual(self.placement(item), before)
        self.t.canvas.redo_textedit()
        self.t.canvas.redo_textedit()
        self.assertEqual(self.placement(item), after)
        self.assertEqual(self.placement(self.reopen(item)), after)

    def test_font_size_drag_scales_slots_and_retains_source_coordinates(self) -> None:
        item = self.add_item()
        before = self.placement(item)
        source = self.source(item)
        session = self.panel.font_size_session
        session.begin()
        session.preview(-30)
        ratio = session.ratio
        session.commit()
        after = self.placement(item)
        self.assertEqual(after[0].center(), before[0].center())
        self.assertEqual(after[0].size(), before[0].size() * ratio)
        self.assertEqual(after[1], tuple(QRectF(c.topLeft() * ratio, c.size() * ratio) for c in before[1]))
        self.assertEqual(self.source(item), source)
        self.t.canvas.undo_textedit()
        self.assertEqual(self.placement(item), before)
        self.t.canvas.redo_textedit()
        self.assertEqual(self.placement(item), after)
        saved = self.reopen(item)
        self.assertEqual(saved.layout.overlay_columns, after[1])
        self.assertEqual(self.source(saved), source)

    def test_resize_and_redraw_wrap_in_new_frame_without_moving_source_ink(self) -> None:
        item = self.add_item()
        # Saved translations can already have a frame offset from the OCR area.
        item.setRect(QRectF(15, 20, 240, 370), update_blk_rect=False)
        before = self.placement(item)
        source = self.source(item)
        for redraw, frame in ((False, QRectF(10, 20, 190, 370)), (True, QRectF(300, 30, 110, 360))):
            with self.subTest(redraw=redraw):
                if redraw:
                    self.t.manager.on_reframe_drawn(item, frame)
                else:
                    item.startReshape()
                    item.setRect(frame)
                    item.endReshape()
                self.assertEqual(item.absBoundingRect(qrect=True), frame)
                self.assertFalse(item.layout.overlay_columns)
                self.assertTrue(_ink_fits(item, frame))
                item.squeezeBoundingRect()
                self.assertEqual(item.absBoundingRect(qrect=True), frame)
                after = self.placement(item)
                self.t.canvas.undo_textedit()
                self.assertEqual(self.placement(item), before)
                self.assertEqual(self.source(item), source)
                self.t.canvas.redo_textedit()
                self.assertEqual(self.placement(item), after)
                saved = self.reopen(item)
                self.assertEqual(self.source(saved), source)
                self.assertEqual(self.placement(saved), after)
                self.t.canvas.undo_textedit()

    def test_move_after_resizing_overlay_keeps_source_ink_in_place(self) -> None:
        item = self.add_item()
        source = self.source(item)
        frame = QRectF(10, 20, 190, 370)
        item.startReshape()
        item.setRect(frame)
        item.endReshape()
        self.assertEqual(self.source(item), source)

        moved = frame.translated(120, -10)
        canvas = self.t.canvas
        canvas.push_undo_command(MoveBlkItemsCommand([item], [frame.topLeft()], [moved.topLeft()]))
        self.assertEqual(item.absBoundingRect(qrect=True), moved)
        self.assertEqual(self.source(item), source)
        canvas.undo_textedit()
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        self.assertEqual(self.source(item), source)
        canvas.redo_textedit()
        saved = self.reopen(item)
        self.assertEqual(saved.absBoundingRect(qrect=True), moved)
        self.assertEqual(self.source(saved), source)

    def test_narrower_panel_reclaims_spacing_before_reducing_font(self) -> None:
        item = self.add_item(panel=True)

        def state(target: TextBlkItem) -> tuple:
            return (target.layout.max_font_size(to_px=True), target.fontformat.line_spacing,
                    target.layout.line_spacing, target.layout.block_line_spacing(target.document().lastBlock()))

        before = state(item)
        self.t.manager.on_reframe_drawn(item, QRectF(345, 20, 200, 200))
        after = state(item)
        self.assertLess(after[1], before[1])
        self.assertAlmostEqual(after[0], before[0], delta=.1)
        self.t.canvas.undo_textedit()
        self.assertEqual(state(item), before)
        self.t.canvas.redo_textedit()
        self.assertEqual(state(item), after)
        self.assertEqual(state(self.reopen(item)), after)

    def test_switching_bubble_wrapping_off_restores_source_handling(self) -> None:
        for panel in (False, True):
            with self.subTest(panel=panel):
                item = self.add_item(panel=panel)
                before = self.placement(item)
                self.panel.bubbleShapeChecker.click()
                self.assertFalse(item.blk.uses_stroke_mask)
                self.panel.bubbleShapeChecker.click()
                self.assertEqual(item.blk.uses_panel_layout, panel)
                self.assertEqual(item.blk.uses_overlay_layout, not panel)
                self.assertEqual(self.placement(item), before)
                self.t.canvas.undo_textedit()
                self.assertTrue(item.blk.bubble_layout)
                self.t.canvas.redo_textedit()
                self.assertTrue(self.reopen(item).blk.uses_stroke_mask)


class OverlayScaleTests(unittest.TestCase):
    def test_legacy_default_and_invalid_scale_do_not_discard_the_source(self) -> None:
        columns = [[10, 5, 30, 35]]
        self.assertNotIn('overlay_layout_scale', TextBlock(overlay_columns=columns).to_dict())
        for value in (0, True, '1', float('inf'), -3):
            with self.subTest(value=value):
                block = TextBlock(overlay_columns=columns, overlay_layout_scale=value)
                self.assertEqual(block.overlay_layout_scale, 1.)
                self.assertEqual(block.overlay_columns, columns)
                block.overlay_layout_scale = value
                with self.assertRaisesRegex(ValueError, 'overlay_layout_scale'):
                    block.to_dict()
