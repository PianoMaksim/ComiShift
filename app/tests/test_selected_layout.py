"""First translation with real Qt text documents and synthetic detector results."""

from copy import deepcopy
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

from qtpy.QtCore import QRectF

import tests.test_canvas_save_state as fixture
from tests._qt_fonts import CJK_FONT

from ballontranslator.ui.drawing_commands import CommandSequence, RunBlkTransCommand
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.text_engine.bubble_layout import _ink_fits, even_bubble_sizes
from ballontranslator.ui.text_engine.editing.selected_layout import selected_layout_command
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.config import AutoTateChuYokoConfig, pcfg
from ballontranslator.utils.fontformat import FontFormat, TextAlignment, VerticalAlignment
from ballontranslator.utils.textblock import TextBlock


class SelectedLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture.CanvasSaveStateTests.setUpClass()

    def setUp(self) -> None:
        t = self.t = fixture.CanvasSaveStateTests()
        self.addCleanup(t.doCleanups)
        t.setUp()
        self.addCleanup(t.tearDown)
        t.item.setSelected(False)
        t.manager._update_selection_panels([])
        t.host.st_manager = t.manager
        t.host.textPanel = t.panel
        t.host.postprocess_translations = MethodType(MainWindow.postprocess_translations, t.host)
        t.panel.formatpanel.global_format = FontFormat(font_family=CJK_FONT, font_size=30, vertical=False,
                                                       letter_spacing=1.15, line_spacing=1.2, stroke_width=.2)
        flags = patch.multiple(pcfg, let_autolayout_flag=True, let_fntsize_flag=0, let_fntcolor_flag=0,
                               let_fntstroke_flag=1, let_fnt_scolor_flag=1, let_writing_mode_flag=0,
                               let_alignment_flag=0, let_family_flag=1)
        flags.start()
        self.addCleanup(flags.stop)
        language = patch.object(pcfg.module, 'translate_target', '简体中文')
        language.start()
        self.addCleanup(language.stop)

    def draw(self, rect: QRectF):
        self.t.manager.onEndCreateTextBlock(rect)
        return self.t.manager.textblk_item_list[-1]

    @staticmethod
    def source(*, bubble: bool = True) -> TextBlock:
        return TextBlock(
            [225, 35, 305, 165], lines=[[[225, 35], [305, 35], [305, 165], [225, 165]]],
            bubble_layout=bubble, bubble_shape=BubbleShape.rectangle((200, 10, 130, 180)) if bubble else None,
            label='text', det_model='koharu', src_is_vertical=True, _detected_font_size=20,
            fontformat=FontFormat(font_family=CJK_FONT, font_size=20, vertical=True, frgb=[9, 22, 35]),
            text_layout_version=1,
        )

    def apply(self, entries) -> None:
        t = self.t
        drawn = [(i, i.absBoundingRect(qrect=True)) for i, _, _ in entries]
        items = [i for i, _, _ in entries]
        pairs = [t.manager.pairwidget_list[i.idx] for i in items]
        results = [TextBlock(text=['原文'], translation=text) for _, _, text in entries]
        run = SimpleNamespace(styled_drawn={}, layout_sources={i.idx: src for i, src, _ in entries if src is not None})
        count = t.canvas.text_undo_stack.count()
        command = RunBlkTransCommand(t.canvas, items, pairs, 1, results)
        layout = selected_layout_command(t.host, drawn, run, command)
        t.canvas.push_text_command(CommandSequence((command, layout)))
        t.app.processEvents()
        self.assertEqual(t.canvas.text_undo_stack.count(), count + 1)

    @staticmethod
    def state(item) -> tuple:
        return (item.toPlainText(), item.toHtml(), item.absBoundingRect(qrect=True),
                item.document().firstBlock().charFormat(), item.document().defaultFont(),
                item.fontformat.deepcopy(), item.blk.bubble_shape, item.blk.bubble_layout,
                item.blk.label, item.blk.det_model, item.blk._detected_font_size,
                tuple(item.blk.xyxy), deepcopy(item.blk.lines), item.blk.src_is_vertical,
                deepcopy(item.blk.overlay_columns), deepcopy(item.blk.overlay_marks))

    def test_bubble_uses_detected_frame_and_native_undo_preserves_subsequent_redo(self):
        t = self.t
        item = self.draw(QRectF(226, 36, 60, 60))
        original = self.state(item)
        unchanged = self.state(t.item)
        source = self.source()
        self.apply([(item, source, '假日午后，我一如往常地在街上闲逛')])
        self.assertTrue(item.fontformat.vertical)
        self.assertEqual(item.fontformat.vertical_alignment, VerticalAlignment.LevelTops)
        self.assertEqual(item.blk.bubble_shape, source.bubble_shape)
        self.assertEqual(item.absBoundingRect(qrect=True), QRectF(*source.bubble_shape.frame))
        self.assertIsNotNone(item.layout.flow_profile)
        self.assertEqual(item.blk.lines, source.lines)
        self.assertEqual(item.blk.xyxy, source.xyxy)
        self.assertEqual(item.fontformat.frgb, [9, 22, 35])
        self.assertEqual(item.fontformat.letter_spacing, 1.15)
        self.assertFalse(source.translation)
        self.assertIsNone(source._bounding_rect)
        result = self.state(item)
        # Make another real editor operation that has to stay on both the
        # canvas and the underlying QTextDocument redo stacks.
        pair = t.manager.pairwidget_list[item.idx]
        t.canvas.push_text_command(RunBlkTransCommand(t.canvas, [item], [pair], 1,
                                                       [TextBlock(text=['原文'], translation='又一次')]))
        for _ in range(2):
            t.canvas.undo()
            self.assertEqual(self.state(item), result)
            t.canvas.undo()
            t.app.processEvents()
            self.assertEqual(self.state(item), original)
            self.assertIsNone(item.layout.flow_profile)
            t.canvas.redo()
            t.app.processEvents()
            self.assertEqual(self.state(item), result)
            self.assertEqual(item.blk.rich_text, item.toHtml())
            self.assertEqual(self.state(t.item), unchanged)
            t.canvas.redo()
            self.assertEqual(item.toPlainText(), '又一次')
            self.assertEqual(pair.e_trans.toPlainText(), '又一次')

    def test_panel_deselect_after_commit_undo_and_redo_preserves_stroke(self):
        t = self.t
        item = self.draw(QRectF(230, 38, 70, 115))
        source = self.source(bubble=False)
        source.plain_text_panel = True
        source.panel_column_pitch = 34
        t.manager._update_selection_panels([item])
        original = item.fontformat.stroke_width
        self.apply([(item, source, '第一段')])
        for action, width in ((None, 0), (t.canvas.undo, original), (t.canvas.redo, 0)):
            if action:
                t.manager._update_selection_panels([item])
                action()
                t.app.processEvents()
            self.assertIs(t.panel.formatpanel.textblk_item, item)
            self.assertEqual(fixture.C.active_format.stroke_width, width)
            self.assertEqual(fixture.C.active_format.vertical, item.fontformat.vertical)
            t.manager._update_selection_panels([])
            t.app.processEvents()
            self.assertEqual(item.fontformat.stroke_width, width)
        t._save_page()
        saved = fixture.ProjImgTrans(t.directory.name)
        self.assertEqual(saved.pages[t.project.current_img][item.idx].fontformat.stroke_width, 0)

    def test_overlay_keeps_measured_rim_with_another_owner_during_undo(self):
        t = self.t
        item = self.draw(QRectF(230, 38, 70, 115))
        source = self.source(bubble=False)
        source.overlay_columns = [[267, 38, 297, 153], [232, 38, 262, 153]]
        source.fontformat.srgb = [250, 247, 244]
        source.fontformat.stroke_width = .15
        t.manager._update_selection_panels([item])
        self.apply([(item, source, '注意')])
        t.manager._update_selection_panels([])
        self.assertEqual(item.fontformat.stroke_width, .15)
        self.assertEqual(item.fontformat.srgb, [250, 247, 244])
        t.manager._update_selection_panels([t.item])
        owner = fixture.C.active_format
        t.canvas.undo()
        t.canvas.redo()
        self.assertIs(t.panel.formatpanel.textblk_item, t.item)
        self.assertIs(fixture.C.active_format, owner)
        self.assertEqual(item.fontformat.stroke_width, .15)

    def test_panel_and_red_overlay_keep_separate_styles_and_manual_limits(self):
        t = self.t
        frame = QRectF(230, 38, 70, 115)
        panel, overlay = self.draw(frame), self.draw(frame)
        plain, red = self.source(bubble=False), self.source(bubble=False)
        plain.plain_text_panel = True
        plain.panel_column_pitch = 34
        red.overlay_columns = [[267, 38, 297, 153], [232, 38, 262, 153]]
        red.overlay_marks = [[298, 46, 300, 48], [298, 63, 300, 65], [298, 80, 300, 82]]
        red.fontformat.frgb = [228, 0, 5]
        red.fontformat.srgb = [250, 247, 244]
        red.fontformat.stroke_width = .125
        before = [self.state(i) for i in (panel, overlay)]
        self.apply([(overlay, red, '注意'), (panel, plain, '第一段\n第二段')])
        self.assertTrue(panel.blk.uses_panel_layout)
        self.assertEqual(panel.fontformat.stroke_width, 0)
        self.assertEqual(panel.fontformat.vertical_alignment, VerticalAlignment.Top)
        self.assertEqual(panel.fontformat.alignment, TextAlignment.Right)
        self.assertEqual(panel.blk.panel_column_pitch, 34)
        self.assertTrue(overlay.blk.uses_overlay_layout)
        self.assertEqual(overlay.fontformat.frgb, [228, 0, 5])
        self.assertEqual(overlay.fontformat.srgb, [250, 247, 244])
        self.assertEqual(overlay.fontformat.stroke_width, .125)
        self.assertEqual(overlay.blk.overlay_marks, red.overlay_marks)
        self.assertEqual(len(overlay.layout.overlay_columns), 2)
        for item in (panel, overlay):
            self.assertLessEqual(item.layout.max_font_size(to_px=True), 20.01)
            self.assertTrue(frame.contains(item.absBoundingRect(qrect=True)))
        result = [self.state(i) for i in (panel, overlay)]
        t.canvas.undo()
        self.assertEqual([self.state(i) for i in (panel, overlay)], before)
        t.canvas.redo()
        self.assertEqual([self.state(i) for i in (panel, overlay)], result)

    def test_shifted_overlay_never_retains_a_slot_or_mark_outside_the_selection(self):
        frame = QRectF(246, 40, 50, 108)
        item = self.draw(frame)
        source = self.source(bubble=False)
        source.overlay_columns = [[266, 35, 300, 160], [228, 42, 260, 130]]
        source.overlay_marks = [[296, 46, 300, 48], [250, 63, 252, 65], [240, 80, 243, 82]]
        self.apply([(item, source, '注意')])
        self.assertEqual(item.blk.overlay_columns, [[266, 40, 296, 148], [246, 42, 260, 130]])
        self.assertEqual(item.blk.overlay_marks, [[250, 63, 252, 65]])
        self.assertEqual(item.absBoundingRect(qrect=True), frame)
        self.assertEqual(item.layout.overlay_columns[0], QRectF(20, 0, 30, 108))
        self.assertEqual(source.overlay_columns[0], [266, 35, 300, 160])
        self.assertEqual(len(source.overlay_marks), 3)

    def test_unmatched_box_and_detected_box_share_only_one_undo(self):
        t = self.t
        measured = self.draw(QRectF(232, 30, 55, 120))
        other = self.draw(QRectF(8, 85, 110, 100))
        before = [self.state(i) for i in (measured, other)]
        self.apply([(other, None, '没有检测结果'), (measured, self.source(), '一个气泡')])
        self.assertTrue(measured.blk.bubble_layout)
        self.assertFalse(other.blk.bubble_layout)
        self.assertEqual(other.absBoundingRect(qrect=True), QRectF(8, 85, 110, 100))
        after = [self.state(i) for i in (measured, other)]
        t.canvas.undo()
        self.assertEqual([self.state(i) for i in (measured, other)], before)
        t.canvas.redo()
        self.assertEqual([self.state(i) for i in (measured, other)], after)

    def test_page_size_group_uses_only_matching_measurements_without_restyling_neighbours(self):
        t = self.t
        peer = self.source()
        peer.font_size = 21
        peer.translation = '已有'
        peer.bubble_shape = BubbleShape.rectangle((5, 5, 115, 175))
        peer.xyxy = [15, 15, 105, 160]
        neighbour = t.manager.addTextBlock(peer)
        before = self.state(neighbour)
        item = self.draw(QRectF(233, 34, 60, 120))
        self.apply([(item, self.source(), '短')])
        self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 21, delta=.1)
        self.assertEqual(self.state(neighbour), before)
        t.canvas.undo()
        self.assertEqual(self.state(neighbour), before)
        t.canvas.redo()
        self.assertEqual(self.state(neighbour), before)

    def test_larger_matched_neighbour_does_not_shrink_with_new_translation(self):
        t = self.t
        peer = self.source()
        peer.font_size = 34
        peer.translation = '已有'
        peer.bubble_shape = BubbleShape.rectangle((5, 5, 115, 175))
        peer.xyxy = [15, 15, 105, 160]
        neighbour = t.manager.addTextBlock(peer)
        item = self.draw(QRectF(228, 35, 68, 130))
        before = self.state(neighbour)
        self.apply([(item, self.source(), '这是一段很长的译文所以字号会较小' * 2)])
        self.assertLess(item.layout.max_font_size(to_px=True), neighbour.layout.max_font_size(to_px=True))
        self.assertEqual(self.state(neighbour), before)
        t.canvas.undo()
        self.assertEqual(self.state(neighbour), before)
        t.canvas.redo()
        self.assertEqual(self.state(neighbour), before)

    def test_automatic_upright_digits_survive_undo_and_redo(self):
        item = self.draw(QRectF(225, 35, 80, 130))
        with patch.object(pcfg, 'auto_tate_chu_yoko', AutoTateChuYokoConfig(enabled=True, max_length=2)):
            self.apply([(item, self.source(), '还有12天')])
        self.assertTrue(item.fontformat.vertical)
        self.assertIn('text-combine-upright: all', item.toHtml())
        self.assertEqual(item.toPlainText(), '还有12天')
        self.t.canvas.undo()
        self.assertNotIn('text-combine-upright: all', item.toHtml())
        self.t.canvas.redo()
        self.assertIn('text-combine-upright: all', item.blk.rich_text)

    def test_non_cjk_postprocessing_changes_vertical_source_to_horizontal(self):
        item = self.draw(QRectF(225, 35, 80, 130))
        source = self.source()
        with patch.object(pcfg.module, 'translate_target', 'English'):
            self.apply([(item, source, 'See you!')])
        self.assertTrue(source.vertical)
        self.assertTrue(item.blk.src_is_vertical)
        self.assertFalse(item.fontformat.vertical)
        self.assertEqual(item.toPlainText(), 'See you!')

    def test_tiny_free_text_shrinks_below_nine_without_growing_its_frame(self):
        frame = QRectF(235, 60, 28, 35)
        item = self.draw(frame)
        text = '假日午后我一如往常走在街上'
        self.apply([(item, self.source(bubble=False), text)])
        self.assertEqual(item.toPlainText(), text)
        self.assertLess(item.layout.max_font_size(to_px=True), 9)
        self.assertTrue(_ink_fits(item, frame))
        self.assertEqual(item.absBoundingRect(qrect=True), frame)

    def test_pixel_only_rectangle_joins_measurements_for_selection_only(self):
        t = self.t
        peer = self.source()
        peer.font_size = 21
        peer.translation = '已有'
        peer.bubble_shape = BubbleShape.rectangle((5, 5, 115, 175))
        peer.xyxy = [15, 15, 105, 160]
        neighbour = t.manager.addTextBlock(peer)
        item = self.draw(QRectF(225, 35, 80, 130))
        block = self.source(bubble=False)
        block.det_model = None
        self.apply([(item, block, '短')])
        self.assertIsNone(item.blk.det_model)
        self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 21, delta=.1)
        item.setRelFontSize(1.2)
        size = item.layout.max_font_size(to_px=True)
        self.assertGreater(size, 21.5)
        even_bubble_sizes([item, neighbour])
        self.assertEqual(item.layout.max_font_size(to_px=True), size)

    def test_light_ink_restores_contrast_on_dark_or_red_backing_only(self):
        for background, ink, rim, expected in (
                ([15, 20, 25], [245, 241, 237], [245, 241, 237], None),
                ([200, 18, 24], [253, 237, 236], [200, 18, 24], [200, 18, 24]),
                ([62, 88, 94], [253, 236, 237], [62, 88, 94], [62, 88, 94]),
                ([209, 206, 203], [246, 242, 238], [62, 88, 94], [255, 255, 255]),
                ([15, 20, 25], [201, 25, 40], [62, 88, 94], [255, 255, 255])):
            with self.subTest(background=background, ink=ink):
                t = self.t
                page = t.project.img_array
                page[35:165, 225:305] = background
                page[48:150, 240:245] = ink
                item = self.draw(QRectF(225, 35, 80, 130))
                block = self.source(bubble=False)
                block.det_model = None
                block.set_font_colors(ink, rim)
                t.panel.formatpanel.global_format.srgb = [255, 255, 255]
                t.manager._update_selection_panels([item])
                self.apply([(item, block, '明亮')])
                self.assertEqual(item.fontformat.frgb, ink)
                self.assertEqual(block.bg_colors, rim)
                if expected is None:
                    self.assertEqual(item.fontformat.stroke_width, 0.)
                else:
                    self.assertEqual(item.fontformat.srgb, expected)
                    self.assertEqual(item.fontformat.stroke_width, .2)
                state = self.state(item)
                t.manager._update_selection_panels([])
                self.assertEqual(item.fontformat.frgb, ink)
                if expected is not None:
                    self.assertEqual(item.fontformat.srgb, expected)
                t.canvas.undo()
                t.canvas.redo()
                self.assertEqual(self.state(item), state)

    def test_explicit_white_foreground_and_stroke_are_preserved(self):
        t = self.t
        t.project.img_array[35:165, 225:305] = 24
        t.project.img_array[50:150, 240:246] = 238
        source = self.source()
        source.set_font_colors([238, 238, 238], [238, 238, 238])
        gf = t.panel.formatpanel.global_format
        gf.frgb, gf.srgb = [253, 253, 250], [244, 244, 244]
        item = self.draw(QRectF(225, 35, 80, 130))
        with patch.object(pcfg, 'let_fntcolor_flag', 1):
            self.apply([(item, source, '保留')])
        self.assertEqual(item.fontformat.frgb, gf.frgb)
        self.assertEqual(item.fontformat.srgb, gf.srgb)
        self.assertEqual(item.fontformat.stroke_width, .2)

    def test_auto_layout_off_and_fixed_size_respect_the_chosen_size(self) -> None:
        for automatic, fixed, expected in [(False, 0, 20.), (True, 1, 30.)]:
            with self.subTest(automatic=automatic, fixed=fixed), patch.multiple(
                    pcfg, let_autolayout_flag=automatic, let_fntsize_flag=fixed):
                item = self.draw(QRectF(226, 36, 60, 60))
                self.apply([(item, self.source(), '好的')])
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), expected, delta=.1)

    def test_translation_applies_detected_angle_to_the_live_item_and_undo(self) -> None:
        item = self.draw(QRectF(215, 20, 120, 160))
        source = self.source(bubble=False)
        source.angle = 12
        self.apply([(item, source, '斜的标题')])
        self.assertEqual(item.rotation(), 12)
        self.t.canvas.undo()
        self.assertEqual(item.rotation(), 0)
        self.t.canvas.redo()
        self.assertEqual(item.rotation(), 12)

    def test_measurement_failure_keeps_drawn_frame_and_undo(self):
        rect = QRectF(205, 12, 85, 145)
        item = self.draw(rect)
        before = self.state(item)
        with patch('ballontranslator.ui.text_engine.editing.selected_layout.fit_text_in_shape',
                   side_effect=ValueError('invalid outline')):
            self.apply([(item, self.source(), '可撤销')])
        self.assertEqual(item.toPlainText(), '可撤销')
        self.assertEqual(item.absBoundingRect(qrect=True), rect)
        self.assertFalse(item.blk.bubble_layout)
        self.t.canvas.undo()
        self.assertEqual(self.state(item), before)
