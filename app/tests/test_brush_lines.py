import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from PIL import Image
from qtpy.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRectF, Qt
from qtpy.QtGui import QKeySequence, QMouseEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QHBoxLayout, QShortcut, QWidget

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawingpanel import DrawingPanel
from ballontranslator.ui.image_edit import ImageEditMode, PenShape, StrokeImgItem
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.io_thread import ImgSaveThread
from ballontranslator.ui.module_manager import ModuleManager
from ballontranslator.ui.misc import pixmap2ndarray
from ballontranslator.utils.config import DrawPanelConfig, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


SHIFT = Qt.KeyboardModifier.ShiftModifier
CTRL = Qt.KeyboardModifier.ControlModifier
LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton


class _CanvasWindow(QWidget):
    shortcutEscape = MainWindow.shortcutEscape


class BrushLineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.old_config = pcfg.drawpanel
        pcfg.drawpanel = DrawPanelConfig(pentool_color=[20, 40, 80, 128], pentool_width=6,
                                       inpainter_width=6)
        self.canvas = Canvas()
        self.project = ProjImgTrans()
        self.project.img_array = np.full((120, 120, 3), 240, np.uint8)
        self.project.inpainted_array = np.full((120, 120, 3), 180, np.uint8)
        self.project.mask_array = np.full((120, 120), 255, np.uint8)
        self.canvas.imgtrans_proj = self.project
        self.panel = DrawingPanel(self.canvas)
        self.panel.module_manager = Mock()
        self.panel.set_config(pcfg.drawpanel)
        self.window = _CanvasWindow()
        self.window.canvas = self.canvas
        self.escape_shortcut = QShortcut(QKeySequence('Escape'), self.window)
        self.escape_shortcut.activated.connect(self.window.shortcutEscape)
        layout = QHBoxLayout(self.window)
        layout.addWidget(self.canvas.gv)
        layout.addWidget(self.panel)
        self.window.resize(850, 550)
        self.window.show()
        self.canvas.updateCanvas()
        self.canvas.setPaintMode(True)
        self.panel.setCurrentToolByName('pen')
        self.app.processEvents()

    def tearDown(self) -> None:
        self.canvas.clear_states()
        self.window.close()
        self.window.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        pcfg.drawpanel = self.old_config

    def view_pos(self, x: float, y: float) -> QPoint:
        return self.canvas.gv.mapFromScene(self.canvas.baseLayer.mapToScene(QPointF(x, y)))

    def click(self, x: float, y: float, modifiers=Qt.KeyboardModifier.NoModifier, button=LEFT) -> None:
        QTest.mouseClick(self.canvas.gv.viewport(), button, modifiers, self.view_pos(x, y))

    def move(self, x: float, y: float, modifiers=Qt.KeyboardModifier.NoModifier,
             buttons=Qt.MouseButton.NoButton) -> None:
        viewport = self.canvas.gv.viewport()
        pos = self.view_pos(x, y)
        event = QMouseEvent(QEvent.Type.MouseMove, QPointF(pos), QPointF(viewport.mapToGlobal(pos)),
                            Qt.MouseButton.NoButton, buttons, modifiers)
        self.app.sendEvent(viewport, event)

    def pixels(self) -> np.ndarray:
        return pixmap2ndarray(self.canvas.drawingLayer.get_drawed_pixmap())

    def mask_strokes(self) -> list[StrokeImgItem]:
        return [item for item in self.canvas.baseLayer.childItems() if isinstance(item, StrokeImgItem)]

    def test_shift_click_connects_only_from_last_stroke_with_undo(self) -> None:
        self.click(20, 20)
        first = self.pixels()
        self.click(80, 80, SHIFT)
        connected = self.pixels()
        self.assertEqual(connected[50, 50, 3], 128)
        self.assertEqual(connected[50, 30, 3], 0)
        self.assertEqual(self.canvas.draw_undo_stack.count(), 2)
        self.canvas.undo()
        np.testing.assert_array_equal(self.pixels(), first)
        self.canvas.redo()
        np.testing.assert_array_equal(self.pixels(), connected)
        self.click(90, 20)
        self.assertEqual(self.pixels()[50, 90, 3], 0)

    def test_zoomed_pen_preview_matches_committed_drawing(self) -> None:
        viewport = self.canvas.gv.viewport()
        with patch.object(pcfg, 'original_transparency', 0), patch.object(pcfg, 'mask_transparency', 0):
            self.canvas.updateLayers()
            self.canvas.scaleImage(3)
            self.canvas.scaleFactorLabel.hide()
            QTest.mousePress(viewport, LEFT, pos=self.view_pos(30, 30))
            self.move(65, 65, buttons=LEFT)
            preview = pixmap2ndarray(viewport.grab())
            QTest.mouseRelease(viewport, LEFT, pos=self.view_pos(65, 65))
            committed = pixmap2ndarray(viewport.grab())
            np.testing.assert_allclose(preview, committed, atol=1)
            saved = self.pixels()
            self.canvas.undo()
            self.canvas.redo()
            np.testing.assert_array_equal(self.pixels(), saved)
            np.testing.assert_array_equal(pixmap2ndarray(viewport.grab()), committed)

    def test_ctrl_shift_chains_axis_aligned_square_at_zoom(self) -> None:
        self.canvas.scaleImage(2)
        self.click(20, 20)
        for x, y in ((80, 24), (76, 80), (20, 76), (24, 20)):
            self.click(x, y, CTRL | SHIFT)
        alpha = self.pixels()[..., 3]
        for x, y in ((50, 20), (80, 50), (50, 80), (20, 50)):
            self.assertEqual(alpha[y, x], 128)
        self.assertEqual(alpha[50, 50], 0)
        self.assertEqual(alpha[24, 50], 0)
        self.assertEqual(self.canvas.draw_undo_stack.count(), 5)

    def test_rectangle_brush_segments_have_no_gaps_in_any_direction(self) -> None:
        self.panel.penConfigPanel.shapeCombobox.setCurrentIndex(PenShape.Rectangle)
        for start, end in (((20, 20), (100, 100)), ((100, 20), (20, 100)),
                           ((100, 100), (20, 20)), ((20, 100), (100, 20))):
            self.canvas.setDrawingLayer()
            self.click(*start)
            self.click(*end, SHIFT)
            alpha = self.pixels()[..., 3]
            for fraction in np.linspace(0.1, 0.9, 9):
                x, y = np.rint(np.array(start) * (1 - fraction) + np.array(end) * fraction).astype(int)
                self.assertEqual(alpha[y, x], 128)
            self.assertEqual(alpha[10, 60], 0)

    def test_preview_tracks_modifiers_and_never_changes_export(self) -> None:
        self.click(20, 20)
        before = pixmap2ndarray(self.canvas.render_result_img())
        self.move(90, 50, SHIFT)
        self.assertTrue(self.canvas.brush_line_preview.isVisible())
        self.assertEqual(self.canvas.brush_line_preview.line().p2(), QPointF(90, 50))
        self.move(90, 50, SHIFT | CTRL)
        self.assertEqual(self.canvas.brush_line_preview.line().p2(), QPointF(90, 20))
        np.testing.assert_array_equal(pixmap2ndarray(self.canvas.render_result_img()), before)
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Shift)
        self.assertFalse(self.canvas.brush_line_preview.isVisible())
        self.move(90, 50, SHIFT)
        self.app.sendEvent(self.canvas.gv.viewport(), QEvent(QEvent.Type.Leave))
        self.assertFalse(self.canvas.brush_line_preview.isVisible())

    def test_stationary_pointer_preview_updates_on_modifier_keys(self) -> None:
        self.click(20, 20)
        QTest.mouseMove(self.canvas.gv.viewport(), self.view_pos(90, 50))
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Shift)
        self.assertTrue(self.canvas.brush_line_preview.isVisible())
        self.assertEqual(self.canvas.brush_line_preview.line().p2(), QPointF(90, 50))
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Control, SHIFT)
        self.assertEqual(self.canvas.brush_line_preview.line().p2(), QPointF(90, 20))
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Control, SHIFT)
        self.assertEqual(self.canvas.brush_line_preview.line().p2(), QPointF(90, 50))
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Shift)
        self.assertFalse(self.canvas.brush_line_preview.isVisible())

    def test_modifier_keys_outside_view_do_not_restore_line_preview(self) -> None:
        self.click(20, 20)
        QTest.mouseMove(self.panel, QPoint(10, 10))
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Shift)
        self.assertFalse(self.canvas.brush_line_preview.isVisible())
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Shift)

    def test_shift_line_starts_at_freehand_endpoint(self) -> None:
        viewport = self.canvas.gv.viewport()
        QTest.mousePress(viewport, LEFT, pos=self.view_pos(20, 20))
        self.move(60, 20, buttons=LEFT)
        QTest.mouseRelease(viewport, LEFT, pos=self.view_pos(60, 20))
        self.click(60, 80, SHIFT)
        self.assertEqual(self.pixels()[50, 60, 3], 128)
        self.assertEqual(self.pixels()[50, 40, 3], 0)

    def test_inpaint_anchor_survives_completion_and_submits_line_mask(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        self.click(20, 20)
        submit = self.panel.module_manager.canvas_inpaint
        first = submit.call_args.args[0]
        self.panel.on_inpaint_finished({**first, 'inpainted': first['img'].copy()})
        self.click(90, 90, SHIFT)
        request = submit.call_args.args[0]
        x, y, _, _ = request['inpaint_rect']
        self.assertEqual(request['mask'][50-y, 50-x], 255)
        self.assertEqual(request['mask'][50-y, 30-x], 0)
        self.assertEqual(submit.call_count, 2)
        self.assertFalse(np.any(self.pixels()[..., 3]))

    def test_inpaint_ctrl_accumulates_square_and_release_submits_once(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        self.panel.inpaintConfigPanel.shapeCombobox.setCurrentIndex(PenShape.Rectangle)
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Control)
        self.click(20, 20, CTRL)
        for x, y in ((80, 24), (76, 80), (20, 76), (24, 20)):
            self.click(x, y, CTRL | SHIFT)
        submit = self.panel.module_manager.canvas_inpaint
        submit.assert_not_called()
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Control)
        self.assertEqual(submit.call_count, 1)
        request = submit.call_args.args[0]
        x, y, _, _ = request['inpaint_rect']
        for px, py in ((50, 20), (80, 50), (50, 80), (20, 50)):
            self.assertEqual(request['mask'][py-y, px-x], 255)
        self.assertEqual(request['mask'][50-y, 50-x], 0)

    def test_releasing_ctrl_mid_segment_waits_for_mouse_release(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Control)
        self.click(20, 20, CTRL)
        viewport = self.canvas.gv.viewport()
        QTest.mousePress(viewport, LEFT, CTRL | SHIFT, self.view_pos(80, 25))
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Control)
        self.panel.module_manager.canvas_inpaint.assert_not_called()
        QTest.mouseRelease(viewport, LEFT, SHIFT, self.view_pos(80, 25))
        self.panel.module_manager.canvas_inpaint.assert_called_once()

    def test_switching_brush_tools_preserves_held_ctrl_accumulation(self) -> None:
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Control)
        self.panel.setCurrentToolByName('inpaint')
        self.click(20, 20, CTRL)
        self.panel.module_manager.canvas_inpaint.assert_not_called()
        self.click(80, 25, CTRL | SHIFT)
        self.panel.module_manager.canvas_inpaint.assert_not_called()
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Control)
        self.panel.module_manager.canvas_inpaint.assert_called_once()

    def test_late_other_button_release_does_not_erase_pending_inpaint_mask(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        QTest.keyPress(self.canvas.gv, Qt.Key.Key_Control)
        self.click(20, 20, CTRL)
        viewport = self.canvas.gv.viewport()
        pos = self.view_pos(80, 25)
        QTest.mousePress(viewport, LEFT, CTRL | SHIFT, pos)
        QTest.mousePress(viewport, RIGHT, CTRL | SHIFT, pos)
        QTest.mouseRelease(viewport, LEFT, CTRL | SHIFT, pos)
        QTest.mouseRelease(viewport, RIGHT, CTRL | SHIFT, pos)
        self.assertEqual(self.canvas.draw_undo_stack.count(), 0)
        self.assertTrue(np.all(self.project.inpainted_array == 180))
        self.assertTrue(np.all(self.project.mask_array == 255))
        QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Control)
        self.panel.module_manager.canvas_inpaint.assert_called_once()

    def test_cancel_and_tool_page_history_changes_forget_anchor(self) -> None:
        for cancel in (lambda: QTest.keyClick(self.canvas.gv, Qt.Key.Key_Escape),
                       lambda: self.panel.setCurrentToolByName('shape'),
                       lambda: self.panel.setCurrentToolByName('inpaint'),
                       self.panel.hide, self.canvas.on_activation_changed,
                       self.canvas.updateCanvas, self.canvas.undo,
                       lambda: self.canvas.setPaintMode(False)):
            self.panel.show()
            self.canvas.setPaintMode(True)
            self.panel.setCurrentToolByName('pen')
            self.canvas.setDrawingLayer()
            self.click(20, 20)
            self.move(80, 80, SHIFT)
            cancel()
            self.assertFalse(self.canvas.brush_line_preview.isVisible())
            self.panel.show()
            self.canvas.setPaintMode(True)
            self.panel.setCurrentToolByName('pen')
            self.click(80, 80, SHIFT)
            self.assertEqual(self.pixels()[50, 50, 3], 0)

    def test_segment_ignores_drag_and_other_button_release_and_escape_discards_it(self) -> None:
        self.click(20, 20)
        before = self.pixels()
        viewport = self.canvas.gv.viewport()
        QTest.mousePress(viewport, LEFT, SHIFT, self.view_pos(80, 20))
        self.move(80, 80, SHIFT, LEFT)
        QTest.mousePress(viewport, RIGHT, SHIFT, self.view_pos(80, 80))
        QTest.mouseRelease(viewport, RIGHT, SHIFT, self.view_pos(80, 80))
        self.assertEqual(self.canvas.draw_undo_stack.count(), 1)
        QTest.keyClick(self.canvas.gv, Qt.Key.Key_Escape)
        QTest.mouseRelease(viewport, LEFT, SHIFT, self.view_pos(80, 80))
        self.assertEqual(self.canvas.draw_undo_stack.count(), 1)
        self.assertIsNone(self.canvas.stroke_img_item)
        np.testing.assert_array_equal(self.pixels(), before)

    def test_tool_switch_discards_held_line_and_pending_inpaint_without_late_commit(self) -> None:
        for source, target in (('pen', 'inpaint'), ('inpaint', 'pen'), ('pen', 'hand'),
                               ('inpaint', 'rect'), ('pen', 'shape')):
            self.panel.setCurrentToolByName(source)
            QTest.keyPress(self.canvas.gv, Qt.Key.Key_Control)
            self.click(20, 20, CTRL)
            before = self.pixels()
            commands = self.canvas.draw_undo_stack.count()
            viewport = self.canvas.gv.viewport()
            QTest.mousePress(viewport, LEFT, CTRL | SHIFT, self.view_pos(80, 25))
            stroke = self.canvas.stroke_img_item
            self.panel.setCurrentToolByName(target)
            self.assertFalse(stroke.painter.isActive())
            self.assertIsNone(self.canvas.stroke_img_item)
            self.assertIsNone(self.panel.inpaint_stroke)
            QTest.mouseRelease(viewport, LEFT, CTRL | SHIFT, self.view_pos(80, 25))
            QTest.keyRelease(self.canvas.gv, Qt.Key.Key_Control)
            self.assertEqual(self.canvas.draw_undo_stack.count(), commands)
            np.testing.assert_array_equal(self.pixels(), before)
        self.panel.module_manager.canvas_inpaint.assert_not_called()

    def test_eraser_lines_do_not_connect_to_paint_anchor(self) -> None:
        self.panel.fill_shape(QRectF(0, 0, 120, 120))
        self.click(20, 20)
        self.click(90, 90, SHIFT, RIGHT)
        self.assertEqual(self.pixels()[50, 50, 3], 255)
        self.click(20, 90, CTRL | SHIFT, RIGHT)
        self.assertEqual(self.pixels()[90, 50, 3], 0)
        self.canvas.undo()
        self.assertEqual(self.pixels()[90, 50, 3], 255)

    def test_magic_wand_keeps_click_selection_and_clears_brush_anchor(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        self.click(20, 20, button=RIGHT)
        self.panel.inpaintConfigPanel.shapeCombobox.setCurrentIndex(PenShape.MagicWand)
        self.move(90, 90, SHIFT)
        self.assertFalse(self.canvas.brush_line_preview.isVisible())
        self.click(90, 90, SHIFT)
        self.panel.module_manager.canvas_inpaint.assert_called_once()

    def test_failed_inpaint_keeps_its_mask_and_the_next_stroke_submits_both(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        self.click(20, 20)
        submit = self.panel.module_manager.canvas_inpaint
        self.panel.on_inpaint_failed()
        kept = self.panel.inpaint_stroke
        self.assertEqual(self.mask_strokes(), [kept])
        # Input is back, and the next gesture starts a stroke of its own.
        self.assertEqual(self.canvas.image_edit_mode, ImageEditMode.InpaintTool)
        self.assertIsNone(self.canvas.stroke_img_item)
        self.click(90, 90)
        self.assertEqual(submit.call_count, 2)
        request = submit.call_args.args[0]
        x, y, _, _ = request['inpaint_rect']
        self.assertEqual(request['mask'][20-y, 20-x], 255)
        self.assertEqual(request['mask'][90-y, 90-x], 255)
        self.assertEqual(request['mask'][55-y, 55-x], 0)
        self.assertEqual(len(self.mask_strokes()), 1)
        # Applied this time: nothing stays behind.
        self.panel.on_inpaint_finished({**request, 'inpainted': request['img'].copy()})
        self.assertEqual(self.mask_strokes(), [])
        self.assertIsNone(self.panel.inpaint_stroke)

    def test_reply_cleans_only_its_own_mask_and_failure_keeps_the_next_one(self) -> None:
        manager = ModuleManager(self.project)
        self.panel.initDLModule(manager)
        with patch.object(manager, '_continue_canvas_inpaint'):
            self.panel.setCurrentToolByName('inpaint')
            self.click(20, 20)
            first = manager._canvas_inpaint_queue.popleft()
            manager._canvas_inpaint_request = first
            self.panel.setCurrentToolByName('pen')
            self.panel.setCurrentToolByName('inpaint')
            self.click(95, 95)
            second = manager._canvas_inpaint_queue[0]
            self.assertNotEqual(first['img_key'], second['img_key'])
            mask = self.panel.inpaint_stroke
            manager.on_finish_inpaint({**first, 'inpainted': first['img'].copy()})
            self.assertIs(self.panel.inpaint_stroke, mask)
            self.assertEqual(self.canvas.image_edit_mode, ImageEditMode.NONE)

            # A late notification from the old worker cannot consume the new job.
            manager._canvas_inpaint_request = manager._canvas_inpaint_queue.popleft()
            manager.on_canvas_inpaint_failed(first['img_key'])
            manager.on_finish_inpaint({**first, 'inpainted': first['img'].copy()})
            self.assertEqual(self.canvas.draw_undo_stack.count(), 1)
            manager.on_canvas_inpaint_failed(second['img_key'])
            self.assertEqual(self.mask_strokes(), [mask])
            self.assertEqual(self.canvas.image_edit_mode, ImageEditMode.InpaintTool)
            self.click(65, 65)
            retry = manager._canvas_inpaint_queue[0]
            x, y, _, _ = retry['inpaint_rect']
            self.assertEqual(retry['mask'][95-y, 95-x], 255)

    def test_reselecting_brush_does_not_merge_any_unanswered_mask_into_a_later_stroke(self) -> None:
        points = [(20, 20), (60, 65), (95, 95)]
        for x, y in points:
            self.panel.on_tool_strip_clicked('inpaint')
            self.click(x, y)
        calls = self.panel.module_manager.canvas_inpaint.call_args_list
        self.assertEqual(len(calls), 3)
        for index, call in enumerate(calls):
            request = call.args[0]
            x0, y0, x1, y1 = request['inpaint_rect']
            covered = [(x, y) for x, y in points
                       if x0 <= x < x1 and y0 <= y < y1 and request['mask'][y-y0, x-x0]]
            self.assertEqual(covered, [points[index]])

    def test_stroke_returning_during_new_gesture_leaves_the_mouse_stroke_alone(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        self.click(20, 20)
        first = self.panel.module_manager.canvas_inpaint.call_args.args[0]
        # The brush shortcut can reactivate the same tool during inference.
        self.panel.setCurrentToolByName('inpaint')
        view = self.canvas.gv.viewport()
        QTest.mousePress(view, LEFT, pos=self.view_pos(95, 95))
        drawing = self.canvas.stroke_img_item
        self.assertIsNotNone(drawing)
        self.panel.on_inpaint_finished({**first, 'inpainted': first['img'].copy()})
        self.assertIs(self.canvas.stroke_img_item, drawing)
        QTest.mouseRelease(view, LEFT, pos=self.view_pos(95, 95))
        second = self.panel.module_manager.canvas_inpaint.call_args.args[0]
        self.assertNotEqual(first['img_key'], second['img_key'])
        self.assertGreater(second['inpaint_rect'][0], 20)

    def test_failure_notice_identifies_the_exact_visible_brush_mask(self) -> None:
        manager = ModuleManager(self.project)
        self.panel.initDLModule(manager)
        reported = []
        # Same ordering as both editor UIs: inspect the real panel as soon as the notice arrives.
        def notice(reason: str, key: str) -> None:
            reported.append((reason, key, self.panel.has_retained_inpaint_mask(key)))
        manager.canvas_inpaint_unapplied.connect(notice)
        with patch.object(manager, 'canvas_inpaint') as submit:
            self.panel.setCurrentToolByName('inpaint')
            self.click(20, 20)
            first = submit.call_args.args[0]
            self.panel.setCurrentToolByName('inpaint')
            self.click(95, 95)
            second = submit.call_args.args[0]
        second_mask = self.panel.inpaint_stroke
        for request in (first, second):
            manager._helper_job = {'request': request}
            manager._canvas_inpaint_request = request
            manager._fail_helper_job('retry-failed')
            self.assertIs(self.panel.inpaint_stroke, second_mask)
        self.assertEqual(reported, [('retry-failed', first['img_key'], False),
                                    ('retry-failed', second['img_key'], True)])
        self.panel.setCurrentToolByName('pen')
        self.assertFalse(self.panel.has_retained_inpaint_mask(second['img_key']))

    def test_stale_worker_failure_leaves_the_new_request_active_without_a_failure_signal(self) -> None:
        manager = ModuleManager(self.project)
        self.panel.initDLModule(manager)
        with patch.object(manager, 'canvas_inpaint') as submit:
            self.panel.setCurrentToolByName('inpaint')
            self.click(80, 80)
            current = submit.call_args.args[0]
        manager._canvas_inpaint_request = current
        failed = Mock()
        manager.canvas_inpaint_request_failed.connect(failed)
        manager.on_canvas_inpaint_failed('old-worker')
        failed.assert_not_called()
        self.assertIs(manager._canvas_inpaint_request, current)
        self.assertEqual(self.canvas.image_edit_mode, ImageEditMode.NONE)
        manager.on_canvas_inpaint_failed(current['img_key'])
        failed.assert_called_once_with(current['img_key'])
        self.assertTrue(self.panel.has_retained_inpaint_mask(current['img_key']))

    def test_wand_reply_does_not_clear_a_new_rectangle_selection(self) -> None:
        self.panel.on_tool_strip_clicked('wand')
        self.click(20, 20)
        wand = self.panel.module_manager.canvas_inpaint.call_args.args[0]
        self.panel.setCurrentToolByName('rect')
        self.panel.rectPanel.autoChecker.setChecked(False)
        self.panel.on_end_create_rect(QRectF(75, 75, 20, 20), 0)
        rect = self.panel.rect_inpaint_dict
        self.assertIsNotNone(rect)
        self.panel.on_inpaint_finished({**wand, 'inpainted': wand['img'].copy()})
        self.assertIs(self.panel.rect_inpaint_dict, rect)
        self.assertIs(self.panel.inpaint_mask_item.scene(), self.canvas)

    def test_page_change_during_a_stroke_does_not_touch_the_new_pages_mask(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        self.click(15, 15)
        first = self.panel.module_manager.canvas_inpaint.call_args.args[0]
        self.panel.handle_page_changed()
        self.canvas.updateCanvas()
        self.click(90, 90)
        current = self.panel.inpaint_stroke
        self.assertIsNotNone(current)
        self.panel._on_inpaint_request_failed(first['img_key'])
        self.assertIs(self.panel.inpaint_stroke, current)
        self.assertEqual(self.canvas.image_edit_mode, ImageEditMode.NONE)

    def test_image_edit_finished_in_text_mode_survives_automatic_save_and_reopen(self) -> None:
        with TemporaryDirectory() as folder, patch.object(pcfg, 'intermediate_imgsave_ext', '.png'):
            path = Path(folder) / '001.png'
            Image.fromarray(np.full((120, 120, 3), 180, np.uint8)).save(path)
            project = ProjImgTrans(folder)
            project.set_current_img(path.name)
            self.canvas.imgtrans_proj = project
            self.canvas.updateCanvas()
            self.panel.setCurrentToolByName('inpaint')
            self.click(25, 25)
            request = self.panel.module_manager.canvas_inpaint.call_args.args[0]
            self.panel.hide()
            self.canvas.setPaintMode(False)
            self.canvas.editor_index = 1
            result = request['img'].copy()
            result[request['mask'] > 0] = 17
            self.panel.on_inpaint_finished({**request, 'inpainted': result})
            self.assertTrue(self.canvas.draw_change_unsaved())
            self.assertFalse(self.canvas.text_change_unsaved())

            writer = ImgSaveThread()
            window = SimpleNamespace(canvas=self.canvas, imgtrans_proj=project, imsave_thread=writer,
                                     st_manager=Mock(), modeBar=Mock(), page_saved=Mock(),
                                     _llm_context_dirty=False, opening_dir=False)
            window.saveCurrentPage = lambda *a, **kw: MainWindow.saveCurrentPage(window, *a, **kw)
            MainWindow.conditional_save(window)
            self.assertTrue(writer.wait_for_saves(None))
            self.assertFalse(writer.failed_paths)
            reopened = ProjImgTrans(folder)
            reopened.set_current_img(path.name)
            np.testing.assert_array_equal(reopened.inpainted_array[25, 25], [17, 17, 17])
            self.assertEqual(reopened.mask_array[25, 25], 255)
            self.canvas.draw_undo_stack.undo()
            np.testing.assert_array_equal(project.inpainted_array[25, 25], [180, 180, 180])
            self.assertEqual(project.mask_array[25, 25], 0)

    def test_kept_mask_outlasts_focus_changes_and_shortcuts_and_goes_with_the_tool_or_page(self) -> None:
        submit = self.panel.module_manager.canvas_inpaint
        for discard in (lambda: self.panel.setCurrentToolByName('pen'), self.panel.handle_page_changed,
                        self.canvas.updateCanvas, self.panel.hide):
            self.panel.show()
            self.canvas.setPaintMode(True)
            self.panel.setCurrentToolByName('inpaint')
            submit.reset_mock()
            self.click(20, 20)
            # The window loses focus during the wait, then the inpaint fails.
            self.canvas.on_activation_changed()
            self.assertEqual(len(self.mask_strokes()), 1)
            self.panel.on_inpaint_failed()
            self.canvas.on_activation_changed()
            # The Ctrl of a save or undo shortcut must not send the mask out again.
            QTest.keyClick(self.canvas.gv, Qt.Key.Key_Control)
            self.assertEqual(len(self.mask_strokes()), 1)
            submit.assert_called_once()
            discard()
            self.assertEqual(self.mask_strokes(), [])

    def test_mask_on_the_canvas_is_never_exported_and_an_erase_leaves_it_alone(self) -> None:
        self.panel.setCurrentToolByName('inpaint')
        before = pixmap2ndarray(self.canvas.render_result_img())
        self.click(20, 20)
        # Waiting for its inpaint: a save meanwhile must not paint the mask into the page.
        np.testing.assert_array_equal(pixmap2ndarray(self.canvas.render_result_img()), before)
        self.assertTrue(self.panel.inpaint_stroke.isVisible())
        self.panel.on_inpaint_failed()
        kept = self.panel.inpaint_stroke
        np.testing.assert_array_equal(pixmap2ndarray(self.canvas.render_result_img()), before)
        self.assertTrue(kept.isVisible())
        # Restoring the original elsewhere works on its own stroke only.
        self.click(90, 90, button=RIGHT)
        self.assertEqual(self.mask_strokes(), [kept])
        self.assertTrue(np.all(self.project.inpainted_array[20, 20] == 180))
        self.assertTrue(np.all(self.project.inpainted_array[90, 90] == 240))
        self.panel.module_manager.canvas_inpaint.assert_called_once()

    def test_rectangle_mask_preview_is_never_exported(self) -> None:
        self.panel.setCurrentToolByName('rect')
        before = pixmap2ndarray(self.canvas.render_result_img())
        # A selection waiting for its inpaint button, or for a result: a save meanwhile must not draw it into the page.
        self.panel.on_end_create_rect(QRectF(30, 30, 40, 40), 0)
        preview = self.panel.inpaint_mask_item
        self.assertIs(preview.parentItem(), self.canvas.baseLayer)
        np.testing.assert_array_equal(pixmap2ndarray(self.canvas.render_result_img()), before)
        self.assertTrue(preview.isVisible())


if __name__ == '__main__':
    unittest.main()
