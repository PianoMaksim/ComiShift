import os
import tempfile
import unittest
import weakref
import gc
from copy import deepcopy
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRectF, Qt, QTimer
from qtpy.QtGui import QColor, QContextMenuEvent, QMouseEvent, QPainterPathStroker, QTextCharFormat, QTextCursor
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QHBoxLayout, QMenu, QWidget

from tests._qt_fonts import CJK_FONT, ensure_test_fonts

from ballontranslator.ui import shared_widget as SW
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.text_engine.formatting.quick_color import QuickColorDialog
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.text_engine.bubble_layout import fit_text_in_shape
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.ui.text_engine.editing.manager import SceneTextManager, SceneTextReplacementReason, TextPanel
from ballontranslator.utils import config as C, shared
from ballontranslator.utils.bubble_shape import BubbleShape, bubble_path
from ballontranslator.utils.fontformat import BendTextTransform, FontFormat, FontWeight, TextTransformStack
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.text_effects import TextEffectStack, TextFillEffect
from ballontranslator.utils.textblock import TextBlock


class BubbleEditingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = ensure_test_fonts()

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        Image.new('RGB', (600, 400), 'white').save(os.path.join(self.directory.name, '01.png'))
        self.project = ProjImgTrans(self.directory.name)
        self.project.set_current_img('01.png')
        self.host = QWidget()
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
        self.manager = SceneTextManager(self.app, self.host, self.canvas, self.panel, parent=self.host)
        block = TextBlock([100, 80, 400, 280], _bounding_rect=[100, 80, 300, 200],
                          translation='Hello world. This text wraps inside the editable bubble.',
                          fontformat=FontFormat(font_family=CJK_FONT, font_size=24))
        self.project.pages['01.png'] = [block]
        self.item = self.manager.addTextBlock(block)
        self.item.setSelected(True)
        self.manager._update_selection_panels([self.item])
        layout = QHBoxLayout(self.host)
        layout.addWidget(self.canvas.gv)
        layout.addWidget(self.panel)
        self.host.resize(1100, 700)
        self.host.show()
        self.host.activateWindow()
        self.canvas.gv.setFocus()
        QTest.qWaitForWindowActive(self.host)
        self.app.processEvents()
        self.control = self.canvas.txtblkShapeControl.bubble_control
        self._drag_end = None

    def tearDown(self) -> None:
        self.control.owner.cancelDrag()
        self.release_drag()
        self.canvas.clear_undostack(update_saved_step=True)
        self.manager.clearSceneTextitems()
        self.host.close()
        self.host.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def enable(self) -> None:
        self.panel.formatpanel.bubbleShapeChecker.click()
        self.app.processEvents()
        self.assertTrue(self.control.isVisible())

    def drag(self, index: int, part: int, delta: QPointF,
             modifiers=Qt.KeyboardModifier.NoModifier, release=True) -> None:
        point = self.control.points[index * 3 + part]
        self.drag_from(self.canvas.gv.mapFromScene(point.scenePos()), delta, modifiers, release)

    def drag_from(self, start: QPoint, delta: QPointF,
                  modifiers=Qt.KeyboardModifier.NoModifier, release=True) -> None:
        end = start + delta.toPoint()
        viewport = self.canvas.gv.viewport()
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton, modifiers, start)
        # Explicit buttons also exercise Qt 5, whose offscreen QTest move drops them.
        event = QMouseEvent(QEvent.Type.MouseMove, QPointF(end), QPointF(viewport.mapToGlobal(end)),
                            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, modifiers)
        QApplication.sendEvent(viewport, event)
        self._drag_end = end, modifiers
        self.app.processEvents()
        if release:
            self.release_drag()

    def release_drag(self) -> None:
        if self._drag_end is not None:
            end, modifiers = self._drag_end
            self._drag_end = None
            QTest.mouseRelease(self.canvas.gv.viewport(), Qt.MouseButton.LeftButton, modifiers, end)
            self.app.processEvents()

    def choose_color(self, rgb: tuple[int, int, int], action: str) -> None:
        visited = []

        def interact() -> None:
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QuickColorDialog):
                visited.append(dialog.currentColor().getRgb()[:3])
                dialog.setCurrentColor(QColor(*rgb))
                if action == 'page':
                    QTest.mouseClick(dialog.pageButton, Qt.MouseButton.LeftButton)
                elif action == 'remember':
                    dialog.accept()
                else:
                    dialog.reject()
            elif dialog is not None:
                dialog.close()

        panel = self.panel.formatpanel
        previous = panel.quickColor.rgb
        QTimer.singleShot(0, interact)
        QTest.mouseClick(panel.colorArrow, Qt.MouseButton.LeftButton)
        self.assertEqual(visited, [previous])
        self.assertFalse(panel.focusOnColorDialog)
        self.assertEqual(panel.quickColor.rgb, previous if action == 'cancel' else rgb)

    def test_quick_color_remembers_without_repainting_and_samples_with_right_click(self) -> None:
        panel = self.panel.formatpanel
        other = self.add_short_dialogue(18)
        red, blue = (180, 22, 62), (0, 85, 215)
        self.canvas.text_undo_stack.clear()
        self.choose_color(red, 'remember')
        self.choose_color(blue, 'cancel')
        self.assertEqual(panel.colorPicker.rgb(), (0, 0, 0))
        self.assertEqual(self.canvas.text_undo_stack.count(), 0)
        QTest.mouseClick(panel.quickColor, Qt.MouseButton.LeftButton)
        self.assertEqual(panel.colorPicker.rgb(), red)
        self.assertEqual(tuple(self.item.get_fontformat().frgb), red)
        self.assertEqual(tuple(other.get_fontformat().frgb), (0, 0, 0))
        self.choose_color(blue, 'remember')
        QTest.mouseClick(panel.quickColor, Qt.MouseButton.RightButton)
        self.assertEqual(panel.quickColor.rgb, red)
        self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        self.canvas.clearSelection()
        self.manager.set_blkitems_selection(True, [other])
        self.assertEqual(panel.colorPicker.rgb(), (0, 0, 0))
        self.assertEqual(panel.quickColor.rgb, red)
        panel.quickColor.click()
        self.assertEqual(panel.colorPicker.rgb(), red)
        self.canvas.undo_textedit()
        self.assertEqual(panel.colorPicker.rgb(), (0, 0, 0))
        self.assertEqual(panel.quickColor.rgb, red)
        self.canvas.redo_textedit()
        self.assertEqual(panel.colorPicker.rgb(), red)

    def test_box_color_checks_runs_beyond_the_already_matching_cursor(self) -> None:
        rgb = (200, 0, 0)
        cursor = QTextCursor(self.item.document())
        cursor.setPosition(3, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(*rgb))
        cursor.mergeCharFormat(fmt)
        cursor.setPosition(1)
        self.item.setTextCursor(cursor)
        self.assertEqual(tuple(self.item.get_fontformat().frgb), rgb)
        before = self.item.toHtml()
        with patch.object(self.manager, '_format_notice'):
            self.manager.apply_box_color(rgb, False)
        self.assertEqual({f.foreground().color().name() for f in self.item.get_char_fmts()}, {'#c80000'})
        self.canvas.undo_textedit()
        self.assertEqual(self.item.toHtml(), before)

    def test_page_color_one_undo_preserves_mixed_colors_geometry_and_global_style(self) -> None:
        panel = self.panel.formatpanel
        other = self.add_short_dialogue(19)
        empty = self.manager.addTextBlock(TextBlock(
            [20, 50, 90, 150], _bounding_rect=[20, 50, 70, 100], translation='  ',
        ))
        items = [self.item, other, empty]
        rgb = (147, 18, 45)
        cursor = self.item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(3, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(*rgb))
        cursor.mergeCharFormat(fmt)
        self.canvas.clearSelection()
        self.canvas.text_undo_stack.clear()
        defaults = panel.global_format.deepcopy()
        before = [item.toHtml() for item in items]
        bounds = [(item.absBoundingRect(), list(item.blk.xyxy)) for item in items]
        with patch.object(self.manager, '_format_notice'):
            self.choose_color(rgb, 'page')
            self.choose_color(rgb, 'page')
        self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        self.assertEqual(self.canvas.selected_text_items(), [])
        self.assertEqual(panel.global_format, defaults)
        after = [item.toHtml() for item in items]
        self.assertNotEqual(after[0], before[0])
        self.assertNotEqual(after[1], before[1])
        self.assertEqual(after[2], before[2])
        self.manager.updateTextBlkList()
        self.project.save()
        loaded = ProjImgTrans(self.directory.name).pages['01.png']
        for block in loaded[:2]:
            self.assertEqual(tuple(block.fontformat.frgb), rgb)
        self.canvas.undo_textedit()
        self.assertEqual([item.toHtml() for item in items], before)
        self.assertEqual(tuple(other.fontformat.frgb), (0, 0, 0))
        self.canvas.redo_textedit()
        self.assertEqual([item.toHtml() for item in items], after)
        self.assertEqual([(item.absBoundingRect(), list(item.blk.xyxy)) for item in items], bounds)
        self.assertEqual(tuple(other.fontformat.frgb), rgb)

    def test_quick_color_warns_without_replacing_text_fill_effect(self) -> None:
        panel = self.panel.formatpanel
        effects = TextEffectStack(effects=(TextFillEffect(),))
        self.item.set_text_effects(effects)
        panel.quickColor.remember(QColor(36, 61, 190))
        with patch.object(self.manager, '_format_notice') as notice:
            panel.quickColor.click()
        self.assertIn('文字填充', notice.call_args.args[0])
        self.assertEqual(tuple(self.item.get_fontformat().frgb), panel.quickColor.rgb)
        self.assertEqual(self.item.fontformat.text_effects, effects)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.fontformat.text_effects, effects)
        self.assertEqual(tuple(self.item.get_fontformat().frgb), (0, 0, 0))

    def test_bold_on_multiple_boxes_preserves_defaults_and_undo(self) -> None:
        panel = self.panel.formatpanel
        other = self.add_short_dialogue(19)
        panel.global_format.font_weight = FontWeight.Black
        self.manager.set_blkitems_selection(True, [self.item, other])
        self.assertFalse(panel.boldButton.isChecked())
        self.canvas.text_undo_stack.clear()
        QTest.mouseClick(panel.boldButton, Qt.MouseButton.LeftButton)
        self.assertTrue(panel.boldButton.isChecked())
        self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        for item in (self.item, other):
            self.assertEqual(item.get_fontformat().font_weight, FontWeight.Bold)
        self.assertEqual(panel.global_format.font_weight, FontWeight.Black)
        self.canvas.undo_textedit()
        self.assertFalse(panel.boldButton.isChecked())
        for item in (self.item, other):
            self.assertEqual(item.get_fontformat().font_weight, FontWeight.Normal)
        self.canvas.redo_textedit()
        self.assertTrue(panel.boldButton.isChecked())
        panel.toggle_bold()
        for item in (self.item, other):
            self.assertEqual(item.get_fontformat().font_weight, FontWeight.Normal)
        self.assertEqual(panel.global_format.font_weight, FontWeight.Black)

    def test_bold_toggle_ignores_empty_and_whitespace_boxes(self) -> None:
        panel = self.panel.formatpanel
        self.host.textPanel = self.panel
        blanks = [self.manager.addTextBlock(TextBlock(
            [20, 50, 90, 150], _bounding_rect=[20, 50, 70, 100], translation=text,
        )) for text in ('', ' \n　')]
        initial = [item.toHtml() for item in blanks]
        self.manager.set_blkitems_selection(True, [self.item, *blanks])
        self.canvas.text_undo_stack.clear()
        states = []
        for _ in range(2):
            QTest.mouseClick(panel.boldButton, Qt.MouseButton.LeftButton)
            states.append((self.item.get_fontformat().font_weight, panel.boldButton.isChecked()))
            MainWindow.shortcutBold(self.host)
            states.append((self.item.get_fontformat().font_weight, panel.boldButton.isChecked()))
        self.assertEqual(states, [(FontWeight.Bold, True), (FontWeight.Normal, False)] * 2)
        self.assertEqual(self.canvas.text_undo_stack.count(), 4)
        self.canvas.undo_textedit()
        self.assertTrue(panel.boldButton.isChecked())
        self.canvas.redo_textedit()
        self.assertFalse(panel.boldButton.isChecked())

        self.manager.set_blkitems_selection(False, [self.item])
        with patch.object(self.manager, '_format_notice') as notice:
            panel.boldButton.click()
            self.assertIn('没有译文', notice.call_args.args[0])
        self.assertFalse(panel.boldButton.isChecked())
        self.assertEqual(self.canvas.text_undo_stack.count(), 4)
        self.assertEqual([item.toHtml() for item in blanks], initial)

    def test_mixed_weights_leave_bold_unchecked_until_all_boxes_are_bold(self) -> None:
        panel = self.panel.formatpanel
        other = self.add_short_dialogue(19)
        self.item.setFontWeight(FontWeight.Bold)
        panel.global_format.font_weight = FontWeight.Bold
        self.manager.set_blkitems_selection(True, [self.item, other])
        self.assertFalse(panel.boldButton.isChecked())
        panel.boldButton.click()
        self.assertTrue(panel.boldButton.isChecked())
        self.assertEqual(other.get_fontformat().font_weight, FontWeight.Bold)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.get_fontformat().font_weight, FontWeight.Bold)
        self.assertEqual(other.get_fontformat().font_weight, FontWeight.Normal)
        self.assertFalse(panel.boldButton.isChecked())

    def test_quick_color_preserves_inline_selection_and_undo(self) -> None:
        panel = self.panel.formatpanel
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.setPosition(5)
        cursor.setPosition(0, QTextCursor.MoveMode.KeepAnchor)
        self.item.setTextCursor(cursor)
        before = self.item.toHtml()
        rgb = (173, 5, 29)
        self.choose_color(rgb, 'remember')
        QTest.mouseClick(panel.quickColor, Qt.MouseButton.LeftButton)
        self.assertEqual(self.item.textCursor().selectedText(), 'Hello')
        self.assertEqual(self.item.textCursor().position(), 0)
        self.assertEqual(tuple(self.item.get_fontformat().frgb), rgb)
        cursor = QTextCursor(self.item.document())
        cursor.setPosition(8)
        self.assertEqual(cursor.charFormat().foreground().color().getRgb()[:3], (0, 0, 0))
        self.canvas.undo_textedit()
        self.assertEqual(self.item.toHtml(), before)

    def test_toggle_retains_shape_and_restores_controls_undo_and_save(self) -> None:
        self.assertFalse(self.item.blk.bubble_layout)
        self.enable()
        shape = self.item.blk.bubble_shape
        self.assertIsNotNone(self.item.layout.flow_profile)
        self.assertFalse(any(point.isVisible() for point in self.canvas.txtblkShapeControl.ctrlblock_group))
        self.panel.formatpanel.bubbleShapeChecker.click()
        self.assertFalse(self.control.isVisible())
        self.assertIsNone(self.item.layout.flow_profile)
        self.assertEqual(self.item.blk.bubble_shape, shape)
        self.assertTrue(all(point.isVisible() for point in self.canvas.txtblkShapeControl.ctrlblock_group))
        self.canvas.undo_textedit()
        self.assertTrue(self.panel.formatpanel.bubbleShapeChecker.isChecked())
        self.assertTrue(self.control.isVisible())
        self.manager.updateTextBlkList()
        self.project.save()
        loaded = ProjImgTrans(self.directory.name).pages['01.png'][0]
        self.assertTrue(loaded.bubble_layout)
        self.assertEqual(loaded.bubble_shape, shape)
        self.canvas.redo_textedit()
        self.assertFalse(self.panel.formatpanel.bubbleShapeChecker.isChecked())

    def test_anchor_drag_previews_without_mutating_model_then_commits_once(self) -> None:
        self.enable()
        before = deepcopy(self.item.blk.to_dict())
        steps = self.canvas.text_undo_stack.count()
        document_steps = self.item.document().availableUndoSteps()
        text = self.item.toHtml()
        self.drag(0, 0, QPointF(-30, -20), release=False)
        self.assertTrue(self.control.dragging)
        self.assertEqual(self.item.blk.to_dict(), before)
        self.assertNotEqual(self.item.layout.flow_profile.shape, self.item.blk.bubble_shape)
        self.assertEqual(self.canvas.text_undo_stack.count(), steps)
        self.release_drag()
        self.assertEqual(self.canvas.text_undo_stack.count(), steps + 1)
        self.assertEqual(self.item.document().availableUndoSteps(), document_steps)
        self.assertEqual(self.item.toHtml(), text)
        self.assertLess(self.item.absBoundingRect(qrect=True).left(), 100)
        after = self.item.blk.bubble_shape
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.bubble_shape, before['bubble_shape'])
        self.assertEqual(self.item.absBoundingRect(qrect=True), QRectF(100, 80, 300, 200))
        self.canvas.redo_textedit()
        self.assertEqual(self.item.blk.bubble_shape, after)

    def test_rotation_grip_rotates_outline_and_text_with_one_undo(self) -> None:
        self.enable()
        view = self.canvas.gv
        owner = self.control.owner
        self.item.setAngle(-91)  # A clockwise quarter-turn crosses the atan2 boundary.
        shape = self.item.blk.bubble_shape
        original_text = self.item.toHtml()
        original_anchor = self.control.points[0].scenePos()
        steps = self.canvas.text_undo_stack.count()
        grip = self.control.rotation_handle
        start = view.mapFromScene(grip.scenePos())
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        self.assertEqual(self.canvas.text_undo_stack.count(), steps)
        center = view.mapFromScene(owner.visualCenterInScene())
        radial = start - center
        end = center + QPoint(-radial.y(), radial.x())
        self.drag_from(start, QPointF(end - start), release=False)
        self.assertAlmostEqual(self.item.rotation(), -1, delta=.6)
        self.assertEqual(self.item.angle, -91)
        self.assertLessEqual((view.mapFromScene(grip.scenePos()) - end).manhattanLength(), 2)
        self.assertNotEqual(original_anchor, self.control.points[0].scenePos())
        geometry_changed = Mock()
        self.item.visual_geometry_changed.connect(geometry_changed)
        self.release_drag()
        geometry_changed.assert_not_called()
        self.assertLessEqual((view.mapFromScene(grip.scenePos()) - end).manhattanLength(), 2)
        angle = self.item.rotation()
        self.assertEqual(self.item.angle, angle)
        self.assertEqual(self.item.blk.bubble_shape, shape)
        self.assertEqual(self.item.toHtml(), original_text)
        self.assertEqual(self.canvas.text_undo_stack.count(), steps + 1)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.angle, -91)
        self.assertEqual(self.control.points[0].scenePos(), original_anchor)
        self.assertEqual(view.mapFromScene(grip.scenePos()), start)
        self.canvas.redo_textedit()
        self.assertEqual(self.item.angle, angle)
        owner.setBlkItem(None)
        owner.setBlkItem(self.item)
        self.assertLessEqual((view.mapFromScene(grip.scenePos()) - end).manhattanLength(), 2)
        self.manager.updateTextBlkList()
        self.project.save()
        loaded = ProjImgTrans(self.directory.name).pages['01.png'][0]
        self.assertEqual((loaded.angle, loaded.bubble_shape), (angle, shape))

    def test_rotation_draft_cancels_on_escape_save_and_target_change(self) -> None:
        self.enable()
        self.host.canvas = self.canvas
        owner = self.control.owner
        for constrained in (True, False):
            if not constrained:
                self.panel.formatpanel.bubbleShapeChecker.click()
            steps = self.canvas.text_undo_stack.count()
            for cancel in (lambda: MainWindow.shortcutEscape(self.host),
                           self.manager.updateTextBlkList,
                           lambda: owner.setBlkItem(None)):
                owner.setBlkItem(self.item)
                self.drag_from(self.rotation_start(), QPointF(45, 0), release=False)
                self.assertNotEqual(self.item.rotation(), self.item.angle)
                cancel()
                self.assertIsNone(self.canvas.mouseGrabberItem())
                self.release_drag()
                self.assertEqual(self.item.rotation(), self.item.angle)
                self.assertEqual(self.canvas.text_undo_stack.count(), steps)

    def rotation_start(self) -> QPoint:
        if self.control.isVisible():
            point = self.control.rotation_handle.scenePos()
        else:
            top = self.control.owner.ctrlblock_group[1]
            point = top.mapToScene(QPointF(0, -12))
        return self.canvas.gv.mapFromScene(point)

    def test_lost_mouse_grab_discards_preview_and_preserves_redo(self) -> None:
        self.enable()
        owner = self.control.owner
        for gesture in ('anchor', 'bubble rotation', 'rectangle rotation'):
            with self.subTest(gesture=gesture):
                if gesture == 'rectangle rotation':
                    self.panel.formatpanel.bubbleShapeChecker.click()
                self.drag_from(self.rotation_start(), QPointF(30, 0))
                self.canvas.undo_textedit()
                stack = self.canvas.text_undo_stack
                index = stack.index()
                shape = self.item.blk.bubble_shape
                if gesture == 'anchor':
                    self.drag(0, 0, QPointF(-15, 8), release=False)
                    self.assertTrue(self.control.dragging)
                else:
                    self.drag_from(self.rotation_start(), QPointF(45, 0), release=False)
                    self.assertTrue(owner.rotating)
                self.item.grabMouse()
                self.assertIs(self.canvas.mouseGrabberItem(), self.item)
                self.item.ungrabMouse()
                self.release_drag()
                self.assertFalse(owner.rotating or self.control.dragging)
                self.assertFalse(owner.angleLabel.isVisible())
                self.assertEqual(self.item.rotation(), self.item.angle)
                if self.item.blk.bubble_layout:
                    self.assertEqual(self.item.layout.flow_profile.shape, shape)
                self.assertEqual(stack.index(), index)
                self.assertTrue(stack.canRedo())

    def test_pending_edits_can_change_selection_or_mouse_capture_during_press(self) -> None:
        self.enable()
        replacement = self.manager.addTextBlock(TextBlock(
            [410, 80, 540, 180], _bounding_rect=[410, 80, 130, 100], translation='Second'))
        owner = self.control.owner
        for target in (None, replacement, self.item):
            for gesture in ('rotation', 'anchor'):
                owner.setBlkItem(self.item)
                settle = Mock(side_effect=(self.item.grabMouse if target is self.item
                                           else lambda: owner.setBlkItem(target)))
                self.canvas.bubble_edit_started.connect(settle)
                try:
                    if gesture == 'rotation':
                        self.drag_from(self.rotation_start(), QPointF(35, 0))
                    else:
                        self.drag(0, 0, QPointF(-15, 8))
                finally:
                    self.canvas.bubble_edit_started.disconnect(settle)
                    if self.canvas.mouseGrabberItem() is self.item:
                        self.item.ungrabMouse()
                settle.assert_called_once()
                self.assertIs(owner.blk_item, target)
                self.assertFalse(owner.rotating or self.control.dragging)
                self.assertEqual((self.item.rotation(), replacement.rotation()), (0, 0))

    def test_rotation_uses_release_position_in_both_modes(self) -> None:
        self.enable()
        view = self.canvas.gv
        for constrained in (True, False):
            if not constrained:
                self.panel.formatpanel.bubbleShapeChecker.click()
            self.item.setAngle(0)
            self.item.setRotation(12.5)  # The Qt pose can precede a project-state sync.
            start = self.rotation_start()
            steps = self.canvas.text_undo_stack.count()
            QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(50, 0))
            self.assertGreater(self.item.angle, 15)
            self.assertEqual(self.canvas.text_undo_stack.count(), steps + 1)
            self.canvas.undo_textedit()
            self.assertEqual(self.item.angle, 12.5)

    def test_reset_angle_restores_each_block_and_skips_an_empty_change(self) -> None:
        self.enable()
        other = self.manager.addTextBlock(TextBlock(
            [410, 80, 540, 180], _bounding_rect=[410, 80, 130, 100], translation='Second'))
        for item, angle in ((self.item, -30), (other, 45)):
            item.setSelected(True)
            item.setAngle(angle)
        steps = self.canvas.text_undo_stack.count()
        self.manager.onResetAngle()
        self.assertEqual((self.item.angle, other.angle), (0, 0))
        self.manager.onResetAngle()
        self.assertEqual(self.canvas.text_undo_stack.count(), steps + 1)
        self.canvas.undo_textedit()
        self.assertEqual((self.item.angle, other.angle), (-30, 45))
        self.canvas.redo_textedit()
        self.assertEqual((self.item.angle, other.angle), (0, 0))

    def test_right_drag_from_rotation_grip_or_stem_begins_canvas_selection(self) -> None:
        self.enable()
        view = self.canvas.gv
        grip = view.mapFromScene(self.control.rotation_handle.scenePos())
        anchor = (self.control.points[0].scenePos() + self.control.points[3].scenePos()) / 2
        stem = (grip + view.mapFromScene(anchor)) / 2
        for start in (grip, stem):
            QTest.mousePress(view.viewport(), Qt.MouseButton.RightButton, pos=start)
            self.assertIsNotNone(self.canvas.rubber_band_origin)
            with patch.object(QMenu, 'exec', return_value=None):
                QTest.mouseRelease(view.viewport(), Qt.MouseButton.RightButton, pos=start)
            self.assertIsNone(self.canvas.rubber_band_origin)
            self.assertFalse(self.control.dragging)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=stem)
        self.assertIsNone(self.control.owner.blk_item)

    def test_rotation_grip_keeps_screen_gap_and_avoids_tangent_and_viewport_edge(self) -> None:
        self.enable()
        view = self.canvas.gv
        grip = self.control.rotation_handle
        top = (self.control.points[0].scenePos() + self.control.points[3].scenePos()) / 2
        gap = view.mapFromScene(top) - view.mapFromScene(grip.scenePos())
        self.assertEqual(gap.x(), 0)
        self.assertGreater(gap.y(), 0)
        self.item.setAngle(90)
        right = (self.control.points[0].scenePos() + self.control.points[3].scenePos()) / 2
        self.assertEqual(view.mapFromScene(grip.scenePos()) - view.mapFromScene(right),
                         QPoint(gap.y(), 0))
        self.item.setAngle(0)
        size = grip.deviceTransform(view.viewportTransform()).mapRect(grip.boundingRect()).size()
        shape = self.item.blk.bubble_shape
        nodes = list(shape.nodes)
        nodes[0] = (0, 0, .5, -gap.y() / shape.frame[3], 0, 0)
        self.item.set_bubble_shape(BubbleShape(shape.frame, tuple(nodes)), True, QRectF(*shape.frame))
        self.control.select_anchor(0, False)
        tangent = self.control.points[1]
        tangent_pos = view.mapFromScene(tangent.scenePos())
        self.assertIs(view.itemAt(tangent_pos), tangent)
        self.assertIs(view.itemAt(view.mapFromScene(grip.scenePos())), grip)
        self.item.set_bubble_shape(shape, True, QRectF(*shape.frame))
        self.canvas.scaleImage(1.5)
        self.app.processEvents()
        top = (self.control.points[0].scenePos() + self.control.points[3].scenePos()) / 2
        self.assertEqual(view.mapFromScene(top) - view.mapFromScene(grip.scenePos()), gap)
        self.assertEqual(grip.deviceTransform(view.viewportTransform()).mapRect(grip.boundingRect()).size(), size)
        view.verticalScrollBar().setValue(view.verticalScrollBar().value() + view.mapFromScene(top).y() - 4)
        self.app.processEvents()
        self.assertLess(view.mapFromScene(top).y(), gap.y())
        position = view.mapFromScene(grip.scenePos())
        self.assertGreater(position.y(), view.mapFromScene(top).y())
        self.assertIs(view.itemAt(position), grip)

    def test_zoomed_rotated_edge_keeps_a_reachable_grip(self) -> None:
        self.enable()
        self.canvas.scaleImage(5)
        self.item.setAngle(30)
        view = self.canvas.gv
        edge = self.control.points[9].scenePos() * .375 + self.control.points[0].scenePos() * .625
        pan = view.mapFromScene(edge) - QPoint(63, 117)
        view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + pan.x())
        view.verticalScrollBar().setValue(view.verticalScrollBar().value() + pan.y())
        self.app.processEvents()
        grip = self.control.rotation_handle
        self.assertIs(view.itemAt(view.mapFromScene(grip.scenePos())), grip)

    def test_fallback_stem_points_outside_a_narrow_reversed_outline(self) -> None:
        self.enable()
        rect = BubbleShape.rectangle((100, 80, 10, 1500))
        shape = BubbleShape(rect.frame, tuple(reversed(rect.nodes)))
        self.item.set_bubble_shape(shape, True, QRectF(*shape.frame))
        self.canvas.gv.verticalScrollBar().setValue(330)
        self.app.processEvents()
        links = self.control.links.path()
        self.assertTrue(self.control.rotation_handle.isVisible())
        self.assertFalse(self.control.path().contains(links.pointAtPercent(.25)))

    def test_anchor_drag_preserves_other_scene_points_with_rotation_and_padding(self) -> None:
        self.item.setAngle(23)
        self.enable()
        self.item.setStrokeWidth(.1)
        self.canvas.txtblkShapeControl.requestGeometryRefresh()
        before = [self.control.points[i * 3].scenePos() for i in range(4)]
        self.drag(0, 0, QPointF(-22, -17))
        self.assertFalse(self.control.dragging)
        self.assertNotEqual(self.control.points[0].scenePos(), before[0])
        for index in (1, 2, 3):
            delta = self.control.points[index * 3].scenePos() - before[index]
            self.assertLess(abs(delta.x()) + abs(delta.y()), 1e-5)

    def test_handles_insert_delete_and_shortcuts_preserve_text_block(self) -> None:
        self.enable()
        self.drag(0, 0, QPointF(25, 15), Qt.KeyboardModifier.AltModifier)
        self.assertTrue(self.control.is_smooth(0))
        self.control.select_anchor(0, False)
        anchor = self.control.points[0].scenePos()
        incoming = self.control.points[1].scenePos() - anchor
        self.drag(0, 2, QPointF(12, -9))
        self.assertTrue(self.control.is_smooth(0))
        moved_incoming = self.control.points[1].scenePos() - self.control.points[0].scenePos()
        self.assertAlmostEqual(incoming.x() ** 2 + incoming.y() ** 2,
                               moved_incoming.x() ** 2 + moved_incoming.y() ** 2)
        opposite = self.control.points[1].scenePos()
        self.drag(0, 2, QPointF(10, -12), Qt.KeyboardModifier.AltModifier)
        delta = self.control.points[1].scenePos() - opposite
        self.assertLess(abs(delta.x()) + abs(delta.y()), 1e-5)
        self.assertFalse(self.control.is_smooth(0))
        self.control.convert_selected(False)
        self.assertEqual(self.item.blk.bubble_shape.nodes[0][:2], self.item.blk.bubble_shape.nodes[0][2:4])
        midpoint = self.control.mapToScene(self.control.path().pointAtPercent(.4))
        self.control.insert_anchor(midpoint)
        self.assertEqual(len(self.item.blk.bubble_shape.nodes), 5)
        self.host.canvas = self.canvas
        MainWindow.shortcutDelete(self.host)
        self.assertEqual(len(self.item.blk.bubble_shape.nodes), 4)
        self.assertIn(self.item, self.manager.textblk_item_list)
        self.control.select_anchor(0, False)
        position = self.control.points[0].scenePos()
        QTest.keyClick(self.canvas.gv.viewport(), Qt.Key.Key_Right)
        delta = self.control.points[0].scenePos() - position
        self.assertAlmostEqual(delta.x(), 1.)
        self.assertAlmostEqual(delta.y(), 0.)

    def test_draft_cancels_at_escape_save_selection_and_history_boundaries(self) -> None:
        self.enable()
        for cancel in (lambda: MainWindow.shortcutEscape(self.host),
                       self.panel.formatpanel.resolve_text_transform_edits_for_save,
                       self.manager.updateTextBlkList,
                       self.canvas.clear_states, self.canvas.undo_textedit,
                       lambda: self.canvas.txtblkShapeControl.setBlkItem(None)):
            self.host.canvas = self.canvas
            self.canvas.txtblkShapeControl.setBlkItem(self.item)
            before = self.item.blk.bubble_shape
            self.drag(0, 0, QPointF(-15, 10), release=False)
            self.assertTrue(self.control.dragging)
            cancel()
            self.assertFalse(self.control.dragging)
            self.assertIsNone(self.canvas.mouseGrabberItem())
            self.release_drag()
            self.control.finish_drag()
            if not self.item.blk.bubble_layout:
                self.canvas.redo_textedit()
            self.assertEqual(self.item.blk.bubble_shape, before)

    def reframe(self, frame: QRectF) -> None:
        """Press 重新框选, then drag ``frame`` (page coordinates) on the canvas."""
        self.panel.formatpanel.reframeButton.click()
        self.assertTrue(self.canvas.reframe_session.active)
        self.drag_frame(frame)

    def drag_frame(self, frame: QRectF, release: bool = True) -> None:
        start, end = (self.canvas.gv.mapFromScene(self.canvas.textLayer.mapToScene(point))
                      for point in (frame.topLeft(), frame.bottomRight()))
        self.drag_from(start, QPointF(end - start), release=release)

    def reframe_state(self) -> tuple:
        item = self.item
        return (item.absBoundingRect(qrect=True), item.blk.bubble_layout, item.blk.bubble_shape,
                item.layout.max_font_size(to_px=True), item.toHtml())

    def test_saved_size_keeps_bubble_ocr_area_and_history(self) -> None:
        self.enable()
        self.item.blk.xyxy = [140, 90, 368, 250]
        area = list(self.item.blk.xyxy)
        panel = self.panel.formatpanel
        panel.remember_font_size(16)
        before = self.reframe_state()
        self.canvas.text_undo_stack.clear()
        with patch.object(self.manager, '_format_notice'):
            panel.savedSizeButton.click()
            after = self.reframe_state()
            self.assertAlmostEqual(after[3], 16, delta=.1)
            self.assertEqual(after[:3], before[:3])
            self.assertEqual(self.item.blk.xyxy, area)
            self.assertEqual(self.canvas.text_undo_stack.count(), 1)
            self.canvas.undo_textedit()
            self.assertEqual(self.reframe_state(), before)
            self.assertEqual(self.item.blk.xyxy, area)
            panel.extractSizeButton.click()
            panel.savedSizeButton.click()
            self.assertEqual(self.reframe_state(), before)
            self.assertTrue(self.canvas.text_undo_stack.canRedo())
            self.canvas.redo_textedit()
            self.assertEqual(self.reframe_state(), after)
            self.assertEqual(self.item.blk.xyxy, area)

    def add_short_dialogue(self, size: float, label: str = 'text') -> TextBlkItem:
        return self.manager.addTextBlock(TextBlock(
            [80, 80, 420, 320], _bounding_rect=[80, 80, 340, 240], translation='Yes',
            label=label, fontformat=FontFormat(font_family=CJK_FONT, font_size=size)))

    def open_size_menu(self) -> QMenu:
        panel = self.panel.formatpanel
        button = panel.savedSizeButton
        pt = button.rect().center()
        QApplication.sendEvent(button, QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, pt, button.mapToGlobal(pt)))
        self.assertTrue(panel.savedSizeMenu.isVisible())
        return panel.savedSizeMenu

    def test_saved_size_label_does_not_move_neighbouring_buttons_or_canvas(self) -> None:
        panel = self.panel.formatpanel
        # Exercise the row at its natural minimum width even on a wide test host.
        self.host.layout().setStretch(0, 1)
        panel.setStyleSheet('QPushButton#FontSizeAction { font-size: 22px; padding: 0 6px; }')
        buttons = [panel.commonSizeButton, panel.extractSizeButton, panel.savedSizeButton]

        def positions() -> list[QRectF]:
            QTest.qWait(30)
            return [QRectF(widget.geometry()) for widget in [self.canvas.gv, self.panel, *buttons]]

        original = positions()
        for size in (13., 13.4, 18.7, 115.2, 9., 999.9, 1000.):
            panel.remember_font_size(size)
            self.assertEqual(positions(), original, size)
            for button in buttons:
                self.assertGreaterEqual(button.width(), button.fontMetrics().horizontalAdvance(button.text()))
        panel.clear_saved_font_size()
        self.assertEqual(positions(), original)

    def test_saved_size_feedback_keeps_chapter_notice_out_of_the_page_layout(self) -> None:
        button = self.panel.formatpanel.savedSizeButton
        with patch.object(self.host, 'portable_chapter', create=True) as chapter, \
                patch('ballontranslator.ui.text_engine.editing.manager.QToolTip.showText') as hint:
            self.panel.formatpanel.extractSizeButton.click()
            self.assertEqual(button.text(), '使用字号 24')
            hint.assert_not_called()
            chapter.ui.notify.assert_not_called()
            self.canvas.clearSelection()
            button.click()
            self.assertIn('请先选中', hint.call_args.args[1])
            chapter.ui.notify.assert_not_called()

    def test_saved_size_is_explicit_and_changes_only_selected_sizes_in_one_step(self) -> None:
        panel = self.panel.formatpanel
        button = panel.savedSizeButton
        target = self.manager.addTextBlock(TextBlock(
            [85, 90, 340, 211], _bounding_rect=[80, 80, 340, 240], translation='Yes',
            fontformat=FontFormat(font_family=CJK_FONT, font_size=36, vertical=True,
                                  frgb=[32, 115, 201], stroke_width=.2, srgb=[255] * 3)))
        other = self.add_short_dialogue(18)
        before = [item.toHtml() for item in (self.item, target, other)]
        previous = target.get_fontformat()
        frame, area = target.absBoundingRect(), list(target.blk.xyxy)
        global_before = panel.global_format.deepcopy()
        self.canvas.text_undo_stack.clear()
        with patch.object(self.manager, '_format_notice'):
            self.assertEqual(button.text(), '使用字号')
            self.assertFalse(button.isEnabled())
            QTest.mouseClick(panel.extractSizeButton, Qt.MouseButton.LeftButton)
            self.assertEqual(button.text(), '使用字号 24')
            self.canvas.clearSelection()
            target.setSelected(True)
            other.setSelected(True)
            self.assertEqual([item.toHtml() for item in (self.item, target, other)], before)
            self.assertEqual(self.canvas.text_undo_stack.count(), 0)
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        for item in (target, other):
            self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 24, delta=.1)
        self.assertEqual(self.item.toHtml(), before[0])
        after_frame = target.absBoundingRect()
        self.assertEqual(target.blk.xyxy, area)
        self.assertEqual(target.toPlainText(), 'Yes')
        current = target.get_fontformat()
        previous.font_size = current.font_size
        self.assertEqual(previous, current)
        self.assertEqual(panel.global_format, global_before)
        self.canvas.undo_textedit()
        self.assertEqual(target.absBoundingRect(), frame)
        self.assertEqual(target.blk.xyxy, area)
        self.assertEqual([item.toHtml() for item in (self.item, target, other)], before)
        self.canvas.redo_textedit()
        self.assertEqual(target.absBoundingRect(), after_frame)
        self.assertEqual(target.blk.xyxy, area)
        self.assertAlmostEqual(target.layout.max_font_size(to_px=True), 24, delta=.1)

    def test_saved_size_replaces_and_clears_without_applying(self) -> None:
        panel = self.panel.formatpanel
        button = panel.savedSizeButton
        source = self.add_short_dialogue(18.5)
        target = self.add_short_dialogue(32)
        with patch.object(self.manager, '_format_notice') as notice:
            panel.extractSizeButton.click()
            self.canvas.clearSelection()
            source.setSelected(True)
            before = source.toHtml()
            QTest.mouseClick(panel.extractSizeButton, Qt.MouseButton.LeftButton)
            self.assertEqual(source.toHtml(), before)
            self.assertEqual(button.text(), '使用字号 18.5')
            self.canvas.clearSelection()
            target.setSelected(True)
            button.click()
            self.assertAlmostEqual(target.layout.max_font_size(to_px=True), 18.5, delta=.1)
            after = target.toHtml()
            self.canvas.clearSelection()
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
            self.assertIn('请先选中', notice.call_args.args[0])
            self.assertAlmostEqual(panel.saved_font_size, 18.5, delta=.1)
            self.assertEqual(target.toHtml(), after)
            menu = self.open_size_menu()
            self.assertEqual([action.text() for action in menu.actions()], ['当前页全部使用', '清空'])
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(menu.actions()[1]).center())
            self.assertIsNone(panel.saved_font_size)
            self.assertEqual(button.text(), '使用字号')
            self.assertFalse(button.isEnabled())
            target.setSelected(True)
            button.click()
            self.assertEqual(target.toHtml(), after)
            self.assertIsNone(panel.saved_font_size)

    def test_saved_size_right_click_applies_page_without_selection_in_one_step(self) -> None:
        panel = self.panel.formatpanel
        small = self.add_short_dialogue(14)
        large = self.add_short_dialogue(66, 'onomatopoeia')
        empty = self.manager.addTextBlock(TextBlock(
            [20, 50, 85, 150], _bounding_rect=[20, 50, 65, 100], translation='  '))
        items = [self.item, small, large, empty]
        before = [(item.toHtml(), item.absBoundingRect(), list(item.blk.xyxy)) for item in items]
        panel.extractSizeButton.click()
        self.canvas.clearSelection()
        self.canvas.text_undo_stack.clear()
        global_before = panel.global_format.deepcopy()
        with patch.object(self.manager, '_format_notice'):
            menu = self.open_size_menu()
            self.assertEqual([item.toHtml() for item in items], [state[0] for state in before])
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(panel.applyPageSizeAction).center())
            self.assertEqual(self.canvas.text_undo_stack.count(), 1)
            for item in (small, large):
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 24, delta=.1)
            self.assertEqual(self.item.toHtml(), before[0][0])
            self.assertEqual(empty.toHtml(), before[-1][0])
            self.assertEqual(self.canvas.selected_text_items(), [])
            self.assertEqual(panel.global_format, global_before)
            after = [(item.toHtml(), item.absBoundingRect(), list(item.blk.xyxy)) for item in items]
            self.assertEqual([state[2] for state in after], [state[2] for state in before])
            panel.applyPageSizeAction.trigger()
            self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        self.canvas.undo_textedit()
        self.assertEqual([(item.toHtml(), item.absBoundingRect(), list(item.blk.xyxy)) for item in items], before)
        self.canvas.redo_textedit()
        self.assertEqual([(item.toHtml(), item.absBoundingRect(), list(item.blk.xyxy)) for item in items], after)

    def test_saved_size_preserves_relative_sizes_and_earlier_typing(self) -> None:
        panel = self.panel.formatpanel
        self.item.startEdit()
        cursor = self.item.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText('!')
        cursor.setPosition(0)
        cursor.setPosition(3, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setFontPointSize(30)
        cursor.mergeCharFormat(fmt)
        self.item.endEdit()
        panel.extractSizeButton.click()
        maximum = self.item.layout.max_font_size(to_px=True)
        self.assertAlmostEqual(panel.saved_font_size, maximum, delta=.1)
        panel.remember_font_size(maximum * 1.5)
        before = self.reframe_state()
        count = self.canvas.text_undo_stack.count()
        with patch.object(self.manager, '_format_notice'):
            panel.savedSizeButton.click()
        self.assertEqual(self.canvas.text_undo_stack.count(), count + 1)
        self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), maximum * 1.5, delta=.1)
        self.assertAlmostEqual(self.item.minFontSize(), 36, delta=.1)
        self.canvas.undo_textedit()
        self.assertEqual(self.reframe_state(), before)
        self.canvas.undo_textedit()
        self.canvas.undo_textedit()
        self.assertFalse(self.item.toPlainText().endswith('!'))

    def test_saved_size_does_not_follow_source_or_leak_into_another_project(self) -> None:
        panel = self.panel.formatpanel
        with patch.object(self.manager, '_format_notice'):
            panel.extractSizeButton.click()
            panel.on_param_changed('font_size', 16)
        self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), 16, delta=.1)
        self.assertAlmostEqual(panel.saved_font_size, 24, delta=.1)
        menu = self.open_size_menu()
        self.manager.clearSceneTextitems(SceneTextReplacementReason.PAGE_CHANGE)
        self.assertFalse(menu.isVisible())
        self.assertAlmostEqual(panel.saved_font_size, 24, delta=.1)
        self.manager.clearSceneTextitems(SceneTextReplacementReason.PROJECT_RELOAD)
        self.assertIsNone(panel.saved_font_size)
        self.assertEqual(panel.savedSizeButton.text(), '使用字号')

    def test_saved_size_matches_manual_reflow_even_when_old_frame_is_too_small(self) -> None:
        panel = self.panel.formatpanel
        manual = self.manager.addTextBlock(deepcopy(self.item.blk))
        large = self.add_short_dialogue(88)
        large.setSelected(True)
        self.assertFalse(panel.extractSizeButton.isEnabled())
        self.item.setSelected(False)
        before = self.reframe_state()
        with patch.object(self.manager, '_format_notice') as notice:
            panel.extractSizeButton.click()
            self.canvas.clearSelection()
            self.manager.extract_selected_font_size()
            self.assertAlmostEqual(panel.saved_font_size, 88, delta=.1)
            manual.setSelected(True)
            panel.on_param_changed('font_size', 88)
            self.canvas.clearSelection()
            self.item.setSelected(True)
            self.canvas.text_undo_stack.clear()
            panel.savedSizeButton.click()
            self.assertNotIn('放不下', notice.call_args.args[0])
            self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), 88, delta=.1)
            self.assertEqual(self.item.absBoundingRect(), manual.absBoundingRect())
            self.assertGreater(self.item.absBoundingRect()[3], before[0].height())
            self.assertEqual(self.canvas.text_undo_stack.count(), 1)
            self.canvas.undo_textedit()
            self.assertEqual(self.reframe_state(), before)
            self.assertEqual(self.item.blk._bounding_rect, self.item.absBoundingRect())
            self.assertEqual(panel.fontsizebox.getFontSize(), '24')
            self.canvas.redo_textedit()
            self.assertEqual(self.item.absBoundingRect(), manual.absBoundingRect())
            self.assertEqual(panel.fontsizebox.getFontSize(), '88')
            self.assertTrue(self.canvas.reframe_session.start(self.item))
            self.assertFalse(panel.savedSizeButton.isEnabled())
            self.canvas.reframe_session.cancel()
            self.assertTrue(panel.savedSizeButton.isEnabled())

    def test_selecting_vertical_dialogue_keeps_canvas_and_sidebar_in_place(self) -> None:
        vertical = self.manager.addTextBlock(TextBlock(
            [440, 60, 550, 260], _bounding_rect=[440, 60, 110, 200], translation='Hi',
            fontformat=FontFormat(font_family=CJK_FONT, font_size=29.3, vertical=True)))
        # Bare offscreen checkboxes are tiny. Exercise the icon row as the
        # limiting row, as in the themed editor, without loading the icon cache.
        self.panel.formatpanel.setStyleSheet(
            'AlignmentChecker::indicator, QFontChecker::indicator { width: 36px; }')
        self.host.layout().setStretch(0, 1)
        self.canvas.clearSelection()
        self.manager._update_selection_panels([])
        QTest.qWait(30)
        initial = self.canvas.gv.geometry()
        group = self.panel.formatpanel.alignBtnGroup
        for target in (vertical, self.item, vertical, None):
            self.canvas.clearSelection()
            if target is not None:
                target.setSelected(True)
            self.manager._update_selection_panels(self.canvas.selected_text_items())
            QTest.qWait(30)
            self.assertEqual(group.alignLevelTopsChecker.isVisible(), target is vertical)
            self.assertEqual(self.canvas.gv.geometry(), initial)

    def test_size_buttons_work_with_presets_hidden_and_return_focus_to_canvas(self) -> None:
        panel = self.panel.formatpanel
        panel.textstyle_panel.view_widget.hide()
        self.app.processEvents()
        for button in (panel.commonSizeButton, panel.extractSizeButton, panel.savedSizeButton):
            self.assertTrue(button.isVisible())
        self.add_short_dialogue(16)
        self.add_short_dialogue(16)
        self.canvas.text_undo_stack.clear()
        before = self.reframe_state()
        with patch.object(self.manager, '_format_notice') as notice:
            QTest.mouseClick(panel.commonSizeButton, Qt.MouseButton.LeftButton)
            self.assertIn('16.0 px', notice.call_args.args[0])
            self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), 16, delta=.1)
            self.assertTrue(self.canvas.gv.hasFocus())
            self.canvas.undo_textedit()
            self.assertEqual(self.reframe_state(), before)
            panel.extractSizeButton.click()
            self.assertTrue(self.canvas.text_undo_stack.canRedo())
        self.assertIsNone(panel.active_text_style_label())

    def test_size_buttons_explain_inline_editing_without_changing_text(self) -> None:
        panel = self.panel.formatpanel
        panel.remember_font_size(16)
        self.item.startEdit()
        before = self.reframe_state()
        with patch.object(self.manager, '_format_notice') as notice:
            for button in (panel.commonSizeButton, panel.savedSizeButton):
                notice.reset_mock()
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                self.assertIn('结束文字编辑', notice.call_args.args[0])
                self.assertTrue(self.item.isEditing())
                self.assertEqual(self.reframe_state(), before)
            panel.applyPageSizeAction.trigger()
            self.assertEqual(self.reframe_state(), before)
            self.item.endEdit()
            QTest.mouseClick(panel.savedSizeButton, Qt.MouseButton.LeftButton)
            self.assertAlmostEqual(self.item.layout.max_font_size(to_px=True), 16, delta=.1)

    def test_size_buttons_disable_without_selection_and_during_reframe(self) -> None:
        panel = self.panel.formatpanel
        buttons = [panel.commonSizeButton, panel.extractSizeButton]
        self.canvas.clearSelection()
        self.assertFalse(any(button.isEnabled() for button in buttons))
        self.item.setSelected(True)
        self.assertTrue(all(button.isEnabled() for button in buttons))
        self.assertTrue(self.canvas.reframe_session.start(self.item))
        self.assertFalse(any(button.isEnabled() for button in buttons))
        self.canvas.reframe_session.cancel()
        self.assertTrue(all(button.isEnabled() for button in buttons))

    def test_common_size_uses_page_mode_and_ignores_sound_effects(self) -> None:
        others = [self.item] + [self.add_short_dialogue(size) for size in (18, 18, 36, 48)]
        others.extend(self.add_short_dialogue(60, 'onomatopoeia') for _ in range(3))
        target = self.add_short_dialogue(52)
        self.canvas.clearSelection()
        target.setSelected(True)
        before = [item.toHtml() for item in others]
        panel = self.panel.formatpanel
        with patch.object(self.manager, '_format_notice') as notice:
            QTest.mouseClick(panel.commonSizeButton, Qt.MouseButton.LeftButton)
            self.assertIn('18.0 px', notice.call_args.args[0])
            self.assertAlmostEqual(target.layout.max_font_size(to_px=True), 18, delta=.1)
            self.canvas.undo_textedit()
            self.assertAlmostEqual(target.layout.max_font_size(to_px=True), 52, delta=.1)
        self.assertEqual([item.toHtml() for item in others], before)
        self.assertIsNone(panel.active_text_style_label())

    def test_mode_falls_back_only_for_unique_sizes_and_resolves_tied_modes(self) -> None:
        from ballontranslator.ui.text_engine.editing.manager import _common_font_size
        self.assertAlmostEqual(_common_font_size([17.99, 18.01, 25, 34, 51]), 18)
        self.assertEqual(_common_font_size([60, 60, 18, 18]), 18)
        self.assertEqual(_common_font_size([18.2, 18.2, 18.1, 18.1]), 18.1)
        self.assertEqual(_common_font_size([18, 18, 38, 42, 42]), 42)
        self.add_short_dialogue(16)
        target = self.add_short_dialogue(44)
        self.canvas.clearSelection()
        target.setSelected(True)
        with patch.object(self.manager, '_format_notice') as notice:
            QTest.mouseClick(self.panel.formatpanel.commonSizeButton, Qt.MouseButton.LeftButton)
        self.assertIn('采用中位数', notice.call_args.args[0])
        self.assertAlmostEqual(target.layout.max_font_size(to_px=True), 24, delta=.1)

    def test_common_size_multiple_selection_has_its_own_mode_and_one_undo(self) -> None:
        outside = [self.add_short_dialogue(32) for _ in range(4)]
        selected = [self.add_short_dialogue(size) for size in (18, 18, 34, 48, 56)]
        self.canvas.clearSelection()
        for item in selected:
            item.setSelected(True)
        before = [item.toHtml() for item in selected + outside]
        self.canvas.text_undo_stack.clear()
        with patch.object(self.manager, '_format_notice'):
            QTest.mouseClick(self.panel.formatpanel.commonSizeButton, Qt.MouseButton.LeftButton)
        self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        for item in selected:
            self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 18, delta=.1)
        self.assertEqual([item.toHtml() for item in outside], before[len(selected):])
        self.canvas.undo_textedit()
        self.assertEqual([item.toHtml() for item in selected + outside], before)

    def test_median_limits_one_long_translation_and_undo_restores_all(self) -> None:
        second, third, fourth = [self.add_short_dialogue(size) for size in (40, 52, 64)]
        items = [self.item, second, third, fourth]
        for item in items:
            item.setSelected(True)
        before = [item.toHtml() for item in items]
        frames = [item.absBoundingRect(qrect=True) for item in items]
        self.canvas.text_undo_stack.clear()
        with patch.object(self.manager, '_format_notice') as notice:
            self.manager.apply_common_font_size()
            self.assertIn('46.0', notice.call_args.args[0])
        self.assertEqual(self.canvas.text_undo_stack.count(), 1)
        self.assertLess(self.item.layout.max_font_size(to_px=True), 46)
        for item, frame in zip(items, frames):
            if item is not self.item:
                self.assertAlmostEqual(item.layout.max_font_size(to_px=True), 46, delta=.1)
            self.assertEqual(item.absBoundingRect(qrect=True), frame)
            self.assertFalse(fit_text_in_shape(item, auto_size=False).overflow)
        after = [item.toHtml() for item in items]
        self.canvas.undo_textedit()
        self.assertEqual([item.toHtml() for item in items], before)
        self.canvas.redo_textedit()
        self.assertEqual([item.toHtml() for item in items], after)

    def test_median_grows_tight_box_to_a_size_between_original_and_target(self) -> None:
        first = self.add_short_dialogue(12)
        first.setRect([80, 80, 70, 100])
        other = self.add_short_dialogue(100)
        self.canvas.clearSelection()
        first.setSelected(True)
        other.setSelected(True)
        frame = first.absBoundingRect(qrect=True)
        with patch.object(self.manager, '_format_notice') as notice:
            self.manager.apply_common_font_size()
        fitted = first.layout.max_font_size(to_px=True)
        self.assertGreater(fitted, 12)
        self.assertLess(fitted, 56)
        self.assertIn('可容纳', notice.call_args.args[0])
        self.assertEqual(first.absBoundingRect(qrect=True), frame)
        self.assertFalse(fit_text_in_shape(first, auto_size=False).overflow)
        self.assertAlmostEqual(other.layout.max_font_size(to_px=True), 56, delta=.1)

    def test_one_selected_uses_page_median_but_only_changes_that_item(self) -> None:
        small = self.add_short_dialogue(14)
        large = self.add_short_dialogue(48)
        effect = self.add_short_dialogue(70, 'onomatopoeia')
        self.canvas.clearSelection()
        large.setSelected(True)
        others = [self.item, small, effect]
        before = [item.toHtml() for item in others]
        with patch.object(self.manager, '_format_notice'):
            QTest.mouseClick(self.panel.formatpanel.commonSizeButton, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(large.layout.max_font_size(to_px=True), 24, delta=.1)
        self.assertEqual([item.toHtml() for item in others], before)

    def test_reframe_keeps_text_and_format_and_is_one_undo_step(self) -> None:
        self.enable()
        kept = self.item.fontformat.to_serializable_dict()
        before = self.reframe_state()
        frame = QRectF(150, 120, 160, 120)
        self.reframe(frame)
        button = self.panel.formatpanel.reframeButton
        self.assertFalse(self.canvas.reframe_session.active)
        self.assertFalse(button.isChecked())
        self.assertEqual(button.text(), '重新框选')
        self.assertTrue(self.item.isSelected())
        rect, bubble, shape, size, _ = after = self.reframe_state()
        for drawn, expected in zip(rect.getRect(), frame.getRect()):
            self.assertAlmostEqual(drawn, expected, delta=2)
        self.assertFalse(bubble)
        self.assertIsNone(shape)
        self.assertFalse(self.panel.formatpanel.bubbleShapeChecker.isChecked())
        # The page fits saved text without growing it past its current size.
        self.assertLess(size, before[3])
        self.assertEqual(self.item.toPlainText(), 'Hello world. This text wraps inside the editable bubble.')
        changed = {key for key, value in self.item.fontformat.to_serializable_dict().items() if kept.get(key) != value}
        self.assertLessEqual(changed, {'font_size'})
        self.canvas.undo_textedit()
        self.assertEqual(self.reframe_state(), before)
        self.assertTrue(self.panel.formatpanel.bubbleShapeChecker.isChecked())
        self.canvas.redo_textedit()
        self.assertEqual(self.reframe_state(), after)
        self.manager.updateTextBlkList()
        self.project.save()
        loaded = ProjImgTrans(self.directory.name).pages['01.png'][0]
        self.assertFalse(loaded.bubble_layout)
        self.assertEqual(loaded.translation, self.item.toPlainText())
        for saved, expected in zip(loaded.bounding_rect(), rect.getRect()):
            self.assertAlmostEqual(saved, expected, delta=1)

    def test_reframe_cancels_without_changing_the_box(self) -> None:
        button = self.panel.formatpanel.reframeButton
        session = self.canvas.reframe_session
        menus = Mock()
        self.canvas.context_menu_requested.connect(menus)
        before = self.reframe_state()
        center = self.canvas.gv.mapFromScene(self.item.sceneBoundingRect().center())
        self.host.canvas = self.canvas
        cancels = {
            'escape': lambda: MainWindow.shortcutEscape(self.host),
            'button': button.click,
            'right button': lambda: (QTest.mousePress(self.canvas.gv.viewport(), Qt.MouseButton.RightButton,
                                                      Qt.KeyboardModifier.NoModifier, center),
                                     QTest.mouseRelease(self.canvas.gv.viewport(), Qt.MouseButton.RightButton,
                                                        Qt.KeyboardModifier.NoModifier, center)),
            'selection': lambda: self.item.setSelected(False),
            'undo': self.canvas.undo_textedit,
        }
        for name, cancel in cancels.items():
            with self.subTest(cancel=name):
                self.item.setSelected(True)
                self.manager._update_selection_panels([self.item])
                button.click()
                self.assertTrue(session.active)
                self.assertTrue(button.isChecked())
                self.assertEqual(button.text(), '在图上拖出新框（Esc 取消）')
                # A click without a drag keeps waiting for a frame.
                self.drag_from(center, QPointF(1, 1))
                self.assertTrue(session.active)
                cancel()
                self.app.processEvents()
                self.assertFalse(session.active)
                self.assertFalse(button.isChecked())
                self.assertEqual(button.text(), '重新框选')
                self.assertEqual(self.reframe_state(), before)
                self.assertEqual(self.canvas.text_undo_stack.count(), 0)
        menus.assert_not_called()

    def test_a_frame_the_text_does_not_fit_leaves_the_box_and_asks_for_a_bigger_one(self) -> None:
        stack = self.canvas.text_undo_stack
        session = self.canvas.reframe_session
        button = self.panel.formatpanel.reframeButton
        before = self.reframe_state()
        frame = QRectF(150, 120, 160, 120)
        self.reframe(frame)
        self.canvas.undo_textedit()
        self.assertTrue(stack.canRedo())
        # The sentence cannot fit 12 by 10 pixels even at its smallest size.
        self.reframe(QRectF(150, 120, 12, 10))
        self.assertEqual(self.reframe_state(), before)
        # Nothing joins the history, and the step undone before can still be redone.
        self.assertEqual((stack.count(), stack.index(), stack.canRedo()), (1, 0, True))
        self.assertTrue(session.active)
        self.assertIs(session.item, self.item)
        self.assertEqual((button.isChecked(), button.text()), (True, '框太小，放不下，请画大一些（Esc 取消）'))
        self.drag_frame(frame)
        self.assertFalse(session.active)
        self.assertEqual(button.text(), '重新框选')
        self.assertEqual(stack.count(), 1)
        for drawn, expected in zip(self.item.absBoundingRect(qrect=True).getRect(), frame.getRect()):
            self.assertAlmostEqual(drawn, expected, delta=2)

    def test_a_frame_refused_or_undone_leaves_the_detected_area_as_it_was(self) -> None:
        # Detection found the text in a narrower area than the box it is lettered in; OCR and inpainting read it.
        self.item.blk.xyxy = area = [180, 100, 320, 260]
        self.reframe(QRectF(150, 120, 12, 10))
        self.assertEqual(self.item.blk.xyxy, area)
        self.canvas.reframe_session.cancel()
        frame = QRectF(150, 120, 160, 120)

        def follows_frame() -> None:
            for got, expected in zip(self.item.blk.xyxy, (frame.left(), frame.top(), frame.right(), frame.bottom())):
                self.assertAlmostEqual(got, expected, delta=2)

        self.reframe(frame)
        follows_frame()
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.xyxy, area)
        self.canvas.redo_textedit()
        follows_frame()
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.xyxy, area)
        self.manager.updateTextBlkList()
        self.project.save()
        self.assertEqual(ProjImgTrans(self.directory.name).pages['01.png'][0].xyxy, area)

    def test_a_frame_keeps_its_drawn_size_when_the_page_is_opened_again(self) -> None:
        # At half size, one short vertical line with an outline.
        self.manager.clearSceneTextitems()
        block = TextBlock([213, 20, 247, 219], _bounding_rect=[196, 20, 68, 199], translation='赶上末班…！',
                          det_model='koharu', _detected_font_size=26.9,
                          fontformat=FontFormat(font_family=CJK_FONT, font_size=26.9, vertical=True,
                                                vertical_alignment=1, stroke_width=0.2))
        self.project.pages['01.png'] = [block]
        self.item = self.manager.addTextBlock(block)
        self.item.setSelected(True)
        self.manager._update_selection_panels([self.item])
        # Sizes whose ink fits these frames while fitting take a second column once laid out afresh.
        for frame in (QRectF(300, 100, 20, 120), QRectF(300, 100, 40, 200)):
            with self.subTest(frame=frame.getRect()):
                self.reframe(frame)
                self.assertFalse(self.canvas.reframe_session.active)
                self.manager.updateTextBlkList()
                self.project.save()
                reopened = TextBlkItem(ProjImgTrans(self.directory.name).pages['01.png'][0], 0)
                self.addCleanup(reopened.deleteLater)
                for got, expected in zip(reopened.absBoundingRect(qrect=True).getRect(), frame.getRect()):
                    self.assertAlmostEqual(got, expected, delta=2)
                self.canvas.undo_textedit()

    def test_the_frame_of_a_turned_box_is_shown_where_the_turned_text_will_lie(self) -> None:
        self.item.setAngle(30)
        self.panel.formatpanel.reframeButton.click()
        self.drag_frame(QRectF(150, 120, 160, 120), release=False)
        preview = self.canvas.reframe_session._preview
        shown = preview.mapToScene(preview.rect())
        self.release_drag()
        landed = self.item.mapToScene(self.item.logical_unpadded_rect())
        self.assertEqual(self.item.rotation(), 30)
        for dashed, text in zip(shown, landed):
            self.assertAlmostEqual(dashed.x(), text.x(), delta=2)
            self.assertAlmostEqual(dashed.y(), text.y(), delta=2)

    def test_move_and_other_tools_do_not_start_while_a_frame_is_drawn(self) -> None:
        before = self.reframe_state()
        self.panel.formatpanel.reframeButton.click()
        for key in (Qt.Key.Key_G, Qt.Key.Key_S):
            with self.subTest(key=key):
                QTest.keyClick(self.canvas.gv.viewport(), key)
                self.app.processEvents()
                self.assertFalse(self.canvas.text_move_session.active)
                self.assertTrue(self.canvas.reframe_session.active)
        self.assertFalse(self.canvas.text_move_session.start())
        QTest.keyClick(self.canvas.gv.viewport(), Qt.Key.Key_Escape)
        self.assertFalse(self.canvas.reframe_session.active)
        self.assertEqual(self.reframe_state(), before)
        # Without a frame being drawn, G moves as before.
        QTest.keyClick(self.canvas.gv.viewport(), Qt.Key.Key_G)
        self.assertTrue(self.canvas.text_move_session.active)
        self.canvas.text_move_session.cancel()

    def test_reframe_needs_exactly_one_selected_box(self) -> None:
        button = self.panel.formatpanel.reframeButton
        self.assertTrue(button.isEnabled())
        block = TextBlock([300, 250, 420, 330], _bounding_rect=[300, 250, 120, 80], translation='Second',
                          fontformat=FontFormat(font_family=CJK_FONT, font_size=24))
        self.project.pages['01.png'].append(block)
        other = self.manager.addTextBlock(block)
        other.setSelected(True)
        self.manager._update_selection_panels([self.item, other])
        self.assertFalse(button.isEnabled())
        self.item.setSelected(False)
        other.setSelected(False)
        self.manager._update_selection_panels([])
        self.assertFalse(button.isEnabled())
        button.click()
        self.assertFalse(self.canvas.reframe_session.active)

    def test_curve_double_click_and_anchor_context_menu_use_canvas_input(self) -> None:
        self.enable()
        view = self.canvas.gv
        position = view.mapFromScene(self.control.mapToScene(self.control.path().pointAtPercent(.125)))
        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=position)
        self.app.processEvents()
        self.assertEqual(len(self.item.blk.bubble_shape.nodes), 5)
        generic_menu = Mock()
        self.canvas.context_menu_requested.connect(generic_menu)
        position = view.mapFromScene(self.control.points[0].scenePos())
        with patch.object(QMenu, 'exec_', return_value=None) as menu:
            QTest.mouseClick(view.viewport(), Qt.MouseButton.RightButton, pos=position)
        menu.assert_called_once()
        generic_menu.assert_not_called()
        self.assertIsNone(self.canvas.rubber_band_origin)

    def test_only_left_double_click_on_anchor_converts_its_handles(self) -> None:
        self.enable()
        self.drag(0, 0, QPointF(25, 15), Qt.KeyboardModifier.AltModifier)
        shape = self.item.blk.bubble_shape
        view = self.canvas.gv
        for button, part in ((Qt.MouseButton.LeftButton, 1), (Qt.MouseButton.RightButton, 0)):
            position = view.mapFromScene(self.control.points[part].scenePos())
            with patch.object(QMenu, 'exec_', return_value=None):
                QTest.mouseClick(view.viewport(), button, pos=position)
                QTest.mouseDClick(view.viewport(), button, pos=position)
                QTest.mouseRelease(view.viewport(), button, pos=position)
            self.assertEqual(self.item.blk.bubble_shape, shape)
        position = view.mapFromScene(self.control.points[0].scenePos())
        QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=position)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=position)
        self.assertFalse(self.control.is_smooth(0))

    def test_multiple_anchors_and_minimum_node_count(self) -> None:
        self.enable()
        self.control.select_anchor(0, False)
        self.control.select_anchor(1, True)
        before = [self.control.points[i * 3].scenePos() for i in range(4)]
        self.drag(0, 0, QPointF(15, 7))
        for index in (0, 1):
            delta = self.control.points[index * 3].scenePos() - before[index]
            self.assertEqual(delta, QPointF(15, 7))
        for index in (2, 3):
            self.assertEqual(self.control.points[index * 3].scenePos(), before[index])
        self.control.selected_indices = {0}
        self.control.delete_selected()
        self.assertEqual(len(self.item.blk.bubble_shape.nodes), 3)
        self.control.select_anchor(0, False)
        self.control.delete_selected()
        self.assertEqual(len(self.item.blk.bubble_shape.nodes), 3)

    def test_block_shortcuts_cannot_interrupt_an_anchor_drag(self) -> None:
        self.enable()
        self.host.canvas = self.canvas
        self.drag(0, 0, QPointF(-15, 10), release=False)
        preview = self.item.absBoundingRect(qrect=True)
        steps = self.canvas.text_undo_stack.count()
        MainWindow.shortcutDelete(self.host)
        self.assertIn(self.item, self.manager.textblk_item_list)
        QTest.keyClick(self.canvas.gv.viewport(), Qt.Key.Key_Right)
        self.assertTrue(self.canvas.handle_transform_modal_shortcut(
            Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier))
        self.assertTrue(self.control.dragging)
        self.assertEqual(self.item.absBoundingRect(qrect=True), preview)
        self.assertEqual(self.canvas.text_undo_stack.count(), steps)
        self.release_drag()
        self.assertEqual(self.canvas.text_undo_stack.count(), steps + 1)

    def test_context_menu_does_not_act_on_a_replaced_target(self) -> None:
        self.enable()
        replacement = self.manager.addTextBlock(TextBlock(
            [400, 100, 500, 200], translation='Other block',
            bubble_shape=BubbleShape.rectangle((400, 100, 100, 100)), bubble_layout=True))
        for target in (None, replacement):
            self.canvas.txtblkShapeControl.setBlkItem(self.item)
            before = deepcopy(replacement.blk.to_dict())
            steps = self.canvas.text_undo_stack.count()

            def replace_target(menu: QMenu, position) -> object:
                self.canvas.txtblkShapeControl.setBlkItem(target)
                return menu.actions()[0]

            with patch.object(QMenu, 'exec_', replace_target):
                self.control.context_menu(self.host.pos(), self.item.scenePos())
            self.assertEqual(self.canvas.text_undo_stack.count(), steps)
            self.assertEqual(replacement.blk.to_dict(), before)

    def test_shape_and_text_edits_keep_independent_paired_history(self) -> None:
        self.enable()
        original_text = self.item.toPlainText()
        original_shape = self.item.blk.bubble_shape
        editor = self.manager.pairwidget_list[0].e_trans
        editor.setFocus()
        editor.insertPlainText('Added text. ')
        changed_text = editor.toPlainText()
        self.assertEqual(self.item.toPlainText(), changed_text)
        self.canvas.gv.setFocus()
        self.drag(0, 0, QPointF(-20, -15))
        changed_shape = self.item.blk.bubble_shape
        self.assertNotEqual(changed_shape, original_shape)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.blk.bubble_shape, original_shape)
        self.assertEqual(self.item.toPlainText(), changed_text)
        self.canvas.undo_textedit()
        self.assertEqual(self.item.toPlainText(), original_text)
        self.assertEqual(editor.toPlainText(), original_text)
        self.canvas.redo_textedit()
        self.canvas.redo_textedit()
        self.assertEqual(self.item.blk.bubble_shape, changed_shape)
        self.assertEqual(self.item.toPlainText(), changed_text)
        self.assertEqual(editor.toPlainText(), changed_text)

    def test_font_shortcut_during_drag_cancels_draft_before_undo(self) -> None:
        self.enable()
        rect = self.item.absBoundingRect(qrect=True)
        shape = self.item.blk.bubble_shape
        before = self.item.toHtml()
        steps = self.canvas.text_undo_stack.count()
        self.drag(0, 0, QPointF(-20, -15), release=False)
        self.panel.formatpanel.toggle_bold()
        self.assertFalse(self.control.dragging)
        self.release_drag()
        self.assertEqual(self.item.absBoundingRect(qrect=True), rect)
        self.assertEqual(self.item.blk.bubble_shape, shape)
        self.assertNotEqual(self.item.toHtml(), before)
        self.assertEqual(self.canvas.text_undo_stack.count(), steps + 1)
        after = self.item.toHtml()
        self.canvas.undo_textedit()
        self.assertEqual(self.item.toHtml(), before)
        self.assertEqual(self.item.absBoundingRect(qrect=True), rect)
        self.canvas.redo_textedit()
        self.assertEqual(self.item.toHtml(), after)
        self.assertEqual(self.item.blk.bubble_shape, shape)

    def test_new_detections_use_bubble_frame_but_saved_frames_take_precedence(self) -> None:
        shape = BubbleShape.rectangle((50, 20, 400, 300))
        for saved, expected in ((None, shape.frame), ([90, 70, 200, 100], (90, 70, 200, 100))):
            block = TextBlock([100, 80, 180, 160], _bounding_rect=saved,
                              bubble_shape=shape, bubble_layout=True, det_model='koharu')
            item = TextBlkItem(block, 1)
            self.addCleanup(item.deleteLater)
            self.assertEqual(item.absBoundingRect(qrect=True).getRect(), expected)
            self.assertEqual(block.xyxy, [100, 80, 180, 160])

    def test_automatic_layout_respects_disabled_constraint_and_manual_vertical_shapes(self) -> None:
        self.enable()
        self.item.setVertical(True)
        with patch.object(C.pcfg, 'let_fntsize_flag', 1):
            self.manager.onAutoLayoutTextblks()
        self.assertIsNotNone(self.item.layout.flow_profile)
        shape = self.item.blk.bubble_shape
        self.panel.formatpanel.bubbleShapeChecker.click()
        self.item.blk.det_model = 'koharu'
        fit_text_in_shape(self.item, auto_size=False, use_bubble_frame=True)
        self.assertFalse(self.item.blk.bubble_layout)
        self.assertEqual(self.item.blk.bubble_shape, shape)
        self.assertIsNone(self.item.layout.flow_profile)

    def test_warped_outline_tracks_constraint_and_export_contains_no_guides(self) -> None:
        self.enable()
        self.item.set_text_transform(TextTransformStack((BendTextTransform(.4),)))
        path = self.item.geometry_controller.bubble_outline_in_item()
        stroker = QPainterPathStroker()
        stroker.setWidth(2.)
        boundary = stroker.createStroke(path)
        source = bubble_path(self.item.blk.bubble_shape.nodes, self.item.logical_unpadded_rect())
        for step in range(40):
            mapped = self.item.geometry_controller.map_source_to_visual(source.pointAtPercent(step / 40))
            self.assertTrue(boundary.contains(mapped))
        self.canvas.updateCanvas()
        self.item.setSelected(True)
        owner = self.control.owner
        owner.setBlkItem(self.item)
        self.control.select_anchor(0, False)
        self.assertTrue(self.control.rotation_handle.isVisible())
        shown = self.canvas.render_result_img()
        owner.hide()  # MainWindow hides the whole frame before saving a result.
        self.assertEqual(shown, self.canvas.render_result_img())
        owner.show()
        self.app.processEvents()
        self.assertTrue(self.control.links.isVisible())
        self.assertTrue(self.control.rotation_handle.isVisible())
        owner.setBlkItem(None)
        self.item.setSelected(False)
        hidden = self.canvas.render_result_img()
        self.assertEqual(shown, hidden)

    def test_scene_clear_cancels_preview_and_releases_target(self) -> None:
        self.enable()
        self.drag(0, 0, QPointF(12, -8), release=False)
        reference = weakref.ref(self.item)
        self.canvas.clear_undostack()
        self.manager.clearSceneTextitems()
        self.item = None
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()
        self.assertIsNone(reference())
        self.assertIsNone(self.control.owner.blk_item)
        self.assertFalse(self.control.dragging)
        self.assertIsNone(self.canvas.mouseGrabberItem())

    def test_disabling_vertical_constraint_reflows_like_a_fresh_rectangle(self) -> None:
        self.item.setVertical(True)
        self.enable()
        shape = BubbleShape((100, 80, 300, 200), (
            (1, .5, 1, .224, 1, .776), (.5, 1, .776, 1, .224, 1),
            (0, .5, 0, .776, 0, .224), (.5, 0, .224, 0, .776, 0),
        ))
        self.item.set_bubble_shape(shape, True, QRectF(*shape.frame))
        self.panel.formatpanel.bubbleShapeChecker.click()
        block = TextBlock(**deepcopy(self.item.blk.to_dict()))
        block.rich_text = self.item.toHtml()
        fresh = TextBlkItem(block, 1)
        self.addCleanup(fresh.deleteLater)
        def positions(item):
            return [(line.position(), line.textStart(), line.textLength())
                    for number in range(item.document().blockCount())
                    for layout in [item.document().findBlockByNumber(number).layout()]
                    for index in range(layout.lineCount()) for line in [layout.lineAt(index)]]
        self.assertEqual(positions(self.item), positions(fresh))


if __name__ == '__main__':
    unittest.main()
