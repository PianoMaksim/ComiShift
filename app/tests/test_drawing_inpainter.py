import copy
import gc
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtCore import QCoreApplication, QEvent, QRectF, Qt
from qtpy.QtGui import QHelpEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QToolTip

from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawingpanel import DrawingPanel
from ballontranslator.ui.drawing_commands import InpaintUndoCommand
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.module_manager import ModuleManager
from ballontranslator.ui.module_tool_button import ModuleSelectionWidget
from ballontranslator.utils.config import DrawPanelConfig, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class DrawingInpainterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.saved_module = copy.deepcopy(pcfg.module.__dict__)
        self.draw_patch = patch.object(pcfg, 'drawpanel', DrawPanelConfig(inpainter='opencv-tela'))
        self.draw_patch.start()
        pcfg.module.inpainter = 'lama_large_512px'
        self.canvas = Canvas()
        self.panel = DrawingPanel(self.canvas)
        self.panel.setInpainterOptions(['opencv-tela', 'lama_large_512px'])
        self.brush, self.rect = self.panel._inpainter_selector_rows()
        self.run = ModuleSelectionWidget('Inpaint', 'drawingtools_inpaint.svg', parent=self.panel)
        self.run.selector.addItems(['opencv-tela', 'lama_large_512px'])
        self.run.setSelectedValue(pcfg.module.inpainter)
        self.manager = ModuleManager(ProjImgTrans(), self.panel)
        self.canvas.imgtrans_proj = self.manager.imgtrans_proj
        self.run.selector.currentTextChanged.connect(self.manager.selectInpainter)

    def tearDown(self) -> None:
        self.panel.deleteLater()
        self.canvas.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()
        pcfg.module.__dict__.update(self.saved_module)
        self.draw_patch.stop()

    @staticmethod
    def choose(menu, value: str) -> None:
        menu.rebuildMenu()
        actions = list(menu.actions())
        for action in menu.actions():
            if action.menu() is not None:
                actions.extend(action.menu().actions())
        next(action for action in actions if action.data() == value).trigger()

    def test_draw_tools_share_native_choices_without_changing_run(self) -> None:
        with patch.object(self.manager, '_prepare_modules_then',
                          side_effect=AssertionError('Module loading')):
            self.choose(self.brush.menu, 'lama_large_512px')
            self.assertEqual(self.rect.selector.currentText(), 'lama_large_512px')
            self.choose(self.rect.menu, 'opencv-tela')
            self.assertEqual(self.brush.selector.currentText(), 'opencv-tela')
            self.assertEqual(pcfg.module.inpainter, 'lama_large_512px')

    def test_run_module_changes_preserve_draw_choice_and_checkmark(self) -> None:
        self.choose(self.brush.menu, 'lama_large_512px')
        self.choose(self.run.menu, 'opencv-tela')
        window = SimpleNamespace(bottomBar=SimpleNamespace(inpaint_selector=self.run))
        MainWindow.on_module_selection_changed(window, 'inpainter', 'opencv-tela')
        self.assertEqual(pcfg.module.inpainter, 'opencv-tela')
        self.assertEqual(pcfg.drawpanel.inpainter, 'lama_large_512px')
        self.brush.menu.rebuildMenu()
        labels = {action.data(): action.text() for action in self.brush.menu.actions()}
        self.assertIn('✓', labels['lama_large_512px'])
        self.assertNotIn('✓', labels['opencv-tela'])

    def test_settings_open_the_draw_module_without_changing_run_selection(self) -> None:
        self.choose(self.brush.menu, 'opencv-tela')
        window = SimpleNamespace(show_module_param_dialog=Mock())
        MainWindow.to_drawing_inpaint_config(window)
        window.show_module_param_dialog.assert_called_once_with('inpainter', 'opencv-tela')
        self.assertEqual(pcfg.module.inpainter, 'lama_large_512px')

    def test_rectangle_mask_toggle_updates_staged_request_independently_of_run(self) -> None:
        project = self.canvas.imgtrans_proj
        project.inpainted_array = np.full((8, 8, 3), 80, np.uint8)
        project.mask_array = np.zeros((8, 8), np.uint8)
        project.mask_array[3, 3] = 255
        self.panel.rectTool.click()
        controls = self.panel.rectPanel
        self.assertTrue(controls.use_mask_checker.isChecked())
        controls.dilate_slider.setValue(0)
        controls.methodComboBox.setCurrentIndex(2)
        controls.methodComboBox.activated.emit(2)
        self.panel.on_end_create_rect(QRectF(1, 1, 5, 5), 0)
        request = self.panel.rect_inpaint_dict
        expected = project.mask_array[1:6, 1:6].copy()
        np.testing.assert_array_equal(request['mask'], expected)
        self.assertTrue(request['use_mask'])
        controls.use_mask_checker.click()
        self.assertFalse(pcfg.drawpanel.rectool_use_mask)
        self.assertFalse(request['use_mask'])
        self.assertFalse(controls.methodComboBox.isEnabled())
        np.testing.assert_array_equal(request['mask'], np.full((5, 5), 255, np.uint8))
        controls.use_mask_checker.click()
        np.testing.assert_array_equal(request['mask'], expected)
        self.assertTrue(controls.methodComboBox.isEnabled())
        self.choose(self.rect.menu, 'lama_large_512px')
        pcfg.module.inpainter = 'opencv-tela'
        self.panel.on_end_create_rect(QRectF(1, 1, 5, 5), 0)
        np.testing.assert_array_equal(self.panel.rect_inpaint_dict['mask'], expected)

    def test_disabled_rectangle_method_explains_how_to_enable_it(self) -> None:
        pcfg.drawpanel.rectool_use_mask = False
        pcfg.drawpanel.rectool_method = 1
        pcfg.drawpanel.recttool_dilate_ksize = 0
        self.panel.set_config(pcfg.drawpanel)
        self.panel.show()
        self.panel.rectTool.click()
        controls = self.panel.rectPanel
        combo = controls.methodComboBox
        QTest.mouseClick(combo, Qt.MouseButton.LeftButton)
        self.assertFalse(combo.view().isVisible())
        self.assertEqual(combo.currentIndex(), 1)
        self.assertFalse(controls.dilate_slider.isEnabled())
        position = combo.rect().center()
        self.app.sendEvent(combo, QHelpEvent(QEvent.Type.ToolTip, position, combo.mapToGlobal(position)))
        try:
            self.assertEqual(QToolTip.text(), controls.tr('Enable Use mask to change the mask method and dilation.'))
        finally:
            QToolTip.hideText()
        controls.use_mask_checker.click()
        self.assertTrue(combo.isEnabled())
        self.assertTrue(controls.dilate_slider.isEnabled())
        self.assertEqual(combo.toolTip(), '')
        QTest.mouseClick(combo, Qt.MouseButton.LeftButton)
        self.assertTrue(combo.view().isVisible())
        QTest.keyClick(combo.view(), Qt.Key.Key_End)
        QTest.keyClick(combo.view(), Qt.Key.Key_Return)
        self.assertEqual(combo.currentIndex(), 2)
        self.assertEqual(pcfg.drawpanel.rectool_method, 2)

    def test_unmasked_rectangle_skips_segmentation_and_restores_image_and_mask_on_undo(self) -> None:
        project = self.canvas.imgtrans_proj
        project.inpainted_array = np.full((8, 8, 3), 80, np.uint8)
        project.mask_array = np.zeros((8, 8), np.uint8)
        original_image = project.inpainted_array.copy()
        original_mask = project.mask_array.copy()
        self.panel.rectTool.click()
        self.panel.rectPanel.use_mask_checker.setChecked(False)
        self.panel.rectPanel.autoChecker.setChecked(True)
        with patch('ballontranslator.ui.drawingpanel.get_maskseg_method', side_effect=AssertionError('No segmentation')), \
                patch.object(self.panel, 'runInpaint') as auto_run:
            self.panel.on_end_create_rect(QRectF(1, 1, 5, 5), 0)
        request = self.panel.rect_inpaint_dict
        auto_run.assert_called_once_with(inpaint_dict=request)
        request['need_inpaint'] = False
        with patch.object(pcfg.module, 'check_need_inpaint', True), patch.object(self.panel, 'runInpaint') as run:
            self.panel.inpaintRect(request)
        run.assert_called_once_with(inpaint_dict=request)
        result = {**request, 'inpainted': np.full_like(request['img'], 123)}
        with patch.object(self.canvas, 'updateLayers'):
            self.panel.on_inpaint_finished(result)
            np.testing.assert_array_equal(project.inpainted_array[1:6, 1:6], result['inpainted'])
            np.testing.assert_array_equal(project.mask_array[1:6, 1:6], np.full((5, 5), 255, np.uint8))
            self.canvas.draw_undo_stack.undo()
            np.testing.assert_array_equal(project.inpainted_array, original_image)
            np.testing.assert_array_equal(project.mask_array, original_mask)
            self.canvas.draw_undo_stack.redo()
            np.testing.assert_array_equal(project.inpainted_array[1:6, 1:6], result['inpainted'])
            np.testing.assert_array_equal(project.mask_array[1:6, 1:6], np.full((5, 5), 255, np.uint8))

    def test_native_background_fill_logs_without_starting_a_worker(self) -> None:
        project = self.canvas.imgtrans_proj
        project.inpainted_array = np.zeros((3, 3, 3), np.uint8)
        project.mask_array = np.zeros((3, 3), np.uint8)
        request = {'img': project.inpainted_array.copy(), 'mask': np.full((3, 3), 255, np.uint8),
                   'use_mask': True, 'need_inpaint': False, 'bground_rgb': [255, 255, 255],
                   'ballon_mask': np.ones((3, 3), np.uint8), 'inpaint_rect': [0, 0, 3, 3]}
        with patch.object(pcfg.module, 'check_need_inpaint', True), \
                patch.object(self.panel, 'runInpaint', side_effect=AssertionError('Unexpected worker')), \
                patch.object(self.canvas, 'updateLayers'), self.assertLogs('BallonTranslator', level='INFO') as logs:
            self.panel.inpaintRect(request)
        self.assertIn('Draw inpaint completed: background fill', '\n'.join(logs.output))
        np.testing.assert_array_equal(project.inpainted_array, np.full((3, 3, 3), 255, np.uint8))

    def test_rectangle_fill_preserves_pixels_outside_preview_and_undo(self) -> None:
        import cv2
        project = self.canvas.imgtrans_proj
        image = np.full((180, 260, 3), 248, np.uint8)
        cv2.ellipse(image, (130, 90), (102, 70), 0, 0, 360, (12, 12, 12), 3)
        cv2.putText(image, 'ABC', (80, 97), cv2.FONT_HERSHEY_SIMPLEX, 1, (10, 10, 10), 2)
        image[110:112, 128:132] = 200
        image[115:117, 128:132] = (235, 253, 249)
        rect = QRectF(12, 9, 236, 160)
        crop = np.s_[9:169, 12:248]
        self.panel.rectTool.click()
        self.panel.rectPanel.autoChecker.setChecked(False)
        with patch.object(self.canvas, 'updateLayers'), patch.object(pcfg.module, 'check_need_inpaint', True), \
                patch.object(self.panel, 'runInpaint', side_effect=AssertionError('Expected background fill')):
            for method in (0, 1):
                with self.subTest(method=method):
                    project.inpainted_array = image.copy()
                    project.mask_array = np.zeros(image.shape[:2], np.uint8)
                    project.mask_array[13, 15] = 255
                    previous_mask = project.mask_array.copy()
                    self.panel.rectPanel.methodComboBox.setCurrentIndex(method)
                    self.panel.rectPanel.methodComboBox.activated.emit(method)
                    self.panel.on_end_create_rect(rect, 0)
                    request = self.panel.rect_inpaint_dict
                    self.assertFalse(request['need_inpaint'])
                    preview = request['mask'].copy()
                    balloon = request['ballon_mask']
                    expected = image.copy()
                    fill_mask = np.where(balloon > 0, preview, 0)
                    expected[crop][fill_mask > 0] = request['bground_rgb']
                    self.assertTrue(np.any(expected != image))
                    self.assertEqual(preview[115 - 9, 128 - 12], 0)
                    self.panel.on_rect_inpaintbtn_clicked()
                    np.testing.assert_array_equal(project.inpainted_array, expected)
                    combined = previous_mask.copy()
                    combined[crop] |= fill_mask
                    np.testing.assert_array_equal(project.mask_array, combined)
                    self.canvas.undo()
                    np.testing.assert_array_equal(project.inpainted_array, image)
                    np.testing.assert_array_equal(project.mask_array, previous_mask)
                    self.canvas.redo()
                    np.testing.assert_array_equal(project.inpainted_array, expected)
                    np.testing.assert_array_equal(project.mask_array, combined)

    def test_rectangle_fill_clips_dilation_and_alpha_to_balloon(self) -> None:
        project = self.canvas.imgtrans_proj
        image = np.full((5, 5, 4), 50, np.uint8)
        image[1:4, 1:4, 3] = 211
        image[2, 2] = 48
        project.mask_array = np.zeros((5, 5), np.uint8)
        project.mask_array[0, 0] = 15
        balloon = np.zeros_like(project.mask_array)
        balloon[1:4, 1:4] = 255
        preview = np.zeros_like(balloon)
        preview[2, 2:5] = 127
        project.inpainted_array = image.copy()
        request = {'img': image.copy(), 'mask': preview, 'use_mask': True, 'need_inpaint': False,
                   'bground_rgb': [80, 80, 80], 'ballon_mask': balloon, 'inpaint_rect': [0, 0, 5, 5]}
        with patch.object(self.canvas, 'updateLayers'), patch.object(pcfg.module, 'check_need_inpaint', True):
            self.panel.inpaintRect(request)
            expected = image.copy()
            expected[2, 2:4] = [80, 80, 80, 211]
            np.testing.assert_array_equal(project.inpainted_array, expected)
            self.assertEqual(project.mask_array[2].tolist(), [0, 0, 127, 127, 0])
            self.assertEqual(project.mask_array[0, 0], 15)
            # An empty intersection may not add a new undo step.
            count = self.canvas.draw_undo_stack.count()
            request.update(img=expected.copy(), ballon_mask=np.zeros_like(balloon))
            self.panel.inpaintRect(request)
            self.assertEqual(self.canvas.draw_undo_stack.count(), count)

    def test_automatic_fill_clips_rgb_and_alpha_for_full_image_and_blocks(self) -> None:
        from ballontranslator.modules.inpaint import base
        from ballontranslator.utils.textblock import TextBlock
        image = np.full((12, 12, 4), 243, np.uint8)
        image[..., 3] = 25
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[6, 2:10] = 255
        image[mask > 0] = 0
        balloon = np.zeros_like(mask)
        balloon[:, 1:7] = 255
        background = np.where(mask == 0, balloon, 0)
        fill = (mask > 0) & (balloon > 0)
        inpainter = base.InpainterBase()
        for blocks in (None, [TextBlock(xyxy=[0, 0, 12, 12])]):
            with self.subTest(by_block=blocks is not None), \
                    patch.object(pcfg.module, 'filter_mask_by_bboxes', False), \
                    patch.object(base, 'extract_ballon_mask', return_value=(balloon, background)), \
                    patch.object(inpainter, 'memory_safe_inpaint', side_effect=AssertionError('Expected fill')):
                result = inpainter.inpaint(image, mask, blocks, check_need_inpaint=True)
                np.testing.assert_array_equal(result[~fill], image[~fill])
                np.testing.assert_array_equal(result[fill, :3], 243)
                self.assertTrue(np.all(image[mask > 0] == 0))
                self.assertTrue(np.all(mask[6, 2:10] == 255))

    def test_panel_filter_keeps_only_attached_strokes_across_the_box_edges(self) -> None:
        from ballontranslator.modules.inpaint import base
        from ballontranslator.utils.textblock import TextBlock

        panel = TextBlock(xyxy=[0, 22, 78, 72], label='text', src_is_vertical=True, plain_text_panel=True)
        image = np.full((110, 120, 3), 180, np.uint8)
        ink = np.zeros(image.shape[:2], np.uint8)
        ink[15:40, 23:28] = ink[52:78, 50:56] = ink[50:56, 69:83] = 255
        mask = ink.copy()
        mask[14:18, 55:62] = mask[19:20, 20:22] = 255  # unrelated marks
        before = mask.copy()
        inpainter = base.InpainterBase()
        for by_block in (True, False):
            inpainter.inpaint_by_block = by_block
            with self.subTest(by_block=by_block), patch.object(pcfg.module, 'filter_mask_by_bboxes', True), \
                    patch.object(pcfg.module, 'check_need_inpaint', False), \
                    patch.object(inpainter, 'memory_safe_inpaint', side_effect=lambda im, *args: np.zeros_like(im)):
                result = inpainter.inpaint(image, mask, [panel])
                np.testing.assert_array_equal(result[:, :, 0] == 0, ink > 0)
                np.testing.assert_array_equal(mask, before)
                self.assertTrue((image == 180).all())

    def test_neighbouring_bubble_and_panel_are_repaired_once_in_either_order(self) -> None:
        from ballontranslator.modules.inpaint import base
        from ballontranslator.utils.textblock import TextBlock

        panel = TextBlock(xyxy=[38, 43, 120, 130], label='text', src_is_vertical=True, plain_text_panel=True)
        bubble = TextBlock(xyxy=[65, 7, 98, 38], _bounding_rect=[65, 7, 33, 31])
        image = np.full((180, 180, 3), 200, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[29:54, 78:87] = 255
        inpainter = base.InpainterBase()
        for blocks in ([panel, bubble], [bubble, panel]):
            with patch.object(pcfg.module, 'filter_mask_by_bboxes', True), \
                    patch.object(pcfg.module, 'check_need_inpaint', False), \
                    patch.object(inpainter, 'memory_safe_inpaint', side_effect=lambda im, *args: im - 10) as paint:
                result = inpainter.inpaint(image, mask, blocks)
                self.assertEqual(paint.call_count, 2)
                np.testing.assert_array_equal(result[mask > 0], 190)
                np.testing.assert_array_equal(result[mask == 0], 200)

    def test_tall_overlay_blends_full_scale_crops_only_inside_ink(self) -> None:
        from ballontranslator.modules.inpaint import base
        from ballontranslator.utils.textblock import TextBlock

        block = TextBlock(xyxy=[90, 0, 110, 800], label='text', src_is_vertical=True,
                          _detected_font_size=20., overlay_columns=[[90, 0, 110, 800]])
        image = np.full((800, 200, 3), 200, np.uint8)
        mask = np.zeros((800, 200), np.uint8)
        mask[:, 98:102] = 255
        model = base.InpainterBase()
        model.name = 'lama_large_512px'
        model.inpaint_size = 512
        shapes = []

        def paint(img, ink):
            self.assertTrue((img == 200).all())
            shapes.append(img.shape)
            return np.full_like(img, len(shapes) * 60)

        with patch.object(model, 'memory_safe_inpaint', side_effect=paint):
            repaired = model.inpaint(image, mask, [block])
        self.assertEqual(shapes, [(512, 100, 3)] * 2)
        np.testing.assert_array_equal(repaired[mask == 0], 200)
        line = repaired[:, 100, 0].astype(int)
        self.assertEqual((line[0], line[400], line[-1]), (60, 90, 120))
        self.assertLessEqual(np.abs(np.diff(line)).max(), 1)
        self.assertTrue((image == 200).all())

    def test_overlay_tiles_skip_empty_spans_and_leave_other_painters_alone(self) -> None:
        from ballontranslator.modules.inpaint import base
        from ballontranslator.utils.textblock import TextBlock

        block = TextBlock(label='text', src_is_vertical=True, overlay_columns=[[1, 0, 21, 1900]])
        model = SimpleNamespace(name='lama_large_512px', inpaint_size=512)
        image = np.full((1900, 24, 3), 182, np.uint8)
        mask = np.zeros((1900, 24), np.uint8)
        mask[-1, 11] = 255
        paint = Mock(side_effect=lambda rgb, ink: rgb - 12)
        result = base.repair_block(block, image, mask, model, paint)
        self.assertEqual(paint.call_count, 1)
        self.assertEqual(paint.call_args.args[0].shape, (512, 24, 3))
        np.testing.assert_array_equal(result[mask == 0], 182)
        np.testing.assert_array_equal(result[mask != 0], 170)
        for blk, engine in [(TextBlock(), model), (block, SimpleNamespace(name='other', inpaint_size=512))]:
            paint.reset_mock()
            base.repair_block(blk, image, mask, engine, paint)
            paint.assert_called_once_with(image, mask)

    def test_overlay_preserves_detached_ends_without_filling_scenery_or_gutters(self) -> None:
        from ballontranslator.modules.inpaint import base
        from ballontranslator.utils.textblock import TextBlock

        overlay = TextBlock(xyxy=[40, 42, 124, 110], label='text', src_is_vertical=True,
                            overlay_columns=[[94, 5, 124, 158], [38, 44, 69, 80]])
        image = np.full((175, 160, 3), 172, np.uint8)
        ink = np.zeros(image.shape[:2], np.uint8)
        ink[9:23, 101:111] = ink[140:158, 98:112] = ink[58:72, 41:60] = 255
        mask = ink.copy()
        mask[92:100, 52:56] = mask[122:132, 75:78] = 255
        before = mask.copy()
        inpainter = base.InpainterBase()
        for by_block in (True, False):
            inpainter.inpaint_by_block = by_block
            with self.subTest(by_block=by_block), patch.object(pcfg.module, 'filter_mask_by_bboxes', True), \
                    patch.object(base, '_uniform_balloon_fill', side_effect=AssertionError('Not a bubble')), \
                    patch.object(inpainter, 'memory_safe_inpaint', side_effect=lambda im, *args: np.zeros_like(im)):
                result = inpainter.inpaint(image, mask, [overlay], check_need_inpaint=True)
                np.testing.assert_array_equal(result[:, :, 0] == 0, ink > 0)
                np.testing.assert_array_equal(mask, before)
                self.assertTrue((image == 172).all())

    def test_staged_native_background_fill_does_not_overwrite_undo(self) -> None:
        project = self.canvas.imgtrans_proj
        project.inpainted_array = np.full((8, 8, 3), 10, np.uint8)
        project.mask_array = np.zeros((8, 8), np.uint8)
        with patch.object(self.canvas, 'updateLayers'), patch.object(pcfg.module, 'check_need_inpaint', True):
            self.canvas.push_undo_command(InpaintUndoCommand(
                self.canvas, np.full((8, 8, 3), 20, np.uint8),
                np.full((8, 8), 255, np.uint8), [0, 0, 8, 8],
            ))
            self.panel.rectTool.click()
            self.panel.rectPanel.autoChecker.setChecked(False)
            self.panel.rectPanel.methodComboBox.setCurrentIndex(0)
            self.panel.on_end_create_rect(QRectF(1, 1, 5, 5), 0)
            self.assertFalse(self.panel.rect_inpaint_dict['need_inpaint'])
            self.canvas.undo()
            self.panel.on_rect_inpaintbtn_clicked()
            np.testing.assert_array_equal(project.inpainted_array, 10)
            np.testing.assert_array_equal(project.mask_array, 0)
            self.assertIsNone(self.panel.rect_inpaint_dict)
            self.assertEqual(self.canvas.draw_undo_stack.index(), 0)
            self.canvas.redo()
            np.testing.assert_array_equal(project.inpainted_array, 20)


if __name__ == '__main__':
    unittest.main()
