"""End-to-end selected-box runs with real editor documents and synthetic model responses."""

import unittest
from copy import deepcopy
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import tests.test_canvas_save_state as fixture
from qtpy.QtCore import QRectF
from qtpy.QtGui import QTextCharFormat, QTextCursor
from qtpy.QtWidgets import QToolTip
from qtpy.QtTest import QSignalSpy, QTest

from ballontranslator.modules.exceptions import ModuleRunError, PageTranslationError
from ballontranslator.ui import module_manager as mm
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.selected_run import SelectionRun
from ballontranslator.utils.config import RunStatus
from ballontranslator.utils.erase_mask import pack_mask, unpack_mask
from ballontranslator.utils.textblock import TextBlock


class SelectedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.CanvasSaveStateTests.setUpClass()

    def setUp(self):
        t = self.t = fixture.CanvasSaveStateTests()
        self.addCleanup(t.doCleanups)
        t.setUp()
        self.addCleanup(t.tearDown)
        self.worker = t._queue_worker()
        self.worker.imgtrans_proj = t.project
        t.host.global_search_widget = Mock()
        t.manager._format_notice = Mock()
        self.calls = []
        self.empty = set()
        self.fault = None
        self.worker.ocr_thread.module = SimpleNamespace(run_ocr=self._ocr)
        translator = SimpleNamespace(
            translate_textblk_lst=self._translate, lang_target='简体中文',
            on_page_translation_finished=Mock(),
        )
        self.worker.translate_thread.module = self.worker.translate_thread.translator = translator
        self.worker.inpaint_thread.inpainter = SimpleNamespace(inpaint=self._paint)
        self.worker.post_process_mask = lambda mask: mask
        for name in ('create_error_dialog', 'get_maskseg_method'):
            p = patch.object(mm, name)
            mock = p.start()
            self.addCleanup(p.stop)
            if name == 'get_maskseg_method':
                mock.return_value = self._segment

    @staticmethod
    def _segment(image, mask=None):
        return np.full(image.shape[:2], 255, np.uint8), None, None

    def _stage(self, stage):
        self.calls.append(stage)
        if self.fault == ('cancel', stage):
            self.worker.requestStop()
        if self.fault == ('error', stage):
            if stage == 'translate':
                raise PageTranslationError('translation failed', 1)
            raise ModuleRunError(stage, 'test', 'injected failure')

    def _ocr(self, image, blocks, **kwargs):
        for i, block in enumerate(blocks):
            block.text = ['  ' if i in self.empty else 'recognized']
        self._stage('ocr')
        return blocks

    def _translate(self, blocks, **kwargs):
        for block in blocks:
            block.translation = 'new translation'
        self._stage('translate')

    def _paint(self, image, mask):
        self._stage('paint')
        return np.full_like(image, 42)

    def _add_overlap(self):
        block = TextBlock(
            [240, 45, 375, 148], _bounding_rect=[240, 45, 135, 103],
            text=['second'], translation='kept',
        )
        self.t.project.pages['01.png'].append(block)
        return self.t.manager.addTextBlock(block)

    def _box(self, item):
        pair = self.t.manager.pairwidget_list[item.idx]
        return (pair.e_source.toPlainText(), pair.e_trans.toPlainText(), item.toHtml(),
                item.absBoundingRect(qrect=True).getRect(), item.blk.get_text(),
                item.blk.translation, item.blk.rich_text)

    def _state(self):
        t = self.t
        return (
            [self._box(item) for item in t.manager.textblk_item_list],
            # Keep unittest from diffing entire images when pixel undo fails.
            hash(t.project.inpainted_array.tobytes()), hash(t.project.mask_array.tobytes()),
            deepcopy(t.project._image_info),
            [(stack.index(), stack.count()) for stack in
             (t.canvas.text_undo_stack, t.canvas.draw_undo_stack)],
        )

    def _process(self, items=None, mode=2, threaded=False):
        self.calls.clear()
        before = self._state()
        self.worker.clearStopRequest()
        run = SelectionRun.capture(self.t.host, items or [self.t.item], mode)
        finished = QSignalSpy(self.worker.finish_blktrans)
        if threaded:
            self.worker.runBlktransPipeline(run)
            self.assertTrue(self.worker.wait(5000))
            self.t.app.processEvents()
        else:
            self.worker._blktrans_pipeline(run)
        self.assertEqual(len(finished), 1)
        self.assertIs(finished[0][0], run)
        # The worker cannot publish even a successful result before UI validation.
        self.assertEqual(before, self._state())
        return run

    def _manual_edit(self):
        t = self.t
        edit = t._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, ' unsaved')
        fmt = QTextCharFormat()
        fmt.setFontUnderline(True)
        t.item.document().find('world').mergeCharFormat(fmt)
        self.assertTrue(t.item.document().find('world').charFormat().fontUnderline())
        self.assertIn('unsaved', t.item.toPlainText())
        self.assertNotEqual(t.item.blk.translation, t.item.toPlainText())

    def _draw(self, x=310, y=20, width=60, height=120):
        self.t.manager.onEndCreateTextBlock(QRectF(x, y, width, height))
        return self.t.manager.textblk_item_list[-1]

    def _dispatch(self, items, mode=2):
        manager = self.t.host.module_manager
        run = SelectionRun.capture(self.t.host, items, mode)
        required = []

        def invoke(active):
            self.worker.clearStopRequest()
            self.worker._blktrans_pipeline(active)

        def prepared(modules, start):
            required.extend(k for k, name in modules)
            start()

        with patch.object(manager, 'terminateRunningThread'), \
                patch.object(manager, '_startBlktransPipeline', invoke), \
                patch.object(manager, '_prepare_modules_then', prepared), \
                patch.object(mm.cfg_module, 'textdetector', 'koharu'):
            manager.runBlktransPipeline(run)
        return run, required

    def _detector(self):
        image = self.t.project.img_array
        image[:] = 255
        image[50:65, 340:350] = 0
        source = TextBlock([310, 20, 370, 140], label='text', det_model='koharu',
                           _detected_font_size=19, src_is_vertical=True)
        source.set_lines_by_xywh([310, 20, 60, 120])
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[50:65, 340:350] = 255
        detector = SimpleNamespace(name='koharu', detect=Mock(return_value=(mask, [source])),
                                   params={}, get_param_value=lambda key: .25, updateParam=Mock())
        self.worker.textdetect_thread.textdetector = detector
        return detector, source, mask

    def test_drawn_cache_is_read_only_and_invalidated_by_pixels_project_or_settings(self):
        detector, source, mask = self._detector()
        item = self._draw()
        with patch.object(mm.cfg_module, 'textdetector_params', {'koharu': {'size': 768}}):
            first, req = self._dispatch([item])
            self.assertTrue(first.successful)
            self.assertEqual(req, ['textdetector', 'ocr', 'translator', 'inpainter'])
            self.assertIs(first.blocks[0], first.page[item.idx])
            self.assertIsNot(first.blocks[0], source)
            first.blocks[0].xyxy[0] += 20
            self.assertEqual((source.xyxy[0], source.get_text(), source.translation), (310, '', ''))
            second, req = self._dispatch([item])
            self.assertNotIn('textdetector', req)
            self.assertEqual(second.blocks[0].xyxy[0], 310)
            detector.detect.assert_called_once()
            for change in ('pixels', 'project', 'settings'):
                if change == 'pixels':
                    self.t.project.img_array = self.t.project.img_array.copy()
                elif change == 'project':
                    self.t.project._load_identity = object()
                else:
                    mm.cfg_module.textdetector_params['koharu']['size'] = 1152
                self.assertIn('textdetector', self._dispatch([item])[1])
            self.assertEqual(detector.detect.call_count, 4)
            self.assertEqual(np.count_nonzero(mask), 150)

    def test_drawn_no_ocr_on_solid_blank_or_in_mixed_selection(self):
        detector, source, mask = self._detector()
        item = self._draw()
        blank = self._draw(160, 130, 50, 50)
        before = self._state()
        for shade in (255, 0):
            self.t.project.img_array[130:180, 160:210] = shade
            run, modules = self._dispatch([blank])
            self.assertEqual((run.skipped, run.blocks, modules), ([blank.idx], [], []))
            self.assertEqual(self.calls, [])
            detector.detect.assert_not_called()
        self.t.project.img_array[130:180, 160:210] = 255
        self.assertEqual(self._state(), before)
        seen = []
        def ocr(image, blocks, **kwargs):
            seen.extend(blocks)
            self._ocr(image, blocks)
        self.worker.ocr_thread.module.run_ocr = ocr
        run, _ = self._dispatch([blank, item])
        self.assertEqual((run.indices, run.skipped), ([item.idx], [blank.idx]))
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], run.blocks[0])
        self.assertTrue(run.successful)
        self.assertEqual(self._state(), before)

    def test_drawn_only_new_untouched_boxes_can_reflow(self):
        self._detector()
        item = self._draw()
        old = self.t.item
        def drawn():
            return set(SelectionRun.capture(self.t.host, [item, old], 1).drawn)
        self.assertEqual(drawn(), {item.idx})
        item.moveBy(3, 0)
        self.assertEqual(drawn(), {item.idx})
        item.moveBy(-3, 0)
        item.fontformat.letter_spacing += .4
        self.assertFalse(drawn())
        item = self._draw()
        del item._new_drawn_state
        self.assertFalse(drawn())
        item = self._draw()
        item.setPlainText('手改译文')
        self.assertFalse(drawn())
        self.assertFalse(SelectionRun.capture(self.t.host, [self._draw()], 3).drawn)

    def test_drawn_failed_or_cancelled_detection_discards_everything(self):
        detector, source, mask = self._detector()
        item = self._draw()
        def detect(*args):
            self._stage('detect')
            return mask, [source]
        detector.detect.side_effect = detect
        before = self._state()
        for failure in ('cancel', 'error'):
            self.fault = failure, 'detect'
            run, _ = self._dispatch([item])
            self.assertFalse(run.successful)
            self.assertIsNone(self.worker._drawn_page)
            self.assertEqual(self._state(), before)
        self.assertEqual(self.calls, ['detect', 'detect'])

    def test_drawn_new_mask_is_bounded_by_hand_frame_and_neighbour(self):
        detector, source, mask = self._detector()
        source.xyxy = [290, 20, 370, 140]
        mask.fill(255)
        item = self._draw(285, 35, 75, 105)
        run, _ = self._dispatch([item])
        self.assertTrue(run.successful)
        result = run.blocks[0].region_inpaint_dict
        self.assertEqual(list(result['inpaint_rect']), source.xyxy)
        # The old block occupies x < 300 down to y=120. The manual selection
        # starts below the source and stops 10 px before its right edge.
        pixels = result['inpainted']
        self.assertTrue(np.all(pixels[:15] != 42))
        self.assertTrue(np.all(pixels[:, -10:] != 42))
        self.assertTrue(np.all(pixels[:100, :10] != 42))
        self.assertTrue(np.all(pixels[100:, :10] == 42))
        self.assertTrue(np.all(pixels[15:, 10:-10] == 42))
        self.assertTrue(mask.all())

    def test_drawn_missed_page_retries_local_then_measures_without_changing_threshold(self):
        class Detector:
            name = 'koharu'
            params = {'text threshold': .25}
            def get_param_value(self, key):
                return self.params[key]
            def updateParam(self, key, value):
                self.params[key] = value
            def detect(self, image, *args):
                values.append(self.params['text threshold'])
                mask = np.zeros(image.shape[:2], np.uint8)
                if len(values) == 2:
                    local = deepcopy(source)
                    local.adjust_pos(-268, 0)
                    local.lines = (np.asarray(local.lines) - [268, 0]).tolist()
                    mask[50:65, 72:82] = 255
                    return mask, [local]
                return mask, []

        _, source, expected = self._detector()
        detector = self.worker.textdetect_thread.textdetector = Detector()
        values = []
        item = self._draw()
        first, _ = self._dispatch([item])
        self.assertTrue(first.successful)
        self.assertEqual(values, [.25, .12])
        self.assertEqual(detector.params['text threshold'], .25)
        self.assertEqual(first.blocks[0].xyxy, source.xyxy)
        np.testing.assert_array_equal(first.blocks[0].lines, source.lines)
        np.testing.assert_array_equal(first.drawn_masks[id(first.blocks[0])][1], expected)
        second, modules = self._dispatch([item])
        self.assertIn('textdetector', modules)
        self.assertTrue(second.successful)
        self.assertEqual(values, [.25, .12, .12])
        self.assertIn(item.idx, second.layout_sources)
        self.assertEqual(second.layout_sources[item.idx].label, 'text')
        self.assertEqual(second.blocks[0].translation, 'new translation')

    def test_drawn_panel_rebuild_ignores_existing_unrelated_brush_mark(self):
        detector, panel, mask = self._detector()
        panel.plain_text_panel = True
        self.t.project.mask_array.fill(0)
        self.t.project.mask_array[60, 320] = 255
        item = self._draw()
        detector.detect.return_value = (mask, [])
        with patch('ballontranslator.ui.selected_detection.measure_block', return_value=panel), \
                patch('ballontranslator.modules.textdetector.detector_koharu._panel_ink_region',
                      return_value=(panel.xyxy, mask[20:140, 310:370], 28)) as rebuild:
            run, _ = self._dispatch([item])
        self.assertTrue(run.successful)
        rebuild.assert_called_once()
        result = run.blocks[0].region_inpaint_dict
        self.assertTrue(np.all(result['inpainted'][30:45, 30:40] == 42))
        self.assertTrue(np.all(result['inpainted'][40, 10] != 42))
        self.assertEqual(result['mask'][40, 10], 255)
        self.assertEqual(np.count_nonzero(result['mask']), 151)
        self.assertEqual(result['erase_mask'][:5], [1, 340, 50, 10, 15])
        self.assertEqual(unpack_mask(result['erase_mask']).sum(), 150)
        self.assertIsNone(item.blk.erase_mask)
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertEqual(item.blk.erase_mask, result['erase_mask'])
        self.t.canvas.undo()
        self.assertIsNone(item.blk.erase_mask)
        self.t.canvas.redo()
        self.assertEqual(item.blk.erase_mask, result['erase_mask'])

    def test_drawn_final_mask_alone_consumes_overlap(self):
        _, target, mask = self._detector()
        target.plain_text_panel = True
        peer = deepcopy(target)
        peer.xyxy = [305, 20, 345, 140]
        peer.plain_text_panel = True
        # Simulate a joined fringe: the first item sees a stroke outside
        # its allowed hand rectangle, the second one actually owns it.
        project = self.t.project
        project.pages[project.current_img] = [peer, target]
        allowed = {id(peer): ([305, 20, 335, 140], mask), id(target): (target.xyxy, mask)}
        self.worker.clearStopRequest()
        self.worker._inpaint_selected(project, project.current_img, [peer, target], drawn_masks=allowed)
        self.assertIsNone(peer.region_inpaint_dict)
        self.assertIsNotNone(target.region_inpaint_dict)
        self.assertTrue(np.all(target.region_inpaint_dict['inpainted'][30:45, 35:40] == 42))

    def test_drawn_two_speakers_stay_in_one_manual_frame(self):
        detector, source, mask = self._detector()
        detector.detect.return_value[1].append(TextBlock([240, 20, 295, 135], label='text'))
        item = self._draw(230, 15, 145, 130)
        run, _ = self._dispatch([item])
        self.assertTrue(run.successful)
        detector.detect.assert_called_once()
        self.assertEqual(len(run.blocks), 1)
        self.assertFalse(run.blocks[0].bubble_layout)
        self.assertEqual(list(run.blocks[0].xyxy), [230, 15, 375, 145])

    def test_errors_and_stops_never_rewrite_unsaved_text_or_local_format(self):
        t = self.t
        self._manual_edit()
        t.project.record_translation_failure('01.png', 1, 'prior diagnostic')
        stages = ['ocr', 'translate', 'paint']
        for kind in ('error', 'cancel'):
            for index, stage in enumerate(stages):
                with self.subTest(kind=kind, stage=stage):
                    mm.create_error_dialog.reset_mock()
                    self.fault = kind, stage
                    before = self._state()
                    run = self._process()
                    MainWindow.on_blktrans_finished(t.host, run)
                    t.app.processEvents()
                    if kind == 'error':
                        mm.create_error_dialog.assert_called_once()
                        self.assertIn('01.png', mm.create_error_dialog.call_args.args[1])
                    else:
                        mm.create_error_dialog.assert_not_called()
                    t.manager._format_notice.assert_not_called()
                    self.assertEqual(self.calls, stages[:index + 1])
                    self.assertEqual(before, self._state())

    def test_skipped_ocr_box_keeps_its_overlapping_pixels_and_mask(self):
        t = self.t
        other = self._add_overlap()
        self.empty = {1}
        protected = np.s_[45:148, 240:375]
        t.project.mask_array[protected] = 127
        t.project.inpainted_array[protected] = 63
        saved = self._box(other)
        run = self._process([t.item, other])
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(list(run.skipped), [1])
        t.app.processEvents()
        t.manager._format_notice.assert_called_once()
        self.assertIn('2', str(t.manager._format_notice.call_args))
        self.assertEqual(t.item.toPlainText(), 'new translation')
        self.assertEqual(self._box(other), saved)
        self.assertEqual(self.calls, ['ocr', 'translate', 'paint'])
        self.assertTrue(np.all(t.project.inpainted_array[protected] == 63))
        self.assertTrue(np.all(t.project.mask_array[protected] == 127))
        self.assertTrue(np.all(t.project.inpainted_array[50, 100] == 42))
        self.assertEqual(t.canvas.text_undo_stack.count(), 1)

    def test_kept_symbol_protects_its_ink_not_its_enlarged_display_frame(self):
        t = self.t
        mark = self._add_overlap()
        mark.setPlainText('')
        mark.blk.translation = ''
        mark.blk.keep_original = True
        mark.blk.xyxy = [255, 68, 282, 100]
        mark.blk._bounding_rect = [90, 30, 240, 85]
        t.project.inpainted_array[:] = 76
        t.project.mask_array[:] = 0
        run = self._process(mode=3)
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(t.project.mask_array[80, 195], 255)
        self.assertEqual(t.project.mask_array[80, 260], 0)
        self.assertTrue(np.all(t.project.inpainted_array[80, 195] == 42))
        self.assertTrue(np.all(t.project.inpainted_array[80, 260] == 76))

    def test_direct_kept_request_with_empty_repair_prevents_the_entire_commit(self):
        t = self.t
        mark = self._small_kept_mark()
        before = self._state()

        def empty(image, mask):
            return np.zeros_like(mask), None, None

        for mode in (2, 3):
            with self.subTest(mode=mode), patch.object(mm, 'get_maskseg_method', return_value=empty), \
                    patch.object(mm, '_create_page_error_dialog') as notice:
                run = self._process([t.item, mark], mode=mode)
                self.assertFalse(run.successful)
                self.assertIn('第 2 框', str(notice.call_args.args[0]))
                MainWindow.on_blktrans_finished(t.host, run)
                self.assertTrue(mark.blk.keep_original)
                self.assertEqual(before, self._state())

    def test_legacy_kept_translation_after_a_brush_repair_preserves_independent_undo(self):
        from ballontranslator.ui.drawing_commands import InpaintUndoCommand

        t = self.t
        project = t.project
        detector, mark, _ = self._thin_original()
        detector.detect.return_value[0].fill(0)
        x, y, r, b = mark.blk.xyxy
        brush = np.full((b - y, r - x), 255, np.uint8)
        clean = np.full((*brush.shape, 3), 251, np.uint8)
        t.canvas.push_draw_command(InpaintUndoCommand(t.canvas, clean, brush, [x, y, r, b]))
        expected = project.inpainted_array.copy(), project.mask_array.copy()
        run, _ = self._dispatch([mark])
        self.assertTrue(run.successful)
        self.assertEqual(self.calls, ['ocr', 'translate'])
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(mark.toPlainText(), 'new translation')
        self.assertIs(mark.blk.keep_original, False)
        self.assertEqual(mark.blk.erase_mask, [])
        np.testing.assert_array_equal(project.inpainted_array, expected[0])
        np.testing.assert_array_equal(project.mask_array, expected[1])

        t.canvas.undo()
        self.assertTrue(mark.blk.keep_original)
        self.assertEqual(mark.toPlainText(), '')
        self.assertIsNone(mark.blk.erase_mask)
        np.testing.assert_array_equal(project.inpainted_array, expected[0])
        np.testing.assert_array_equal(project.mask_array, expected[1])
        t.canvas.draw_undo_stack.undo()
        np.testing.assert_array_equal(project.inpainted_array, project.img_array)
        self.assertFalse(project.mask_array.any())
        t.canvas.draw_undo_stack.redo()
        t.canvas.redo()
        self.assertEqual(mark.toPlainText(), 'new translation')
        np.testing.assert_array_equal(project.inpainted_array, expected[0])
        np.testing.assert_array_equal(project.mask_array, expected[1])

        # A later whole-page repair starts from the source. The brush mask
        # must still be available even though this action painted nothing.
        blocks = project.current_block_list()
        self.worker.inpaint_thread.inpainter.inpaint = lambda image, mask, active: np.where(
            mask[:, :, None] != 0, 251, image)
        with patch.object(project, 'save_inpainted') as saved:
            self.assertTrue(self.worker._repair_page('01.png', project.img_array,
                                                     project.mask_array, blocks, None))
        np.testing.assert_array_equal(saved.call_args.args[1], expected[0])
        self.assertEqual(mark.blk.erase_mask, pack_mask(expected[1]))

    def test_legacy_kept_translation_requires_complete_brush_coverage_and_clean_pixels(self):
        t = self.t
        project = t.project
        detector, mark, _ = self._thin_original()
        detected, (source,) = detector.detect.return_value
        detected.fill(0)
        # Fresh OCR sees only the top letter. A lower letter left in the
        # original frame still blocks the entire selection.
        source.xyxy[3] = 105
        source.set_lines_by_xywh([331, 20, 28, 85])
        project.img_array[110:125, 340:350] = 0
        for paint_to, mask_to in ((20, 140), (90, 140), (90, 90), (140, 90), (140, 20)):
            with self.subTest(paint_to=paint_to, mask_to=mask_to):
                project.inpainted_array[:] = project.img_array
                project.inpainted_array[20:paint_to, 331:359] = 255
                project.mask_array.fill(0)
                project.mask_array[20:mask_to, 331:359] = 255
                before = self._state()
                with patch.object(mm, '_create_page_error_dialog') as notice:
                    run, _ = self._dispatch([mark])
                self.assertFalse(run.successful)
                self.assertIn('第 2 框', str(notice.call_args.args[0]))
                MainWindow.on_blktrans_finished(t.host, run)
                self.assertTrue(mark.blk.keep_original)
                self.assertIsNone(mark.blk.erase_mask)
                self.assertEqual(before, self._state())

    def test_all_empty_is_an_explained_no_op(self):
        t = self.t
        self.empty = {0}
        before = self._state()
        run = self._process()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(self.calls, ['ocr'])
        self.assertEqual(list(run.skipped), [0])
        t.app.processEvents()
        t.manager._format_notice.assert_called_once()
        self.assertEqual(before, self._state())

    def test_skipped_box_protects_its_display_frame_as_well_as_ocr_bounds(self):
        t = self.t
        other = self._add_overlap()
        # A moved display frame can differ from the original OCR rectangle.
        other.setRect(QRectF(90, 30, 100, 65), update_blk_rect=False)
        other.blk._bounding_rect = other.absBoundingRect()
        self.empty = {1}
        t.project.inpainted_array[:] = 76
        t.project.mask_array[:] = 13
        run = self._process([t.item, other])
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        for y, x in [(55, 120), (65, 260)]:
            self.assertTrue(np.all(t.project.inpainted_array[y, x] == 76))
            self.assertEqual(t.project.mask_array[y, x], 13)
        self.assertTrue(np.all(t.project.inpainted_array[55, 50] == 42))
        self.assertEqual(t.project.mask_array[55, 50], 255)

    def test_keeping_a_symbol_does_not_enlarge_other_bubbles(self):
        from ballontranslator.utils.bubble_shape import BubbleShape
        t = self.t
        manager = t.manager
        manager.auto_textlayout_flag = True
        self.enterContext(patch.object(mm.pcfg, 'let_fntsize_flag', 0))

        def fit(keep):
            blocks = []
            for index, (width, text) in enumerate(((250, '明天见'), (37, '♪'))):
                x = index * 300
                rect = [x, 20, width, 90]
                original = index == 1 and keep
                block = TextBlock([x, 20, x + width, 110], _bounding_rect=rect,
                                  text=[text], translation='' if original else text,
                                  det_model='koharu', _detected_font_size=18,
                                  bubble_shape=BubbleShape.rectangle(tuple(rect)), bubble_layout=True,
                                  keep_original=True if original else None)
                block.font_size = 18
                block.set_lines_by_xywh([x, 20, 180, 70] if index == 0 else [x, 20, 12, 12])
                blocks.append(block)
            t.project.pages['01.png'] = blocks
            manager.updateSceneTextitems()
            main, mark = manager.textblk_item_list
            self.assertEqual(mark.toPlainText(), '' if keep else '♪')
            self.assertEqual(mark.blk.translation, mark.toPlainText())
            self.assertEqual(len(manager.pairwidget_list), 2)
            return main.layout.max_font_size(to_px=True)

        expected = fit(False)
        self.assertAlmostEqual(fit(True), expected, places=2)

    def _kept(self, left=310, right=370):
        block = TextBlock([left, 20, right, 140], label='text', det_model='koharu',
                          _detected_font_size=19, src_is_vertical=True, text=['ＯＫ'],
                          keep_original=True, _bounding_rect=[left, 20, right - left, 120])
        self.t.project.current_block_list().append(block)
        return self.t.manager.addTextBlock(block)

    def _thin_original(self):
        detector, source, mask = self._detector()
        source.xyxy = [331, 20, 359, 140]
        source.set_lines_by_xywh([331, 20, 28, 120])
        self.t.project.mask_array.fill(0)
        self.t.project.inpainted_array[:] = self.t.project.img_array
        return detector, self._kept(331, 359), mask

    def test_kept_strokes_survive_replacement_then_local_repair_and_undo(self):
        t = self.t
        _, mark, ink = self._thin_original()
        record = mark.blk.kept_mask = pack_mask(ink)
        mark.blk.plain_text_panel = True
        t.canvas.clearSelection()
        mark.setSelected(True)
        with patch.object(type(t.manager), 'app_clipborad', Mock()):
            t.manager.onCopyBlkItems()
        t.manager.onDeleteBlkItems(0)
        t.manager.onPasteBlkItems(fixture.QPointF(345, 80))
        pasted = t.manager.textblk_item_list[-1]
        self.assertIsNone(pasted.blk.erase_mask)
        self.assertEqual(pasted.blk.kept_mask, record)
        pasted.setPlainText('译文')
        t.manager.updateTextBlkList()
        self.assertFalse(pasted.blk.keep_original)
        run, _ = self._dispatch([pasted], mode=3)
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        np.testing.assert_array_equal(t.project.mask_array, ink)
        self.assertNotIn('kept_mask', pasted.blk.to_dict())
        t.canvas.undo()
        self.assertFalse(t.project.mask_array.any())
        self.assertEqual(pasted.blk.to_dict()['kept_mask'], record)
        t.canvas.redo()
        self.assertEqual(pasted.blk.erase_mask, record)

    def test_fixed_pixel_margins_on_thin_original_use_one_cached_detection(self):
        t = self.t
        detector, old, expected = self._thin_original()
        for pad in (3, 6, 10, 14, 20, 28):
            with self.subTest(pad=pad):
                drawn = self._draw(331 - pad, 20 - pad, 28 + 2 * pad, 120 + 2 * pad)
                index = t.canvas.text_undo_stack.index()
                run, modules = self._dispatch([drawn])
                self.assertTrue(run.successful)
                self.assertEqual('textdetector' in modules, pad == 3)
                self.assertEqual(run.blocks[0].xyxy, old.blk.xyxy)
                MainWindow.on_blktrans_finished(t.host, run)
                self.assertEqual(t.canvas.text_undo_stack.index(), index + 1)
                self.assertEqual(t.manager.textblk_item_list, [t.item, drawn])
                np.testing.assert_array_equal(t.project.mask_array, expected)
                self.assertTrue(np.all(t.project.inpainted_array[50:65, 340:350] == 42))
                t.canvas.undo()
                self.assertTrue(old.blk.keep_original)
                self.assertFalse(t.project.mask_array.any())
                t.canvas.undo()  # remove this trial's empty drawing
        detector.detect.assert_called_once()

    def test_padded_manual_style_recovers_ink_without_replacing_manual_layout(self):
        t = self.t
        _, old, mask = self._thin_original()
        drawn = self._draw(311, 0, 68, 160)
        drawn.fontformat.letter_spacing += .4
        spacing = drawn.fontformat.letter_spacing
        run, _ = self._dispatch([drawn])
        self.assertTrue(run.successful)
        self.assertNotIn(drawn.idx, run.layout_sources)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertIs(old.blk.keep_original, False)
        self.assertEqual(drawn.fontformat.letter_spacing, spacing)
        np.testing.assert_array_equal(t.project.mask_array, mask)

    def test_dialogue_inside_redraw_takes_priority_without_erasing_kept_letters(self):
        t = self.t
        detector, old, mask = self._thin_original()
        # Even a rectangle that agrees with the original by over 70% can
        # contain a second narrow line. Follow the actual OCR source.
        body = TextBlock([320, 24, 330, 136], label='text', det_model='koharu',
                         _detected_font_size=10, src_is_vertical=True)
        body.set_lines_by_xywh([320, 24, 10, 112])
        detector.detect.return_value[1].append(body)
        mask[60:75, 322:329] = 255
        t.project.img_array[60:75, 322:329] = 0
        t.project.inpainted_array[:] = t.project.img_array
        drawn = self._draw(320, 20, 39, 120)
        run, _ = self._dispatch([drawn])
        self.assertTrue(run.successful)
        self.assertEqual(run.blocks[0].xyxy, body.xyxy)
        self.assertEqual(run.replacements, {})
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertTrue(old.blk.keep_original)
        self.assertEqual(t.manager.textblk_item_list, [t.item, old, drawn])
        self.assertTrue(np.all(t.project.inpainted_array[60:75, 322:329] == 42))
        self.assertFalse(t.project.inpainted_array[50:65, 340:350].any())
        self.assertFalse(t.project.mask_array[50:65, 340:350].any())

    def test_local_retry_recognises_the_padded_original_and_rejects_missing_detections(self):
        t = self.t
        detector, old, mask = self._thin_original()
        new = self._draw(317, 6, 56, 148)
        before = self._state()
        detector.detect.return_value = mask.copy(), []
        run, _ = self._dispatch([new])
        self.assertFalse(run.successful)
        mm.create_error_dialog.assert_called_once()
        self.assertNotIn('translate', self.calls)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(self._state(), before)

        # The relaxed crop starts 52 pixels to the left of x=317.
        local = TextBlock([66, 20, 94, 140], label='text', _detected_font_size=19)
        local.set_lines_by_xywh([66, 20, 28, 120])
        detector.detect.return_value = mask[:, 265:].copy(), [local]
        run, _ = self._dispatch([new])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertIs(old.blk.keep_original, False)
        np.testing.assert_array_equal(t.project.mask_array, mask)

    def test_original_and_redraw_selected_together_cannot_create_duplicate_text(self):
        _, old, _ = self._thin_original()
        new = self._draw(317, 6, 56, 148)
        before = self._state()
        run, _ = self._dispatch([old, new])
        self.assertFalse(run.successful)
        mm.create_error_dialog.assert_called_once()
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertTrue(old.blk.keep_original)
        self.assertEqual(self._state(), before)

    def test_two_kept_regions_inside_a_drawing_report_ambiguity_without_an_edit(self):
        detector, old, _ = self._thin_original()
        second = self._kept(363, 382)
        detector.detect.return_value[1].append(deepcopy(second.blk))
        new = self._draw(307, 5, 88, 151)
        before = self._state()
        run, _ = self._dispatch([new])
        mm.create_error_dialog.assert_called_once()
        self.assertFalse(run.successful)
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertTrue(old.blk.keep_original and second.blk.keep_original)
        self.assertEqual(self._state(), before)

    def test_merged_detection_over_an_original_must_not_alias_a_second_speaker(self):
        detector, old, _ = self._thin_original()
        source = detector.detect.return_value[1][0]
        source.xyxy = [306, 17, 380, 145]
        source.set_lines_by_xywh([306, 17, 74, 128])
        # Pixels beside the original mean the empty-mask check cannot save us.
        detector.detect.return_value[0][50:65, 310:320] = 255
        self.t.project.img_array[50:65, 310:320] = 0
        new = self._draw(305, 5, 80, 151)
        before = self._state()
        run, _ = self._dispatch([new])
        mm.create_error_dialog.assert_called_once()
        self.assertFalse(run.successful)
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertTrue(old.blk.keep_original)
        self.assertNotIn('ocr', self.calls)
        self.assertEqual(self._state(), before)

    def _translate_over_original(self):
        item = self._draw(304, 14, 72, 132)
        run, _ = self._dispatch([item])
        self.assertTrue(run.successful)
        self.assertTrue(run.replacements)
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.t.app.processEvents()
        self.assertEqual(item.toPlainText(), 'new translation')
        return item

    def _undo_original_and_drawing(self):
        t = self.t
        self._detector()
        kept = self._kept()
        t.canvas.updateCanvas()
        t._save_page()
        page = t.project.current_block_list()
        original = [id(b) for b in page]
        drawn = self._translate_over_original()
        self.assertEqual([id(b) for b in page], [id(t.item.blk), id(drawn.blk)])
        t.canvas.undo()
        self.assertEqual(t.manager.textblk_item_list, [t.item, kept, drawn])
        self.assertTrue(kept.blk.keep_original)
        self.assertEqual(drawn.toPlainText(), '')
        t.canvas.undo()
        t.app.processEvents()
        # Do not flush the scene before checking: it would hide a stale project list.
        self.assertIs(t.project.current_block_list(), page)
        self.assertEqual([id(i.blk) for i in t.manager.textblk_item_list], original)
        self.assertEqual([id(b) for b in page], original)
        self._check_saved_redraw(False)
        return drawn

    def _check_saved_redraw(self, translated):
        from ballontranslator.utils.proj_imgtrans import ProjImgTrans

        t = self.t
        blocks = ProjImgTrans(t.directory.name).pages['01.png']
        self.assertEqual(len(blocks), 2)
        self.assertIs(blocks[1].keep_original, not translated)
        self.assertEqual(blocks[1].get_text(), 'recognized' if translated else 'ＯＫ')
        self.assertEqual(blocks[1].translation, 'new translation' if translated else '')

    def _revisit_redrawn_page(self, translated):
        t = self.t
        for row, key in ((1, '02.png'), (0, '01.png')):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
            self.assertEqual(t.project.current_img, key)
            self._check_saved_redraw(translated)
        self.assertEqual(len(t.manager.textblk_item_list), 2)
        self.assertEqual(len(t.project.current_block_list()), 2)
        self.assertEqual(t.manager.textblk_item_list[1].toPlainText(), 'new translation' if translated else '')
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        self._check_saved_redraw(translated)

    def test_redo_original_and_drawing_then_revisit_and_save(self):
        drawn = self._undo_original_and_drawing()
        t = self.t
        t.canvas.redo()
        t.canvas.redo()
        t.app.processEvents()
        self.assertEqual(t.manager.textblk_item_list, [t.item, drawn])
        self.assertEqual([id(b) for b in t.project.current_block_list()], [id(t.item.blk), id(drawn.blk)])
        self.assertIs(drawn.blk.keep_original, False)
        self.assertEqual(t.project.mask_array[55, 345], 255)
        self._revisit_redrawn_page(True)

    def test_original_can_be_redrawn_at_same_position_after_full_undo(self):
        self._undo_original_and_drawing()
        self._revisit_redrawn_page(False)
        self._detector()
        replacement = self._translate_over_original()
        self.assertIs(self.t.project.current_block_list()[1], replacement.blk)
        self.assertEqual(self.t.project.mask_array[55, 345], 255)
        self._revisit_redrawn_page(True)

    def _save_between_replacement_undos(self, steps: int) -> None:
        from ballontranslator.utils.proj_imgtrans import ProjImgTrans

        t = self.t
        detector, source, mask = self._detector()
        self._kept()
        t.project.img_array[150:172, 100:110] = 0
        mask[150:172, 100:110] = 255
        ordinary = TextBlock([80, 130, 140, 190], label='text', det_model='koharu')
        ordinary.set_lines_by_xywh([80, 130, 60, 60])
        detector.detect.return_value = mask, [source, ordinary]
        t.canvas.updateCanvas()
        t._save_page()
        note = self._draw(80, 130, 60, 60)
        run, _ = self._dispatch([note])
        self.assertTrue(run.successful)
        self.assertFalse(run.replacements)
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertEqual(note.toPlainText(), 'new translation')
        self.assertEqual(len(t.project.current_block_list()), 2)

        self._translate_over_original()
        for _ in range(steps):
            t.canvas.undo()
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        # One undo leaves the user's new, empty drawing on the saved page.
        expected = ['Hello\nworld', '', 'new translation'] + ([''] if steps == 1 else [])

        def check_saved_page() -> None:
            self.assertEqual([i.toPlainText() for i in t.manager.textblk_item_list], expected)
            self.assertEqual([b.translation for b in t.project.current_block_list()], expected)
            saved = ProjImgTrans(t.directory.name).pages['01.png']
            self.assertEqual([b.translation for b in saved], expected)
            self.assertTrue(saved[1].keep_original)

        check_saved_page()
        for _ in range(steps):
            t.canvas.redo()
        self.assertFalse(t.project.current_block_list()[1].keep_original)
        for _ in range(steps):
            t.canvas.undo()
        # Check before any manual save can repair the in-memory list.
        check_saved_page()
        for row, key in ((1, '02.png'), (0, '01.png')):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
            self.assertEqual(t.project.current_img, key)
        check_saved_page()
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        check_saved_page()

    def test_save_after_undo_translation_keeps_ordinary_translation_and_drawing(self) -> None:
        self._save_between_replacement_undos(1)

    def test_save_after_undo_drawing_keeps_ordinary_translation_only(self) -> None:
        self._save_between_replacement_undos(2)

    def test_undo_replacement_restores_only_previously_published_frames(self):
        t = self.t
        self._detector()
        kept = self._kept()
        saved = self._draw(80, 140, 40, 40)
        t._save_page()
        pending = self._draw(180, 140, 40, 40)
        drawn = self._translate_over_original()
        t.canvas.undo()
        self.assertEqual(t.manager.textblk_item_list, [t.item, kept, saved, pending, drawn])
        self.assertEqual([id(b) for b in t.project.current_block_list()],
                         [id(i.blk) for i in (t.item, kept, saved)])

    def test_redrawn_original_is_replaced_once_with_pixels_history_and_reading_order(self):
        from ballontranslator.utils.original_text import original_area
        from ballontranslator.utils.proj_imgtrans import ProjImgTrans

        t = self.t
        self._detector()
        old = self._kept()
        neighbour = self._kept(365, 390)
        drawn = self._draw(308, 18, 64, 124)
        t.project.mask_array.fill(0)
        t.project.inpainted_array[:] = t.project.img_array
        before = self._state()
        index = t.canvas.text_undo_stack.index()
        run, _ = self._dispatch([drawn])
        self.assertTrue(run.successful)
        self.assertEqual(before, self._state())
        self.assertTrue(old.blk.keep_original)
        MainWindow.on_blktrans_finished(t.host, run)
        for replay in (False, True):
            if replay:
                t.canvas.redo()
            self.assertEqual(t.canvas.text_undo_stack.index(), index + 1)
            self.assertEqual(t.manager.textblk_item_list, [t.item, drawn, neighbour])
            self.assertIs(old.blk.keep_original, False)
            self.assertIs(drawn.blk.keep_original, False)
            self.assertTrue(neighbour.blk.keep_original)
            self.assertEqual(drawn.toPlainText(), 'new translation')
            self.assertTrue(np.all(t.project.inpainted_array[50:65, 340:350] == 42))
            self.assertTrue(np.all(t.project.mask_array[50:65, 340:350] == 255))
            if not replay:
                t.canvas.undo()
                self.assertTrue(old.blk.keep_original)
                self.assertIsNone(drawn.blk.keep_original)
                self.assertEqual(t.manager.textblk_item_list, [t.item, old, neighbour, drawn])
                self.assertEqual(self._state()[:-1], before[:-1])
        t.manager.updateTextBlkList()
        t.project.save()
        page = ProjImgTrans(t.directory.name).pages[t.project.current_img]
        self.assertEqual(len(page), 3)
        self.assertEqual(page[1].translation, 'new translation')
        self.assertIs(page[1].keep_original, False)
        protected = original_area(page, t.project.mask_array.shape)
        self.assertFalse(protected[55, 345])
        self.assertTrue(protected[55, 375])

    def test_redrawn_original_never_releases_a_neighbours_ink_or_marks(self):
        t = self.t
        _, _, mask = self._detector()
        self._kept()
        other = self._kept(366, 390)
        other.blk.overlay_marks = [[354, 50, 357, 65]]
        mask[50:65, 354:370] = 255
        # Two pixels of a separate neighbour's stroke protrude past its box.
        mask[80:96, 364:374] = 255
        t.project.inpainted_array.fill(100)
        t.project.mask_array.fill(0)
        drawn = self._draw(308, 18, 64, 124)
        run, _ = self._dispatch([drawn])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertIs(other.blk.keep_original, True)
        self.assertFalse(t.project.mask_array[80:96, 364:374].any())
        self.assertTrue(np.all(t.project.inpainted_array[80:96, 364:374] == 100))
        for x, expected in ((345, 42), (355, 100), (362, 42), (368, 100)):
            self.assertEqual(t.project.mask_array[55, x], 255 if expected == 42 else 0)
            self.assertTrue(np.all(t.project.inpainted_array[55, x] == expected))

    def test_redrawn_original_on_failure_skip_cancel_or_stale_result_is_untouched(self):
        t = self.t
        self._detector()
        old = self._kept()
        drawn = self._draw()
        before = self._state()
        for fault in (('error', 'translate'), ('error', 'paint'), ('cancel', 'paint'), None):
            self.fault = fault
            self.empty = {0} if fault is None else set()
            run, _ = self._dispatch([drawn])
            MainWindow.on_blktrans_finished(t.host, run)
            self.assertTrue(old.blk.keep_original)
            self.assertEqual(self._state(), before)
        self.empty.clear()
        run, _ = self._dispatch([drawn])
        self.assertTrue(run.successful)
        t.host.module_manager._helper_page_revision += 1
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertTrue(old.blk.keep_original)
        self.assertEqual(self._state(), before)

    def test_undersized_redraw_uses_all_detected_ink_but_ocr_alone_keeps_original(self):
        t = self.t
        _, _, mask = self._detector()
        mask[21:26, 320:330] = 255
        old = self._kept()
        drawn = self._draw(316, 32, 48, 96)
        t.project.mask_array.fill(0)
        run, _ = self._dispatch([drawn])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        np.testing.assert_array_equal(t.project.mask_array, mask)
        t.canvas.undo()
        self.assertTrue(old.blk.keep_original)
        with patch('ballontranslator.ui.selected_detection._local', return_value=(None, None)):
            ocr, _ = self._dispatch([drawn], mode=0)
        self.assertTrue(ocr.successful)
        MainWindow.on_blktrans_finished(t.host, ocr)
        self.assertTrue(old.blk.keep_original)
        self.assertIn(old, t.manager.textblk_item_list)
        self.assertFalse(t.project.mask_array.any())

    def test_two_drawings_cannot_silently_take_the_same_kept_original(self):
        self._detector()
        old = self._kept()
        drawings = [self._draw(), self._draw(308, 18, 64, 124)]
        before = self._state()
        with patch.object(mm, '_create_page_error_dialog') as report:
            run, _ = self._dispatch(drawings)
        report.assert_called_once()
        self.assertFalse(run.successful)
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertEqual(self._state(), before)
        self.assertTrue(old.blk.keep_original)

    def test_replacement_cannot_expose_its_original_to_second_selected_box(self):
        t = self.t
        self._detector()
        old = self._kept()
        other = self._add_overlap()
        other.blk.xyxy = [240, 80, 375, 148]
        drawn = self._draw()
        t.project.inpainted_array.fill(100)
        t.project.mask_array.fill(0)
        # The second selection paints a solid rectangle. It must not fill
        # the gaps between the letters or overwrite the first repair.
        self.worker.inpaint_thread.inpainter.inpaint = lambda image, mask: image - 20
        run, _ = self._dispatch([drawn, other])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertIs(old.blk.keep_original, False)
        self.assertEqual(t.project.mask_array[85, 330], 0)
        self.assertTrue(np.all(t.project.inpainted_array[85, 330] == 100))
        self.assertTrue(np.all(t.project.inpainted_array[55, 345] == 80))
        self.assertTrue(np.all(t.project.inpainted_array[85, 270] == 80))
        t.canvas.undo()
        self.assertTrue(old.blk.keep_original)
        self.assertFalse(t.project.mask_array.any())

    def test_missing_redraw_mask_reports_error_instead_of_overlaying_translation(self):
        t = self.t
        _, _, mask = self._detector()
        mask.fill(0)
        old = self._kept()
        drawn = self._draw()
        before = self._state()
        with patch.object(mm, '_create_page_error_dialog') as report:
            run, _ = self._dispatch([drawn])
        self.assertFalse(run.successful)
        report.assert_called_once()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertTrue(old.blk.keep_original)
        self.assertEqual(self._state(), before)

    def _small_kept_mark(self):
        t = self.t
        _, source, _ = self._detector()
        source.xyxy = [335, 45, 355, 70]
        source.set_lines_by_xywh([335, 45, 20, 25])
        block = deepcopy(source)
        block.text = ['！']
        block.keep_original = True
        block._bounding_rect = [320, 30, 50, 60]
        t.project.current_block_list().append(block)
        t.project.mask_array.fill(0)
        t.project.inpainted_array[:] = t.project.img_array
        return t.manager.addTextBlock(block)

    def test_undo_kept_mark_then_redraw_after_saving_and_switching_pages(self) -> None:
        t = self.t
        mark = self._small_kept_mark()
        area = list(mark.blk.xyxy)
        frame = mark.absBoundingRect()
        run, _ = self._dispatch([mark])
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        expected = t.project.mask_array.copy()
        self.assertEqual(expected[55, 345], 255)
        for cycle in range(2):
            if cycle:
                t.canvas.redo()
                self.assertFalse(mark.blk.keep_original)
                np.testing.assert_array_equal(t.project.mask_array, expected)
            t.canvas.undo()
            self.assertTrue(mark.blk.keep_original)
            self.assertEqual(mark.absBoundingRect(), frame)
            self.assertEqual(list(mark.blk.xyxy), area)
            self.assertFalse(t.project.mask_array.any())

        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        saved = fixture.ProjImgTrans(t.directory.name).pages['01.png'][1]
        self.assertEqual(list(saved.xyxy), area)
        self.assertEqual(saved.bounding_rect(), frame)
        for row in (1, 0):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
        mark = t.manager.textblk_item_list[1]
        self.assertEqual(list(mark.blk.xyxy), area)
        # Switching pages reloaded the white fixture. Put its synthetic ink back.
        _, source, _ = self._detector()
        source.xyxy = list(area)
        source.set_lines_by_xywh([335, 45, 20, 25])
        for pad in (4, 6, 14, 28):
            with self.subTest(pad=pad):
                drawn = self._draw(335 - pad, 45 - pad, 20 + pad * 2, 25 + pad * 2)
                run, _ = self._dispatch([drawn])
                self.assertTrue(run.successful)
                self.assertEqual(run.replacements, {drawn.idx: mark.idx})
                MainWindow.on_blktrans_finished(t.host, run)
                self.assertEqual(drawn.toPlainText(), 'new translation')
                np.testing.assert_array_equal(t.project.mask_array, expected)
                self.assertTrue(np.all(t.project.inpainted_array[55, 345] == 42))
                t.canvas.undo()
                t.canvas.undo()
                self.assertTrue(mark.blk.keep_original)
                self.assertEqual(list(mark.blk.xyxy), area)

    def test_undo_kept_mark_restores_columns_and_dots_with_fallback_layout(self) -> None:
        t = self.t
        mark = self._small_kept_mark()
        mark.blk.overlay_columns = [[335, 45, 355, 70]]
        mark.blk.overlay_marks = [[356, 48, 359, 51]]
        before = deepcopy((mark.blk.xyxy, mark.blk.overlay_columns, mark.blk.overlay_marks))
        run, _ = self._dispatch([mark])
        self.assertTrue(run.successful)
        run.layout_sources.clear()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertFalse(mark.blk.keep_original)
        t.canvas.undo()
        self.assertEqual((mark.blk.xyxy, mark.blk.overlay_columns, mark.blk.overlay_marks), before)

    def test_repeated_selective_erase_is_additive_only_after_commit(self) -> None:
        t = self.t
        old = t.item.blk.erase_mask = pack_mask(np.eye(3, dtype=np.uint8), 350, 160)
        run = self._process(mode=3)
        self.assertTrue(run.successful)
        self.assertEqual(t.item.blk.erase_mask, old)
        new = run.blocks[0].region_inpaint_dict['erase_mask']
        MainWindow.on_blktrans_finished(t.host, run)
        combined = t.item.blk.erase_mask
        self.assertEqual(combined[:5], [1, 0, 0, 353, 163])
        self.assertEqual(unpack_mask(combined).sum(), unpack_mask(new).sum() + 3)
        t.canvas.undo()
        self.assertEqual(t.item.blk.erase_mask, old)
        t.canvas.redo()
        self.assertEqual(t.item.blk.erase_mask, combined)
        t.item.setRotation(15)
        t.item.setPos(120, 30)
        self.assertEqual(t.item.blk.erase_mask, combined)
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        saved = fixture.ProjImgTrans(t.directory.name).pages['01.png'][0]
        self.assertEqual(saved.erase_mask, combined)

    def test_ordinary_spot_repair_keeps_the_first_mask_through_history_and_save(self) -> None:
        t = self.t
        original = np.zeros_like(t.project.mask_array)
        original[12:35, 16:28] = 255
        t.project.mask_array[:] = original
        t.item.blk.erase_mask = pack_mask(original)

        def spot(image, mask):
            patch = np.zeros_like(mask)
            patch[64:69, 80:84] = 255
            return patch, None, None

        with patch.object(mm, 'get_maskseg_method', return_value=spot):
            run = self._process(mode=3)
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        combined = original.copy()
        combined[64:69, 80:84] = 255
        np.testing.assert_array_equal(t.project.mask_array, combined)
        self.assertEqual(t.item.blk.erase_mask, pack_mask(combined))
        t.canvas.undo()
        np.testing.assert_array_equal(t.project.mask_array, original)
        t.canvas.redo()
        np.testing.assert_array_equal(t.project.mask_array, combined)
        t._save_page()
        self.assertEqual(fixture.ProjImgTrans(t.directory.name).pages['01.png'][0].erase_mask,
                         pack_mask(combined))

    def test_only_an_in_place_replacement_inherits_orphaned_strokes(self) -> None:
        t = self.t
        t.project.mask_array[:] = 0
        t.project.mask_array[12:35, 16:28] = 255
        record = t.item.blk.erase_mask = pack_mask(t.project.mask_array)
        with patch.object(type(t.manager), 'app_clipborad', Mock()):
            t.manager.onCopyBlkItems()
        pos = fixture.QPointF(150, 60)
        t.manager.onPasteBlkItems(pos)
        self.assertEqual(t.manager.textblk_item_list[-1].blk.erase_mask, [])
        t.canvas.undo()
        t.item.setSelected(True)
        t.manager.onDeleteBlkItems(0)
        self.assertFalse(t.manager.textblk_item_list)
        t.manager.onPasteBlkItems(fixture.QPointF(345, 135))
        self.assertEqual(t.manager.textblk_item_list[-1].blk.erase_mask, [])
        t.canvas.undo()
        t.manager.onPasteBlkItems(pos)
        pasted, = t.manager.textblk_item_list
        self.assertEqual(pasted.blk.erase_mask, record)
        t.canvas.undo()
        t.canvas.redo()
        t._save_page()
        self.assertEqual(fixture.ProjImgTrans(t.directory.name).pages['01.png'][0].erase_mask, record)
        pasted.setSelected(True)
        t.manager.onDeleteBlkItems(1)
        self.assertFalse(t.project.mask_array.any())
        t.canvas.undo()
        self.assertEqual(pack_mask(t.project.mask_array), record)

    def test_copy_does_not_transfer_erased_pixels_to_a_new_frame(self) -> None:
        t = self.t
        old = t.item.blk.erase_mask = pack_mask(np.eye(3, dtype=np.uint8), 1, 1)
        for pending in (False, True):
            if pending:
                self._manual_edit()
            t.canvas.clearSelection()
            t.item.setSelected(True)
            with patch.object(type(t.manager), 'app_clipborad', Mock()):
                t.canvas.on_copy()
            copied, = t.canvas.clipboard_blks
            self.assertEqual(copied.erase_mask, [])
            self.assertEqual(t.item.blk.erase_mask, old)

    def test_failed_or_cancelled_repair_preserves_previous_ownership(self) -> None:
        t = self.t
        old = t.item.blk.erase_mask = pack_mask(np.eye(3, dtype=np.uint8), 1, 1)
        for reason in ('error', 'cancel'):
            self.fault = (reason, 'paint')
            run = self._process(mode=3)
            self.assertFalse(run.successful)
            MainWindow.on_blktrans_finished(t.host, run)
            self.assertEqual(t.item.blk.erase_mask, old)
        self.fault = None
        run = self._process(mode=0)
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(t.item.blk.erase_mask, old)

    def test_copy_carries_unsaved_colour_without_updating_project(self) -> None:
        t = self.t
        self._draw()
        t.canvas.clearSelection()
        t.item.setFontColor([200, 0, 0])
        t.item.setSelected(True)
        self.assertTrue(t.canvas.text_change_unsaved())
        before = deepcopy(t.item.blk.to_dict())
        with patch.object(type(t.manager), 'app_clipborad', Mock()):
            t.canvas.on_copy()
        copied, = t.canvas.clipboard_blks
        self.assertEqual(list(copied.fontformat.frgb), [200, 0, 0])
        self.assertEqual(t.item.blk.to_dict(), before)
        self.assertEqual(len(t.project.current_block_list()), 1)

    def _search_current_page(self, query: str):
        from ballontranslator.ui.global_search_widget import GlobalSearchWidget

        t = self.t
        widget = GlobalSearchWidget(t.host)
        widget.imgtrans_proj = t.project
        widget.setupReplaceThread(t.manager.pairwidget_list, t.manager.textblk_item_list)
        widget.search_editor.setPlainText(query)
        widget.commit_search()
        return widget

    def _undo_then_revisit_original_page(self) -> None:
        t = self.t
        t.canvas.undo()
        self.assertEqual(t.manager.textblk_item_list, [t.item])
        for row, page in ((1, '02.png'), (0, '01.png')):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
            self.assertEqual(t.project.current_img, page)
        self.assertEqual([item.toPlainText() for item in t.manager.textblk_item_list], ['Hello\nworld'])
        self.assertEqual([b.translation for b in t.project.current_block_list()], ['Hello\nworld'])
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        saved = fixture.ProjImgTrans(t.directory.name).pages['01.png']
        self.assertEqual([(b.get_text(), b.translation) for b in saved], [('source', 'Hello\nworld')])

    def test_search_includes_new_drawings_without_publishing_them(self) -> None:
        t = self.t
        drawn = self._draw()
        drawn.setPlainText('needle')
        widget = self._search_current_page('needle')
        self.assertEqual(widget.counter_sum, 1)
        self.assertEqual(list(widget.search_tree.sm.item(0, 0).blkid2match['trans']), [1])
        self.assertEqual(len(t.project.current_block_list()), 1)
        self._undo_then_revisit_original_page()

    def test_search_after_deleting_last_item_cannot_resurrect_or_drop_it(self) -> None:
        t = self.t
        t.item.setSelected(True)
        t.manager.onDeleteBlkItems(0)
        self.assertFalse(t.manager.textblk_item_list)
        self.assertEqual(self._search_current_page('world').counter_sum, 0)
        self.assertEqual(len(t.project.current_block_list()), 1)
        self._undo_then_revisit_original_page()

    def test_search_pending_translation_does_not_commit_the_edit(self) -> None:
        t = self.t
        edit = t._edit()
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'X')
        t.app.processEvents()
        self.assertEqual(self._search_current_page('worldX').counter_sum, 1)
        self.assertEqual(t.item.blk.translation, 'Hello\nworld')
        self._undo_then_revisit_original_page()

    def _replace_source_then_turn(self, edit_first: bool) -> None:
        t = self.t
        if edit_first:
            edit = t._edit(source=True)
            edit.moveCursor(QTextCursor.MoveOperation.End)
            QTest.keyClicks(edit, ' edited')
            t.app.processEvents()
        widget = t.host.global_search_widget = self._search_current_page('source')
        widget.range_combobox.setCurrentIndex(1)
        widget.commit_search()
        widget.replace_thread._search_proj('SRC')
        before = t.canvas.text_undo_stack.index()
        MainWindow.on_global_replace_finished(t.host)
        self.assertEqual(t.canvas.text_undo_stack.index(), before + 1)
        if edit_first:
            t.canvas.undo()
        expected = 'source edited' if edit_first else 'SRC'
        self.assertEqual(t.manager.pairwidget_list[0].e_source.toPlainText(), expected)
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        if edit_first:
            t.canvas.redo()
            t.canvas.undo()
        else:
            t.canvas.undo()
            t.canvas.redo()
        self.assertEqual(t.manager.pairwidget_list[0].e_source.toPlainText(), expected)
        self.assertEqual(t.project.current_block_list()[0].get_text(), expected)
        for row in (1, 0):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
        self.assertEqual(t.manager.pairwidget_list[0].e_source.toPlainText(), expected)
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        saved = fixture.ProjImgTrans(t.directory.name).pages['01.png'][0]
        self.assertEqual((saved.get_text(), saved.translation), (expected, 'Hello\nworld'))

    def test_redo_source_replacement_after_saving_keeps_the_replacement(self) -> None:
        self._replace_source_then_turn(edit_first=False)

    def test_undo_source_replacement_after_saving_keeps_the_manual_edit(self) -> None:
        self._replace_source_then_turn(edit_first=True)

    def test_text_export_failure_cannot_publish_pending_deletion(self) -> None:
        t = self.t
        t.host.on_req_update_pagetext = MethodType(MainWindow.on_req_update_pagetext, t.host)
        t.manager.onDeleteBlkItems(0)
        with patch.object(fixture.ProjImgTrans, 'dump_txt', side_effect=PermissionError('locked')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
            MainWindow.on_export_txt(t.host, 'translation')
        report.assert_called_once()
        self.assertEqual(len(t.project.current_block_list()), 1)
        self._undo_then_revisit_original_page()

    def test_doc_export_snapshot_is_detached_and_includes_live_edits(self) -> None:
        t = self.t
        t.host.on_req_update_pagetext = MethodType(MainWindow.on_req_update_pagetext, t.host)
        t.host.export_doc_thread = Mock()
        t.project.pages['02.png'] = [TextBlock(translation='other')]
        self._manual_edit()
        MainWindow.on_export_doc(t.host)
        snapshot, = t.host.export_doc_thread.exportAsDoc.call_args.args
        self.assertEqual(snapshot.pages['01.png'][0].translation, 'Hello\nworld unsaved')
        self.assertEqual(snapshot.pages['01.png'][0].rich_text, t.item.toHtml())
        self.assertEqual(t.item.blk.translation, 'Hello\nworld')
        t.project.pages['02.png'][0].translation = 'later'
        self.assertEqual(snapshot.pages['02.png'][0].translation, 'other')

    def test_no_numeric_layout_matches_preserves_undo_of_a_deleted_box(self) -> None:
        t = self.t
        t.host.on_req_update_pagetext = MethodType(MainWindow.on_req_update_pagetext, t.host)
        t.host.auto_tate_chu_yoko_thread = worker = Mock()
        worker.isRunning.return_value = False
        t.host.auto_tate_chu_yoko_progress = Mock()
        t.manager.onDeleteBlkItems(0)
        MainWindow.apply_auto_tate_chu_yoko_to_project(t.host)
        self.assertEqual(worker.start_processing.call_args.args[0]['01.png'], [])
        MainWindow.on_auto_tate_chu_yoko_processing_finished(t.host, 0, ())
        self.assertEqual(len(t.project.current_block_list()), 1)
        self._undo_then_revisit_original_page()

    def test_numeric_layout_keeps_both_editors_and_disk_in_sync_after_undo(self) -> None:
        from ballontranslator.ui import mainwindow as mw
        from ballontranslator.utils.config import AutoTateChuYokoConfig

        t = self.t
        t.item.setVertical(True)
        t.item.setPlainText('')
        t.manager.pairwidget_list[0].e_trans.setPlainText('')
        t._save_page()
        edit = t._edit()
        QTest.keyClicks(edit, '12!')
        t.app.processEvents()
        t.host.on_req_update_pagetext = MethodType(MainWindow.on_req_update_pagetext, t.host)
        worker = t.host.auto_tate_chu_yoko_thread = mw.AutoTateChuYokoThread(t.host)
        t.host.auto_tate_chu_yoko_progress = Mock()
        worker.processing_finished.connect(lambda n, blocks:
            MainWindow.on_auto_tate_chu_yoko_processing_finished(t.host, n, blocks))
        settings = AutoTateChuYokoConfig(enabled=True, max_length=2)
        with patch.object(mw.pcfg, 'auto_tate_chu_yoko', settings):
            MainWindow.apply_auto_tate_chu_yoko_to_project(t.host)
            self.assertTrue(worker.wait(30000))
            t.app.processEvents()
        self.assertTrue(t.canvas.text_undo_stack.canUndo())
        t.canvas.undo()
        self.assertTrue(t.canvas.text_change_unsaved())
        self.assertEqual((edit.toPlainText(), t.item.toPlainText()), ('12!', '12!'))
        edit.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(edit, 'x')
        t.app.processEvents()
        self.assertEqual((edit.toPlainText(), t.item.toPlainText()), ('12!x', '12!x'))
        t.canvas.undo()
        self.assertEqual((edit.toPlainText(), t.item.toPlainText()), ('12!', '12!'))
        for row in (1, 0):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
        self.assertEqual(t.manager.textblk_item_list[0].toPlainText(), '12!')
        self.assertEqual(t.project.current_block_list()[0].translation, '12!')
        self.assertEqual(fixture.ProjImgTrans(t.directory.name).pages['01.png'][0].translation, '12!')

    def test_failed_save_then_undo_does_not_lose_a_saved_translation(self) -> None:
        t = self.t
        t.manager.onDeleteBlkItems(0)
        with patch.object(t.project, 'save', side_effect=PermissionError('locked')), \
                patch('ballontranslator.ui.mainwindow.create_error_dialog') as report:
            self.assertFalse(t.host.saveCurrentPage(wait_for_write=True))
        report.assert_called_once()
        self._undo_then_revisit_original_page()

    def test_copy_then_undo_new_box_does_not_save_a_phantom_on_page_turn(self) -> None:
        t = self.t
        t.canvas.clearSelection()
        original = t.project.current_block_list()
        drawn = self._draw()
        stack = t.canvas.text_undo_stack
        old_index = stack.index()
        clipboard = Mock()
        with patch.object(type(t.manager), 'app_clipborad', clipboard):
            t.canvas.on_copy()
        clipboard.setText.assert_called_once()
        self.assertEqual(len(t.canvas.clipboard_blks), 1)
        self.assertEqual(stack.index(), old_index)
        t.canvas.undo()
        self.assertNotIn(drawn, t.manager.textblk_item_list)
        self.assertIs(t.project.current_block_list(), original)
        self.assertEqual(len(original), 1)
        for row, page in ((1, '02.png'), (0, '01.png')):
            t.host.pageList.setCurrentRow(row)
            t.app.processEvents()
            self.assertEqual(t.project.current_img, page)
            self.assertEqual(len(fixture.ProjImgTrans(t.directory.name).pages['01.png']), 1)
        self.assertEqual(len(t.manager.textblk_item_list), 1)
        self.assertTrue(t.host.saveCurrentPage(wait_for_write=True))
        self.assertEqual(len(fixture.ProjImgTrans(t.directory.name).pages['01.png']), 1)

    def test_copy_live_text_and_format_only_to_clipboard_then_paste(self) -> None:
        t = self.t
        self._manual_edit()
        source = t._edit(source=True)
        source.moveCursor(QTextCursor.MoveOperation.End)
        QTest.keyClicks(source, ' edited')
        t.app.processEvents()
        t.item.setSelected(True)
        before = deepcopy(t.item.blk.to_dict())
        clipboard = Mock()
        with patch.object(type(t.manager), 'app_clipborad', clipboard):
            t.canvas.on_copy()
        copied, = t.canvas.clipboard_blks
        self.assertEqual(copied.translation, 'Hello\nworld unsaved')
        self.assertEqual(copied.get_text(), 'source edited')
        self.assertEqual(copied.rich_text, t.item.toHtml())
        self.assertEqual(clipboard.setText.call_args.args[0], copied.translation)
        self.assertEqual(t.item.blk.to_dict(), before)
        t.canvas.clearSelection()
        t.canvas.on_paste(fixture.QPointF(150, 70))
        pasted = t.manager.textblk_item_list[-1]
        self.assertIsNot(pasted, t.item)
        self.assertEqual(pasted.toPlainText(), copied.translation)
        self.assertEqual(pasted.blk.get_text(), copied.get_text())
        self.assertTrue(pasted.document().find('world').charFormat().fontUnderline())
        t.canvas.undo()
        self.assertEqual(t.manager.textblk_item_list, [t.item])
        self.assertEqual(t.item.toPlainText(), copied.translation)

    def test_copy_multiple_boxes_keeps_relative_positions_without_publishing(self) -> None:
        t = self.t
        first = self._draw(80, 130, 60, 60)
        second = self._draw(240, 130, 50, 40)
        t.canvas.clearSelection()
        for item in (first, second):
            item.setSelected(True)
        first.setPlainText('A')
        second.setPlainText('B')
        clipboard = Mock()
        with patch.object(type(t.manager), 'app_clipborad', clipboard):
            t.canvas.on_copy()
        self.assertEqual(clipboard.setText.call_args.args[0], 'A\nB')
        a, b = t.canvas.clipboard_blks
        self.assertEqual([a.translation, b.translation], ['A', 'B'])
        x, y, width, height = a.bounding_rect()
        self.assertAlmostEqual(x + width / 2, 0, delta=1)
        self.assertAlmostEqual(y + height / 2, 0, delta=1)
        for axis in (0, 1):
            self.assertAlmostEqual(b.bounding_rect()[axis] - a.bounding_rect()[axis],
                                   second.absBoundingRect()[axis] - first.absBoundingRect()[axis])
        self.assertEqual(len(t.project.current_block_list()), 1)

    def test_correcting_kept_source_or_typing_a_translation_is_reversible_across_saves(self):
        t = self.t
        mark = self._small_kept_mark()
        pair = t.manager.pairwidget_list[mark.idx]

        def check(source, translation, kept):
            t._save_page()
            disk = fixture.ProjImgTrans(t.directory.name).pages['01.png'][mark.idx]
            for block in (mark.blk, disk):
                self.assertEqual((block.get_text(), block.translation), (source, translation))
                self.assertIs(block.keep_original, kept)

        for edit, text, source, translation in (
            (pair.e_source, '嘘だろ！？', '嘘だろ！？', ''),
            (pair.e_trans, '真的？', '！', '真的？'),
        ):
            with self.subTest(text=text):
                edit.setFocus()
                t.app.processEvents()
                cursor = edit.textCursor()
                cursor.select(QTextCursor.SelectionType.Document)
                cursor.insertText(text)
                t.app.processEvents()
                self.assertIs(t.manager.snapshot_blocks([mark])[0].keep_original, False)
                self.assertIs(mark.blk.keep_original, True)
                check(source, translation, False)
                t.canvas.undo_textedit()
                check('！', '', True)
                t.canvas.redo_textedit()
                check(source, translation, False)
                t.canvas.undo_textedit()
                check('！', '', True)

    def test_original_flag_follows_explicit_processing_undo_and_redo(self):
        t = self.t
        self._detector()
        item = self._draw()
        del item._new_drawn_state
        item.blk.label = 'text'
        item.blk.text = ['♪']
        item.blk.keep_original = True
        t.manager.pairwidget_list[item.idx].e_source.setPlainText('♪')
        rect = item.absBoundingRect()
        t.project.mask_array.fill(0)
        run, modules = self._dispatch([item])
        self.assertIn('textdetector', modules)
        self.assertTrue(run.successful)
        self.assertTrue(item.blk.keep_original)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertIs(item.blk.keep_original, False)
        self.assertEqual(item.toPlainText(), 'new translation')
        self.assertEqual(t.project.mask_array[55, 345], 255)
        self.assertIs(item.blk.to_dict()['keep_original'], False)
        t.canvas.undo()
        self.assertEqual(item.absBoundingRect(), rect)
        self.assertTrue(item.blk.keep_original)
        self.assertEqual(item.toPlainText(), '')
        self.assertFalse(t.project.mask_array.any())
        t.canvas.redo()
        self.assertIs(item.blk.keep_original, False)
        self.assertEqual(t.project.mask_array[55, 345], 255)

    def test_kept_neighbour_survives_overlapping_repair_and_counts_as_complete(self):
        t = self.t
        other = self._add_overlap()
        other.blk.keep_original = True
        other.setPlainText('')
        other.blk.translation = other.blk.rich_text = ''
        t.project.inpainted_array.fill(100)
        t.project.mask_array.fill(0)
        run = self._process([t.item])
        self.assertIsNotNone(run.history)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertTrue(other.blk.keep_original)
        self.assertEqual(t.project.mask_array[65, 260], 0)
        self.assertTrue(np.all(t.project.inpainted_array[65, 260] == 100))
        self.assertTrue(np.all(t.project.inpainted_array[65, 170] == 42))

    def test_failed_translation_and_ocr_only_keep_the_original_choice(self):
        t = self.t
        other = self._add_overlap()
        other.setPlainText('')
        other.blk.translation = other.blk.rich_text = ''
        other.blk.keep_original = True
        self.fault = ('error', 'translate')
        failed = self._process([other], mode=-1)
        self.assertFalse(failed.successful)
        MainWindow.on_blktrans_finished(t.host, failed)
        self.assertTrue(other.blk.keep_original)
        self.fault = None
        MainWindow.on_blktrans_finished(t.host, self._process([other], mode=0))
        self.assertTrue(other.blk.keep_original)
        MainWindow.on_blktrans_finished(t.host, self._process([other], mode=-1))
        self.assertIs(other.blk.keep_original, False)
        t.canvas.undo()
        self.assertTrue(other.blk.keep_original)

    def test_successive_overlapping_repairs_use_the_previous_pixels(self):
        t = self.t
        other = self._add_overlap()
        t.project.inpainted_array[:] = 100
        self.worker.inpaint_thread.inpainter.inpaint = lambda image, mask: image - 20
        run = self._process([t.item, other], mode=3)
        MainWindow.on_blktrans_finished(t.host, run)
        # These two repairs actually ran twice in the overlap. Neither
        # rectangle may claim the pixels written exclusively by the other.
        first, second = t.item.blk.erase_mask, other.blk.erase_mask
        self.assertEqual(first[1:5], [0, 0, 300, 120])
        self.assertEqual(second[1:5], [240, 45, 135, 103])
        for x, expected in ((170, 80), (260, 60), (340, 80), (390, 100)):
            self.assertTrue(np.all(t.project.inpainted_array[65, x] == expected), x)
        t.canvas.undo()
        self.assertTrue(np.all(t.project.inpainted_array == 100))
        t.canvas.redo()
        self.assertTrue(np.all(t.project.inpainted_array[65, 260] == 60))

    def test_skip_notice_remains_visible_after_modal_progress_closes(self):
        t = self.t
        manager = t.host.module_manager
        dialog = manager.progress_msgbox = mm.ImgtransProgressMessageBox(t.host)
        self.addCleanup(QToolTip.hideText)
        del t.manager._format_notice
        self.worker.finish_blktrans.connect(manager.on_finish_blktrans)
        manager.blktrans_pipeline_finished.connect(MethodType(MainWindow.on_blktrans_finished, t.host))
        self.empty = {0}
        run = SelectionRun.capture(t.host, [t.item], 2)
        with patch.object(self.worker, 'start'):
            manager._startBlktransPipeline(run)
        dialog.activateWindow()
        QTest.qWait(50)
        self.assertTrue(dialog.isVisible())
        self.worker.run()
        # Windows can still be animating the tooltip during the first 100 ms.
        QTest.qWait(350)
        self.assertFalse(dialog.isVisible())
        self.assertTrue(QToolTip.isVisible())
        self.assertIn('1', QToolTip.text())
        self.assertIn('跳过', QToolTip.text())

    def test_long_translation_restores_each_small_drawn_frame_after_text_undo(self):
        t = self.t
        t.item.setSelected(False)
        t.manager._update_selection_panels([])
        frames = [QRectF(150, 20, 60, 60), QRectF(220, 20, 90, 60), QRectF(325, 0, 60, 200)]
        items = []
        for rect in frames:
            t.manager.onEndCreateTextBlock(rect)
            items.append(t.manager.textblk_item_list[-1])
        coords = [tuple(item.blk.xyxy) for item in items]
        saved = self._box(t.item)

        def long_text(blocks, **kwargs):
            for block in blocks:
                block.translation = '假日午后，我一如往常地在街上闲逛'

        self.worker.translate_thread.module.translate_textblk_lst = long_text
        count = t.canvas.text_undo_stack.count()
        run = self._process(items[::-1])
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        fitted = [self._box(item) for item in items]
        self.assertEqual(t.canvas.text_undo_stack.count(), count + 1)
        for _ in range(2):
            t.canvas.undo()
            t.app.processEvents()
            for item, frame, xyxy in zip(items, frames, coords):
                with self.subTest(frame=frame):
                    self.assertEqual(item.toPlainText(), '')
                    self.assertEqual(item.absBoundingRect(qrect=True), frame)
                    self.assertEqual(tuple(item.blk._bounding_rect), frame.getRect())
                    self.assertEqual(tuple(item.blk.xyxy), xyxy)
            self.assertEqual(self._box(t.item), saved)
            t.canvas.redo()
            t.app.processEvents()
            self.assertEqual([self._box(item) for item in items], fitted)

    def test_move_or_rotate_without_an_undo_entry_invalidates_pending_result(self):
        t = self.t
        for operation in (lambda: t.item.moveBy(7, 1), lambda: t.item.setRotation(12)):
            run = self._process()
            operation()
            before = self._state()
            MainWindow.on_blktrans_finished(t.host, run)
            t.app.processEvents()
            self.assertEqual(t.canvas.text_undo_stack.count(), 0)
            self.assertEqual(before, self._state())
            t.manager._format_notice.assert_called_once()
            self.assertIn('未应用', t.manager._format_notice.call_args.args[0])
            t.manager._format_notice.reset_mock()

    def test_reloading_project_with_same_page_and_pixels_discards_result(self):
        t = self.t
        run = self._process()
        # Isolate load identity from the other guards, including image identity.
        other = type(t.project)(t.directory.name)
        other.set_current_img(t.project.current_img)
        other.img_array = t.project.img_array
        t.host.imgtrans_proj = other
        before = self._state()
        MainWindow.on_blktrans_finished(t.host, run)
        t.app.processEvents()
        self.assertEqual(t.canvas.text_undo_stack.count(), 0)
        self.assertEqual(before, self._state())

    def test_same_translation_does_not_consume_prior_document_history(self):
        t = self.t
        self._manual_edit()
        pair = t.manager.pairwidget_list[0]
        docs = [t.item.document(), pair.e_trans.document()]

        def current():
            return t.item.toHtml(), pair.e_trans.toPlainText(), [doc.availableUndoSteps() for doc in docs]

        before = current()
        self.worker.translate_thread.module.translate_textblk_lst = Mock()
        run = self._process(mode=-1)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(current(), before)
        t.canvas.undo()
        self.assertEqual(current(), before)
        t.canvas.redo()
        self.assertEqual(current(), before)

    def test_reentry_cannot_replace_the_run_waiting_for_its_final_signal(self):
        t = self.t
        manager = t.host.module_manager
        first = SelectionRun.capture(t.host, [t.item], 2)
        next_run = SelectionRun.capture(t.host, [t.item], 1)
        with patch.object(self.worker, 'start') as start, patch.object(manager, '_prepare_modules_then') as prepare:
            manager._startBlktransPipeline(first)
            manager.runBlktransPipeline(next_run)
            prepare.assert_not_called()
            # A delayed preparation callback must also respect the active run.
            manager._startBlktransPipeline(next_run)
            self.assertIs(manager._selected_run, first)
            start.assert_called_once()
        self.worker.requestStop()
        self.worker.run()
        manager.on_finish_blktrans(first)
        self.assertIsNone(manager._selected_run)

    def test_worker_success_undo_redo_includes_page_progress(self):
        t = self.t
        t.project.record_translation_failure('01.png', 1, 'before')
        before = self._state()
        run = self._process(threaded=True)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(self.calls, ['ocr', 'translate', 'paint'])
        self.assertEqual(t.canvas.text_undo_stack.count(), 1)
        self.assertEqual(t.manager.pairwidget_list[0].e_source.toPlainText(), 'recognized')
        self.assertEqual(t.item.toPlainText(), 'new translation')
        self.assertTrue(t.project.get_page_progress('01.png', RunStatus.FIN_TRANSLATE))
        self.assertEqual(t.project._image_info['01.png']['translation_target'], '简体中文')
        self.assertNotIn('translation_failure', t.project._image_info['01.png'])
        self.assertEqual(t.project.mask_array[50, 100], 255)
        self.assertTrue(np.all(t.project.inpainted_array[50, 100] == 42))
        after = self._state()
        t.canvas.undo()
        self.assertEqual(t.canvas.text_undo_stack.index(), 0)
        self.assertEqual(before[:-1], self._state()[:-1])
        t.canvas.redo()
        self.assertEqual(after, self._state())

    def test_first_translation_restores_drawn_box_insertion_format_on_undo(self):
        t = self.t
        t.item.setSelected(False)
        t.manager._update_selection_panels([])
        t.manager.onEndCreateTextBlock(QRectF(150, 20, 140, 130))
        item = t.manager.textblk_item_list[-1]
        self.assertFalse(item.toPlainText())
        count = t.canvas.text_undo_stack.count()
        before = self._state()
        original = item.document().firstBlock().charFormat()
        run = self._process([item])
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(item.toPlainText(), 'new translation')
        self.assertEqual(t.canvas.text_undo_stack.count(), count + 1)
        after = self._state()
        fitted = item.document().firstBlock().charFormat()
        for _ in range(2):
            t.canvas.undo()
            self.assertEqual(item.document().firstBlock().charFormat(), original)
            self.assertEqual(self._state()[:-1], before[:-1])
            t.canvas.redo()
            self.assertEqual(item.document().firstBlock().charFormat(), fitted)
            self.assertEqual(self._state(), after)

    def test_stop_before_ui_delivery_discards_success(self):
        t = self.t
        run = self._process()
        self.worker.requestStop()
        before = self._state()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(before, self._state())

    def test_page_change_discards_late_result(self):
        t = self.t
        run = self._process()
        t.project.set_current_img('02.png')
        before = self._state()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(before, self._state())

    def test_removed_item_is_not_confused_with_new_owner_of_its_index(self):
        t = self.t
        other = self._add_overlap()
        run = self._process()
        t.manager.onDeleteBlkItems(0)
        self.assertIs(t.manager.textblk_item_list[0], other)
        before = self._state()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(before, self._state())

    def test_late_reply_does_not_replace_newer_editor_contents(self):
        t = self.t
        run = self._process()
        self._manual_edit()
        edited = self._state()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(edited, self._state())

    def test_context_is_private_until_commit_and_follows_undo(self):
        t = self.t
        page = t.project.current_img
        t.project.set_llm_compact_memory_text('old memory')
        t.project.set_llm_visual_summary_text(page, 'old summary')

        class ContextTranslator:
            lang_target = '简体中文'

            def __init__(self):
                self._history_window = 'old history'
                self._pending_visual_summaries = {page: 'old pending'}

            def translate_textblk_lst(self, blocks, *, project, page_key, full_page):
                blocks[0].translation = 'translated'
                self._history_window = 'new history'
                self._pending_visual_summaries[page_key] = 'new summary'

            def on_page_translation_finished(self, project, page_key):
                project.set_llm_visual_summary_text(page_key, self._pending_visual_summaries.pop(page_key))
                project.set_llm_compact_memory_text('new memory')

        translator = ContextTranslator()
        self.worker.translate_thread.module = self.worker.translate_thread.translator = translator

        def context():
            return (translator._history_window, translator._pending_visual_summaries.get(page),
                    t.project.get_llm_visual_summary(page)['text'], t.project.get_llm_compact_memory()['text'])

        before = context()
        self.fault = 'error', 'paint'
        run = self._process()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(context(), before)
        self.assertEqual(t.canvas.text_undo_stack.count(), 0)

        self.fault = None
        run = self._process()
        self.assertEqual(context(), before)
        MainWindow.on_blktrans_finished(t.host, run)
        after = ('new history', None, 'new summary', 'new memory')
        self.assertEqual(context(), after)
        t.canvas.undo()
        self.assertEqual(context(), before)
        t.canvas.redo()
        self.assertEqual(context(), after)

    def test_retranslation_undo_preserves_unsaved_format_and_same_source(self):
        t = self.t
        self._manual_edit()
        before = t.item.toHtml()
        source = t.manager.pairwidget_list[0].e_source
        baseline = source.document().availableUndoSteps()
        count = t.canvas.text_undo_stack.count()
        run = self._process(mode=-1)
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(self.calls, ['translate'])
        self.assertEqual(t.canvas.text_undo_stack.count(), count + 1)
        self.assertEqual(t.item.toPlainText(), 'new translation')
        t.canvas.undo()
        self.assertEqual(t.item.toHtml(), before)
        self.assertEqual(t.item.blk.translation, t.item.toPlainText())
        self.assertEqual(source.document().availableUndoSteps(), baseline)
        self.assertEqual(t.item.blk.rich_text, before)
        t.canvas.redo()
        self.assertEqual(t.item.toPlainText(), 'new translation')

    def test_ocr_only_then_inpaint_only_preserve_formatted_translation(self):
        t = self.t
        self._manual_edit()
        before = t.item.toHtml()
        source = t.manager.pairwidget_list[0].e_source
        old = source.toPlainText()
        count = t.canvas.text_undo_stack.count()
        for mode, stage in [(0, 'ocr'), (3, 'paint')]:
            run = self._process(mode=mode)
            MainWindow.on_blktrans_finished(t.host, run)
            self.assertEqual(self.calls, [stage])
            self.assertEqual(t.item.toHtml(), before)
        self.assertEqual(t.canvas.text_undo_stack.count(), count + 2)
        t.canvas.undo()
        self.assertEqual(source.toPlainText(), 'recognized')
        t.canvas.undo()
        self.assertEqual(source.toPlainText(), old)
        self.assertEqual(t.item.toHtml(), before)

    def test_second_selected_block_error_discards_first_repair(self):
        t = self.t
        other = self._add_overlap()
        paint = self.worker.inpaint_thread.inpainter
        pixels = t.project.inpainted_array.copy()
        paint.inpaint = Mock(side_effect=[np.zeros_like(pixels), RuntimeError('second crop')])
        before = self._state()
        run = self._process([t.item, other])
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(paint.inpaint.call_count, 2)
        self.assertEqual(self._state(), before)

    def test_undo_does_not_overwrite_newer_chapter_notes_or_progress(self):
        t = self.t
        key = t.project.current_img
        run = self._process()
        MainWindow.on_blktrans_finished(t.host, run)
        t.project.set_llm_visual_summary_text(key, 'manual notes')
        t.project.set_llm_compact_memory_text('manual memory')
        t.project.update_page_progress(key, RunStatus.FIN_INPAINT)
        for action in [t.canvas.undo, t.canvas.redo]:
            action()
            self.assertEqual(t.project.get_llm_visual_summary(key)['text'], 'manual notes')
            self.assertEqual(t.project.get_llm_compact_memory()['text'], 'manual memory')
            self.assertTrue(t.project.get_page_progress(key, RunStatus.FIN_INPAINT))

    def test_progress_modal_survives_intermediate_steps_and_escape_until_final_notification(self):
        from qtpy.QtCore import Qt
        t, thread = self.t, self.worker
        manager = t.host.module_manager
        dialog = manager.progress_msgbox = mm.ImgtransProgressMessageBox(t.host)
        dialog.stop_clicked.connect(manager.stopImgtransPipeline)
        thread.finish_blktrans_stage.connect(manager.on_finish_blktrans_stage)
        thread.finish_blktrans.connect(manager.on_finish_blktrans)
        delivered = QSignalSpy(manager.blktrans_pipeline_finished)
        before = self._state()
        for stop in (True, False):
            run = SelectionRun.capture(t.host, [t.item], 2)
            with patch.object(thread, 'start'):
                manager._startBlktransPipeline(run)
            self.assertTrue(dialog.isVisible() and dialog.isModal())
            for stage in ('ocr', 'translate', 'inpaint'):
                thread.finish_blktrans_stage.emit(stage, 100)
                self.assertTrue(dialog.isVisible())
                self.assertIs(manager._selected_run, run)
            if stop:
                QTest.keyClick(dialog, Qt.Key.Key_Escape)
                self.assertTrue(dialog.isVisible())
                self.assertTrue(thread.isStopRequested())
            thread.run()
            self.assertIs(delivered[len(delivered) - 1][0], run)
            self.assertIsNone(manager._selected_run)
            self.assertFalse(dialog.isVisible())
            self.assertEqual(run.successful, not stop)
            MainWindow.on_blktrans_finished(t.host, run)
            if stop:
                self.assertEqual(self._state(), before)
        self.assertEqual(len(delivered), 2)
        self.assertEqual(t.canvas.text_undo_stack.count(), 1)

    def test_selection_uses_unsaved_source_and_does_not_mark_other_pending_text_complete(self):
        t = self.t
        self._add_overlap()
        source = t.manager.pairwidget_list[0].e_source
        source.setPlainText('new source from editor')
        t.manager.textblk_item_list[1].setPlainText('')
        run = self._process(mode=-1)
        self.assertEqual(run.blocks[0].get_text(), source.toPlainText())
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(t.item.blk.get_text(), 'new source from editor')
        self.assertFalse(t.project.get_page_progress('01.png', RunStatus.FIN_TRANSLATE))
        self.assertEqual(t.item.toPlainText(), 'new translation')

    def test_empty_translation_and_final_context_failure_discard_all(self):
        t = self.t
        translator = self.worker.translate_thread.module
        before = self._state()

        def blank(blocks, **kwargs):
            blocks[0].translation = '   '

        with patch.object(translator, 'translate_textblk_lst', side_effect=blank):
            run = self._process()
            MainWindow.on_blktrans_finished(t.host, run)
            self.assertNotIn('paint', self.calls)
            self.assertEqual(self._state(), before)
        translator.on_page_translation_finished.side_effect = RuntimeError('commit failed')
        run = self._process()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertIn('paint', self.calls)
        self.assertEqual(self._state(), before)

    def test_failed_run_does_not_drop_an_existing_redo_branch(self):
        t = self.t
        run = self._process(mode=1)
        MainWindow.on_blktrans_finished(t.host, run)
        t.canvas.undo()
        before = self._state()
        self.fault = 'error', 'translate'
        run = self._process()
        MainWindow.on_blktrans_finished(t.host, run)
        self.assertEqual(self._state(), before)
        self.assertTrue(t.canvas.text_undo_stack.canRedo())
        t.canvas.redo()
        self.assertEqual(t.item.toPlainText(), 'new translation')


class DrawnCase(unittest.TestCase):
    """A real editor with synthetic source lettering and a two-pass detector."""

    @classmethod
    def setUpClass(cls) -> None:
        SelectedRunTests.setUpClass()

    def setUp(self) -> None:
        self.case = SelectedRunTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.t = self.case.t
        self.detector, self.source, self.mask = self.case._detector()
