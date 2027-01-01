import os
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from typing import Callable
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtTest import QSignalSpy, QTest
from qtpy.QtWidgets import QApplication, QWidget

from ballontranslator.ui.configpanel import ConfigPanel
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.drawing_commands import InpaintUndoCommand
from ballontranslator.ui.drawingpanel import DrawingPanel
from ballontranslator.ui.custom_widget import ImgtransProgressMessageBox
from ballontranslator.ui import module_manager as M
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class ControlledInpainter:
    # An inpainter whose drawing requests stay on the worker thread, which these
    # tests cover; the LaMa ones go to the helper process (test_inpaint_helper.py).
    name = 'opencv-tela'

    def __init__(self, **params) -> None:
        self.loaded = False
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.fail = False

    def all_model_loaded(self) -> bool:
        return self.loaded

    def load_model(self) -> None:
        self.loaded = True

    def unload_model(self, **kwargs) -> None:
        self.loaded = False

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        self.started.set()
        if not self.release.wait(3):
            raise TimeoutError('Test did not release inference.')
        if self.fail:
            self.fail = False
            raise ValueError('inference failed')
        return img + 1


class OtherInpainter(ControlledInpainter):
    name = 'test-second-inpainter'

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return img + 5


@unittest.skipIf(importlib.util.find_spec('torch') is None, 'torch is not installed')
class LamaLargeLoadTests(unittest.TestCase):
    def test_large_inpainter_passes_no_position_tensors_to_generator(self) -> None:
        from ballontranslator.modules.inpaint import lama
        from ballontranslator.modules.inpaint.inpaint_default import LamaLarge

        image = np.full((21, 31, 3), 41, dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[5:9, 7:14] = 255
        with (
            patch.object(LamaLarge, 'params', copy.deepcopy(LamaLarge.params)),
            patch.object(lama, 'FFCResNetGenerator') as generator,
            patch.object(lama.torch, 'load', return_value={'gen_state_dict': {}}),
        ):
            worker = LamaLarge(device='cpu')
            worker.load_model()
            generator.return_value.side_effect = lambda rgb, *_: lama.torch.ones_like(rgb)
            with patch.object(worker.model, 'load_masked_position_encoding',
                              wraps=worker.model.load_masked_position_encoding) as encode:
                pixels = worker._inpaint(image, mask)
            pos, direction = generator.return_value.call_args.args[2:]
            encode.assert_not_called()
            self.assertIsNone(pos)
            self.assertIsNone(direction)
            np.testing.assert_array_equal(pixels[mask == 0], image[mask == 0])
            np.testing.assert_array_equal(pixels[mask != 0], 255)

    def test_cuda_precision_fallback_leaves_oom_recovery_to_the_shared_retry(self) -> None:
        from ballontranslator.modules.inpaint import base, inpaint_default as impl
        image = np.full((5, 7, 3), 90, np.uint8)
        mask = np.full(image.shape[:2], 255, np.uint8)
        # Keep real RGB/mask tensors on CPU and simulate just the precision and device calls.
        rgb = impl.torch.ones((1, 3, 5, 7))
        inputs = (rgb, impl.torch.ones((1, 1, 5, 7)), None, None, image, (mask > 0)[..., None], 0, 0)
        oom = impl.torch.cuda.OutOfMemoryError
        cases = [('fp32', [oom(), oom()], 0), ('bf16', [oom(), oom()], 2),
                 ('bf16', [RuntimeError('bfloat16 not implemented')], 1)]
        for precision, errors, casts in cases:
            with (
                self.subTest(precision=precision, error=type(errors[0])),
                patch.object(impl.LamaLarge, 'params', copy.deepcopy(impl.LamaLarge.params)),
                patch.object(impl.LamaLarge, 'inpaint_preprocess', return_value=inputs),
                patch.object(impl.torch, 'autocast') as autocast, patch.object(base, 'soft_empty_cache') as clear,
            ):
                worker = impl.LamaLarge(device='cuda', precision=precision)
                worker.model = Mock(side_effect=[*errors, rgb])
                output = worker.memory_safe_inpaint(image, mask)
                np.testing.assert_array_equal(output, 255)
                moves = [call.args[0] for call in worker.model.to.call_args_list]
                self.assertEqual(moves, ['cpu', 'cuda'] if isinstance(errors[0], oom) else [])
                self.assertEqual(clear.call_count, int(isinstance(errors[0], oom)))
                self.assertEqual(worker.model.call_count, len(errors) + 1)
                self.assertEqual(autocast.call_count, casts)
                self.assertEqual((worker.device, worker.precision), ('cuda', precision))

    def test_failed_gpu_reload_between_boxes_can_be_retried(self) -> None:
        from ballontranslator.modules.inpaint import base, lama
        from ballontranslator.modules.inpaint.inpaint_default import LamaLarge
        from ballontranslator.utils.textblock import TextBlock

        oom = lama.torch.cuda.OutOfMemoryError
        reload_error = oom('second box could not load on the GPU')
        gpu_moves = iter([None, oom('first box could not return to the GPU'), reload_error, None])
        inference_devices = []

        def move_generator(device: str) -> None:
            if device == 'cuda':
                error = next(gpu_moves)
                if error is not None:
                    raise error

        def infer(img: np.ndarray, mask: np.ndarray, blocks: list[TextBlock] | None) -> np.ndarray:
            inference_devices.append(inpainter.device)
            if len(inference_devices) <= 2:
                raise oom('first box inference')
            return np.full_like(img, 100)

        image = np.zeros((40, 80, 3), np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[10:20, 5:15] = mask[10:20, 50:60] = 255
        boxes = [TextBlock(xyxy=[5, 10, 15, 20]), TextBlock(xyxy=[50, 10, 60, 20])]
        with (
            patch.object(LamaLarge, 'params', copy.deepcopy(LamaLarge.params)),
            patch.object(lama, 'FFCResNetGenerator') as generator,
            patch.object(lama.torch, 'load', return_value={'gen_state_dict': {}}),
            patch.object(LamaLarge, '_inpaint', side_effect=infer),
            patch.object(base, 'soft_empty_cache'), patch('ballontranslator.modules.base.soft_empty_cache'),
            patch.object(pcfg.module, 'filter_mask_by_bboxes', False),
            patch.object(pcfg.module, 'check_need_inpaint', False),
        ):
            inpainter = LamaLarge(device='cuda', precision='bf16')
            generator.return_value.to.side_effect = move_generator
            with self.assertRaises(oom) as caught:
                inpainter.inpaint(image, mask, boxes)
            self.assertIs(caught.exception, reload_error)
            self.assertEqual(inference_devices, ['cuda', 'cuda', 'cpu'])
            self.assertFalse(inpainter.all_model_loaded())
            result = inpainter.inpaint(image, mask, boxes)
            self.assertEqual(generator.call_count, 3)

        self.assertTrue(inpainter.all_model_loaded())
        self.assertEqual((inpainter.device, inpainter.precision), ('cuda', 'bf16'))
        self.assertEqual(inference_devices[3:], ['cuda', 'cuda'])
        np.testing.assert_array_equal(result[mask > 0], 100)
        np.testing.assert_array_equal(result[mask == 0], 0)


class CanvasInpaintLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.old_config = pcfg.module.copy()
        self.old_draw_config = pcfg.drawpanel.copy()
        pcfg.module.inpainter = ControlledInpainter.name
        pcfg.drawpanel.inpainter = ControlledInpainter.name
        self.project = ProjImgTrans()
        self.project.inpainted_array = np.full((8, 8, 3), 10, np.uint8)
        self.window = QWidget()
        self.config = ConfigPanel(self.window)
        self.progress = ImgtransProgressMessageBox(self.window)
        self.manager = M.ModuleManager(self.project)
        self.manager.setupThread(self.config, self.progress, self.window)
        self.model = ControlledInpainter()
        self.model.load_model()
        self.manager.inpaint_thread.module = self.model
        self.completed = QSignalSpy(self.manager.canvas_inpaint_finished)
        self.failed = QSignalSpy(self.manager.canvas_inpaint_failed)

    def tearDown(self) -> None:
        self.model.release.set()
        self.manager.inpaint_thread.wait(3000)
        self.manager.imgtrans_thread.wait(3000)
        self.app.processEvents()
        self.manager.deleteLater()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        pcfg.module.merge(self.old_config)
        pcfg.drawpanel.merge(self.old_draw_config)

    def request(self) -> dict:
        return {
            'img': self.project.inpainted_array,
            'mask': np.full((8, 8), 255, np.uint8),
            'inpaint_rect': [0, 0, 8, 8],
        }

    def wait_until(self, predicate: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 3
        while not predicate():
            self.assertLess(time.monotonic(), deadline, 'Worker did not finish.')
            QTest.qWait(5)

    def test_preparation_signal_before_thread_exit_does_not_lose_click(self) -> None:
        thread = self.manager.inpaint_thread
        thread.module = None
        prepared = threading.Event()
        release = threading.Event()
        set_module = thread._set_module

        def prepare_then_hold(name: str) -> None:
            set_module(name)
            prepared.set()
            release.wait(3)

        with (
            patch.object(thread, '_prepare_module_class', return_value=ControlledInpainter),
            patch.object(thread, '_set_module', prepare_then_hold),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
        ):
            try:
                self.manager.canvas_inpaint(self.request())
                self.wait_until(prepared.is_set)
                QTest.qWait(30)
                self.assertFalse(self.completed)
            finally:
                release.set()
            self.wait_until(lambda: len(self.completed) == 1)
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 11)

    def test_page_change_discards_old_result_and_runs_new_page(self) -> None:
        self.model.release.clear()
        with self.assertLogs(M.LOGGER, level='INFO') as logs:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(self.model.started.is_set)
            self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
            self.manager.handle_page_changed()
            self.manager.canvas_inpaint(self.request())
            self.model.release.set()
            self.wait_until(lambda: len(self.completed) == 1)
            self.wait_until(lambda: not self.manager.inpaint_thread.isRunning())
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 21)
        np.testing.assert_array_equal(self.project.inpainted_array, 20)
        self.assertFalse(self.failed)
        self.assertTrue(any('cancellation requested: page changed' in line for line in logs.output))
        self.assertTrue(any('result discarded: page changed' in line for line in logs.output))

    def test_failure_on_old_page_does_not_cancel_new_request(self) -> None:
        self.model.release.clear()
        self.model.fail = True
        with patch.object(M, 'create_error_dialog') as dialog, self.assertLogs(M.LOGGER, level='DEBUG') as logs:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(self.model.started.is_set)
            self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
            self.manager.handle_page_changed()
            self.manager.canvas_inpaint(self.request())
            self.model.release.set()
            self.wait_until(lambda: len(self.completed) == 1)
            self.wait_until(lambda: not self.manager.inpaint_thread.isRunning())
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 21)
        self.assertFalse(self.failed)
        dialog.assert_called_once()
        failures = [record for record in logs.records if 'Draw inpaint failed:' in record.getMessage()]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].levelname, 'DEBUG')
        self.assertIn('elapsed=', failures[0].getMessage())

    def test_preparation_failure_notifies_canvas_and_allows_retry(self) -> None:
        thread = self.manager.inpaint_thread
        thread.module = None
        with (
            patch.object(thread, '_prepare_module_class', side_effect=ValueError('prepare failed')),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            patch.object(M, 'create_error_dialog'),
        ):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.failed) == 1)
        self.wait_until(lambda: not thread.isRunning())
        thread.module = self.model
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 11)

    def test_invalid_new_submission_leaves_all_accepted_worker_strokes_in_order(self) -> None:
        self.model.release.clear()
        failures = QSignalSpy(self.manager.canvas_inpaint_request_failed)
        try:
            for key in ('A', 'B', 'C'):
                self.manager.canvas_inpaint({**self.request(), 'img_key': key})
            self.wait_until(self.model.started.is_set)
            with patch.object(self.manager, 'inference_blocked', return_value=True):
                self.manager.canvas_inpaint({**self.request(), 'img_key': 'invalid'})
        finally:
            self.model.release.set()
        self.wait_until(lambda: len(self.completed) == 3)
        self.assertEqual([event[0]['img_key'] for event in self.completed], ['A', 'B', 'C'])
        self.assertEqual(list(failures), [['invalid']])

    def test_queued_draw_snapshot_survives_selection_and_mask_edits(self) -> None:
        self.model.release.clear()
        self.manager.canvas_inpaint(self.request())
        self.wait_until(self.model.started.is_set)
        pcfg.drawpanel.inpainter = OtherInpainter.name
        with (
            patch.object(self.manager.inpaint_thread, '_prepare_module_class',
                         side_effect=lambda name: OtherInpainter if name == OtherInpainter.name else ControlledInpainter),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            self.assertLogs(M.LOGGER, level='INFO') as logs,
        ):
            queued_request = self.request()
            queued_request['use_mask'] = False
            queued_request['mask'][:4] = 0
            self.manager.canvas_inpaint(queued_request)
            queued_request['use_mask'] = True
            pcfg.drawpanel.inpainter = ControlledInpainter.name
            self.model.release.set()
            self.wait_until(lambda: len(self.completed) == 2)
            self.assertEqual(pcfg.module.inpainter, ControlledInpainter.name)
            np.testing.assert_array_equal(self.completed[1][0]['inpainted'], 15)
            np.testing.assert_array_equal(self.completed[1][0]['mask'], 255)
            np.testing.assert_array_equal(queued_request['mask'][:4], 0)
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 3)
            self.wait_until(lambda: not self.manager.inpaint_thread.isRunning())
            np.testing.assert_array_equal(self.completed[2][0]['inpainted'], 11)
        log_text = '\n'.join(logs.output)
        for event in ('submitted', 'started', 'completed'):
            self.assertIn('Draw inpaint ' + event, log_text)

    def test_full_rectangle_mask_reaches_native_module(self) -> None:
        request = self.request()
        request['mask'][:4] = 0
        request['use_mask'] = False
        with patch.object(self.model, 'inpaint', wraps=self.model.inpaint) as inpaint:
            self.manager.canvas_inpaint(request)
            self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(inpaint.call_args.kwargs, {})
        np.testing.assert_array_equal(inpaint.call_args.args[1], 255)
        np.testing.assert_array_equal(self.completed[0][0]['mask'], 255)
        np.testing.assert_array_equal(request['mask'][:4], 0)

    def test_run_waits_for_canvas_before_preparing_its_own_inpainter(self) -> None:
        self.project.pages = {'page.png': []}
        pcfg.module.enable_detect = pcfg.module.enable_ocr = pcfg.module.enable_translate = False
        pcfg.module.enable_inpaint = True
        pcfg.module.inpainter = OtherInpainter.name
        self.model.release.clear()
        self.manager.canvas_inpaint(self.request())
        self.wait_until(self.model.started.is_set)
        with (
            patch.object(self.manager.inpaint_thread, '_prepare_module_class', return_value=OtherInpainter) as prepare,
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            patch.object(self.manager, '_startImgtransPipeline') as start_run,
        ):
            self.manager.runImgtransPipeline()
            QTest.qWait(20)
            prepare.assert_not_called()
            start_run.assert_not_called()
            self.model.release.set()
            self.wait_until(lambda: start_run.call_count == 1)
            self.assertFalse(self.manager.inpaint_thread.isRunning())
            self.assertEqual(self.manager.inpainter.name, OtherInpainter.name)
        self.assertEqual(pcfg.drawpanel.inpainter, ControlledInpainter.name)
        self.assertEqual(pcfg.module.inpainter, OtherInpainter.name)

    def test_run_waiting_for_a_stuck_canvas_inpaint_continues_after_the_timeout(self) -> None:
        self.project.pages = {'page.png': []}
        pcfg.module.enable_detect = pcfg.module.enable_ocr = pcfg.module.enable_translate = False
        pcfg.module.enable_inpaint = True
        self.model.release.clear()
        timed_out = QSignalSpy(self.manager.canvas_inpaint_timed_out)
        with (
            patch.object(M, 'canvas_inpaint_timeout_seconds', return_value=0.2),
            patch.object(M.InpaintThread, '_prepare_module_class', return_value=ControlledInpainter),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            patch.object(self.manager, '_startImgtransPipeline') as start_run,
        ):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(self.model.started.is_set)
            self.manager.runImgtransPipeline()
            start_run.assert_not_called()
            self.wait_until(lambda: len(timed_out) == 1)
            # The run no longer waits for the given-up worker: it prepares the fresh one.
            self.wait_until(lambda: start_run.call_count == 1)
            self.assertTrue(self.manager.inpaint_thread.module.loaded)
            self.model.release.set()
            self.wait_until(lambda: not self.manager._abandoned_inpaint_threads)

    def test_draw_waits_for_run_before_swapping_the_shared_inpainter(self) -> None:
        pcfg.drawpanel.inpainter = OtherInpainter.name
        self.model.release.clear()
        run_results = []
        self.manager.imgtrans_thread.job = lambda: run_results.append(
            self.manager.imgtrans_thread.inpainter.inpaint(self.project.inpainted_array, self.request()['mask'])
        )
        self.manager.imgtrans_thread.start()
        self.wait_until(self.model.started.is_set)
        with (
            patch.object(self.manager.inpaint_thread, '_prepare_module_class', return_value=OtherInpainter) as prepare,
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
        ):
            self.manager.canvas_inpaint(self.request())
            QTest.qWait(20)
            prepare.assert_not_called()
            self.assertFalse(self.completed)
            self.model.release.set()
            self.wait_until(lambda: len(self.completed) == 1)
        np.testing.assert_array_equal(run_results[0], 11)
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 15)
        self.assertEqual(pcfg.module.inpainter, ControlledInpainter.name)

    def test_run_waits_even_when_canvas_module_is_already_loaded(self) -> None:
        self.project.pages = {'page.png': []}
        pcfg.module.enable_detect = pcfg.module.enable_ocr = pcfg.module.enable_translate = False
        pcfg.module.enable_inpaint = True
        self.model.release.clear()
        self.manager.canvas_inpaint(self.request())
        self.wait_until(self.model.started.is_set)
        with patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]), \
                patch.object(self.manager, '_startImgtransPipeline') as start_run:
            self.manager.runImgtransPipeline()
            QTest.qWait(20)
            start_run.assert_not_called()
            self.model.release.set()
            self.wait_until(lambda: start_run.call_count == 1)
        self.assertFalse(self.manager.inpaint_thread.isRunning())
        self.assertIs(self.manager.inpainter, self.model)

    def test_page_change_discards_draw_queued_behind_run(self) -> None:
        self.model.release.clear()
        self.manager.imgtrans_thread.job = lambda: self.model.inpaint(
            self.project.inpainted_array, self.request()['mask']
        )
        self.manager.imgtrans_thread.start()
        self.wait_until(self.model.started.is_set)
        self.manager.canvas_inpaint(self.request())
        self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
        self.manager.handle_page_changed()
        self.assertFalse(self.manager.imgtrans_thread.isStopRequested())
        self.model.release.set()
        self.wait_until(lambda: not self.manager.imgtrans_thread.isRunning())
        self.app.processEvents()
        self.assertFalse(self.completed)
        self.assertFalse(self.manager._canvas_inpaint_queue)

    def test_same_page_reload_discards_queued_draw_before_module_preparation(self) -> None:
        self.model.release.clear()
        self.manager.imgtrans_thread.job = lambda: self.model.inpaint(
            self.project.inpainted_array, self.request()['mask']
        )
        self.manager.imgtrans_thread.start()
        self.wait_until(self.model.started.is_set)
        self.manager.canvas_inpaint(self.request())
        # The current-page RUN completion reloads arrays without a page-change signal.
        self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
        with patch.object(self.manager, '_prepare_modules_then', side_effect=AssertionError('Stale request prepared')):
            self.model.release.set()
            self.wait_until(lambda: len(self.failed) == 1)
        self.assertFalse(self.completed)
        self.assertFalse(self.manager._canvas_inpaint_queue)
        np.testing.assert_array_equal(self.project.inpainted_array, 20)

    def test_source_edit_during_module_preparation_discards_queued_draw(self) -> None:
        thread = self.manager.inpaint_thread
        thread.module = None
        prepared = threading.Event()
        release = threading.Event()
        set_module = thread._set_module

        def prepare_then_hold(name: str) -> None:
            set_module(name)
            prepared.set()
            release.wait(3)

        with (
            patch.object(thread, '_prepare_module_class', return_value=ControlledInpainter),
            patch.object(thread, '_set_module', prepare_then_hold),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
        ):
            try:
                self.manager.canvas_inpaint(self.request())
                self.wait_until(prepared.is_set)
                self.project.inpainted_array[2:4, 2:4] = 20
            finally:
                release.set()
            self.wait_until(lambda: len(self.failed) == 1)
        self.assertFalse(self.completed)
        self.assertFalse(thread.module.started.is_set())

    def test_stuck_inpaint_is_given_up_and_the_next_one_runs_on_a_fresh_worker(self) -> None:
        self.model.release.clear()
        stuck = self.manager.inpaint_thread
        busy = QSignalSpy(self.manager.canvas_inpaint_busy)
        timed_out = QSignalSpy(self.manager.canvas_inpaint_timed_out)
        with (
            patch.object(M.InpaintThread, '_prepare_module_class', return_value=ControlledInpainter),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            self.assertLogs(M.LOGGER, level='INFO') as logs,
        ):
            self.manager.canvas_inpaint(self.request())
            # Run the stroke's time limit out once the worker is inside inference;
            # a limit of zero could fire before the worker thread had even started.
            self.wait_until(self.model.started.is_set)
            self.manager.canvas_inpaint_timer.start(0)
            self.wait_until(lambda: len(timed_out) == 1)
            # The brush is handed back while the old worker is still inside inference.
            self.assertEqual(len(self.failed), 1)
            self.assertTrue(stuck.isRunning())
            self.assertIsNot(self.manager.inpaint_thread, stuck)
            self.assertIs(self.manager.imgtrans_thread.inpaint_thread, self.manager.inpaint_thread)
            # No device-wide CUDA wait may run while the stuck worker can be on the GPU.
            self.assertTrue(M.ABANDONED_GPU_WORK.is_set())
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
            np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 11)
            # The old worker's late answer changes nothing and its model is released.
            self.model.release.set()
            self.wait_until(lambda: not self.manager._abandoned_inpaint_threads)
            QTest.qWait(20)
        self.assertEqual(len(self.completed), 1)
        self.assertFalse(self.model.loaded)
        self.assertFalse(M.ABANDONED_GPU_WORK.is_set())
        self.assertEqual([args[0] for args in busy], [True, False, True, False])
        report = next(line for line in logs.output if 'timed out' in line)
        # The report names the step and shows the stuck worker's stack first.
        self.assertIn("at step 'inpainting'", report)
        stuck_stack = report.split('--- stuck worker', 1)[1].split('\n---', 1)[0]
        self.assertIn('self.release.wait(3)', stuck_stack)

    def test_stuck_model_load_is_given_up_and_frees_the_window(self) -> None:
        stuck = self.manager.inpaint_thread
        stuck.module = None
        hold = threading.Event()
        loads = []

        class StuckFirstLoad(ControlledInpainter):
            def load_model(model) -> None:
                loads.append(model)
                if len(loads) == 1 and not hold.wait(3):
                    raise TimeoutError('Test did not release the model load.')
                model.loaded = True

        timed_out = QSignalSpy(self.manager.canvas_inpaint_load_timed_out)
        with (
            patch.object(M.InpaintThread, '_prepare_module_class', return_value=StuckFirstLoad),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            self.assertLogs(M.LOGGER, level='INFO') as logs,
        ):
            with patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 0.2):
                self.manager.canvas_inpaint(self.request())
                self.wait_until(lambda: len(timed_out) == 1)
            # The stroke fails and nothing still counts as "preparing": the modal
            # dialog is gone and the window may be saved and closed.
            self.assertEqual(len(self.failed), 1)
            self.assertTrue(stuck.isRunning())
            self.assertIsNot(self.manager.inpaint_thread, stuck)
            self.assertFalse(self.manager._module_preparation_running())
            self.assertFalse(self.manager.prepare_msgbox.isVisible())
            self.assertIsNone(self.manager._preparing_thread)
            self.assertIsNone(self.manager._pending_prepare_success)
            self.assertTrue(M.ABANDONED_GPU_WORK.is_set())
            # While that load is stuck, the next stroke is refused at once instead
            # of starting a second load that would wait behind the first.
            blocked = QSignalSpy(self.manager.model_load_blocked)
            self.manager.canvas_inpaint(self.request())
            self.assertEqual((len(self.failed), len(blocked), len(loads)), (2, 1, 1))
            self.assertFalse(self.manager._module_preparation_running())
            # A load that returns after all does not keep its model, and the next
            # stroke loads the model again on the fresh worker.
            hold.set()
            self.wait_until(lambda: not self.manager._abandoned_inpaint_threads)
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
            self.assertIs(self.manager.inpaint_thread.module, loads[1])
            self.assertEqual(len(blocked), 1)
        self.assertFalse(loads[0].loaded)
        self.assertIsNone(stuck.module)
        self.assertFalse(M.ABANDONED_GPU_WORK.is_set())
        report = next(line for line in logs.output if 'was not ready' in line)
        self.assertIn("at step 'preparing: loading_model'", report)
        stuck_stack = report.split('--- stuck worker', 1)[1].split('\n---', 1)[0]
        self.assertIn('hold.wait(3)', stuck_stack)

    def test_run_and_module_preparation_are_refused_behind_a_stuck_model_load(self) -> None:
        self.manager.inpaint_thread.module = None
        hold = threading.Event()
        loads = []

        class StuckLoad(ControlledInpainter):
            def load_model(model) -> None:
                loads.append(model)
                if not hold.wait(3):
                    raise TimeoutError('Test did not release the model load.')
                model.loaded = True

        self.project.pages = {'page.png': []}
        pcfg.module.enable_detect = pcfg.module.enable_ocr = pcfg.module.enable_translate = False
        pcfg.module.enable_inpaint = True
        timed_out = QSignalSpy(self.manager.canvas_inpaint_load_timed_out)
        blocked = QSignalSpy(self.manager.model_load_blocked)
        run_ended = QSignalSpy(self.manager.imgtrans_pipeline_finished)
        with (
            patch.object(M.InpaintThread, '_prepare_module_class', return_value=StuckLoad),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            patch.object(self.manager, '_startImgtransPipeline') as start_run,
            patch.object(M, 'create_info_dialog') as info,
        ):
            try:
                with patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 0.2):
                    self.manager.canvas_inpaint(self.request())
                    self.wait_until(lambda: len(timed_out) == 1)
                # RUN in the plain editor: refused, nothing to reset.
                self.manager.runImgtransPipeline()
                self.assertEqual((len(blocked), len(run_ended)), (1, 0))
                # A page run of the portable workspace: its end is reported so the page UI resets.
                self.manager.imgtrans_thread.portable_chapter_run = True
                self.manager.runImgtransPipeline()
                self.assertEqual((len(blocked), len(run_ended)), (2, 1))
                self.manager.imgtrans_thread.portable_chapter_run = False
                # Preparing the selected modules ahead of time.
                self.manager.prepareSelectedModules()
                self.assertEqual(len(blocked), 3)
                # Callers that change the project first (F5 clears page progress) ask before they do.
                self.assertTrue(self.manager.model_load_refused())
                self.assertEqual(len(blocked), 4)
                QTest.qWait(30)
                # Nothing was started, so the window can still be saved and closed.
                start_run.assert_not_called()
                info.assert_not_called()
                self.assertEqual(len(loads), 1)
                self.assertFalse(self.manager._module_preparation_running())
                self.assertFalse(self.manager.prepare_msgbox.isVisible())
                self.assertIsNone(self.manager._pending_prepare_success)
                # Only loading is refused: a stroke whose model is ready still runs.
                self.manager.inpaint_thread.module = self.model
                self.manager.canvas_inpaint(self.request())
                self.wait_until(lambda: len(self.completed) == 1)
                self.assertEqual(len(blocked), 4)
            finally:
                hold.set()
            # The stuck load returned after all: nothing is refused any more.
            self.wait_until(lambda: not self.manager._abandoned_inpaint_threads)
            self.assertFalse(self.manager.model_load_refused())
            self.assertEqual(len(blocked), 4)

    def test_model_load_that_finishes_in_time_is_not_given_up_later(self) -> None:
        worker = self.manager.inpaint_thread
        worker.module = None
        load_timed_out = QSignalSpy(self.manager.canvas_inpaint_load_timed_out)
        with (
            patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 0.2),
            patch.object(M.InpaintThread, '_prepare_module_class', return_value=ControlledInpainter),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
        ):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
            # The next stroke is still running when the first one's load limit runs out.
            model = worker.module
            model.started.clear()
            model.release.clear()
            try:
                self.manager.canvas_inpaint(self.request())
                self.wait_until(model.started.is_set)
                QTest.qWait(400)
                self.assertEqual(len(load_timed_out), 0)
                self.assertIs(self.manager.inpaint_thread, worker)
            finally:
                model.release.set()
            self.wait_until(lambda: len(self.completed) == 2)
        self.assertEqual(len(self.failed), 0)

    def test_load_runs_finished_notice_does_not_end_the_strokes_timeout(self) -> None:
        thread = self.manager.inpaint_thread
        thread.module = None
        hold = threading.Event()
        handled = threading.Event()
        set_module = thread._set_module
        prepare_finished = self.manager.on_module_prepare_finished

        class HeldInference(ControlledInpainter):
            def inpaint(model, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
                model.started.set()
                hold.wait(3)
                return img + 1

        def set_module_then_wait(name: str) -> None:
            set_module(name)
            # Leave run() only once the window thread has handled finish_set_module.
            handled.wait(3)

        def prepare_finished_then_worker_exits(worker: M.ModuleThread) -> None:
            prepare_finished(worker)
            handled.set()
            # The load run ends here: its finished notification is queued behind
            # the continuation that starts the stroke on the same thread.
            worker.wait(3000)

        busy = QSignalSpy(self.manager.canvas_inpaint_busy)
        with (
            patch.object(thread, '_prepare_module_class', return_value=HeldInference),
            patch.object(thread, '_set_module', set_module_then_wait),
            patch.object(self.manager, 'on_module_prepare_finished', prepare_finished_then_worker_exits),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
        ):
            try:
                self.manager.canvas_inpaint(self.request())
                self.wait_until(lambda: thread.module is not None and thread.module.started.is_set())
                QTest.qWait(50)
                # The stroke is still on the worker, so its timeout must still be armed.
                self.assertTrue(thread.isRunning())
                self.assertTrue(self.manager.canvas_inpaint_timer.isActive())
                self.assertEqual([args[0] for args in busy], [True])
            finally:
                hold.set()
            self.wait_until(lambda: len(self.completed) == 1)
            self.wait_until(lambda: not thread.isRunning())
            QTest.qWait(20)
        self.assertFalse(self.manager.canvas_inpaint_timer.isActive())
        self.assertEqual([args[0] for args in busy], [True, False])

    def test_model_load_outside_a_stroke_is_not_timed(self) -> None:
        thread = self.manager.inpaint_thread
        thread.module = None
        hold = threading.Event()
        loading = threading.Event()

        class HeldLoad(ControlledInpainter):
            def load_model(model) -> None:
                loading.set()
                hold.wait(3)
                model.loaded = True

        with (
            patch.object(thread, '_prepare_module_class', return_value=HeldLoad),
            patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 0.05),
        ):
            try:
                self.manager.setInpainter(ControlledInpainter.name)
                self.wait_until(loading.is_set)
                QTest.qWait(120)
                self.assertFalse(self.manager.canvas_load_timer.isActive())
                self.assertIs(self.manager.inpaint_thread, thread)
            finally:
                hold.set()
            self.wait_until(lambda: not thread.isRunning())
        self.assertTrue(thread.module.loaded)

    def test_worker_returning_during_the_timeout_report_is_still_released(self) -> None:
        self.model.release.clear()
        stuck = self.manager.inpaint_thread
        timed_out = QSignalSpy(self.manager.canvas_inpaint_timed_out)

        def report_while_the_worker_returns(ident: int) -> str:
            # Its finished signal is queued for slots the handler disconnects next.
            self.model.release.set()
            stuck.wait(3000)
            return ''

        with (
            patch.object(M, 'canvas_inpaint_timeout_seconds', return_value=0),
            patch.object(M, 'thread_stacks', report_while_the_worker_returns),
        ):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(timed_out) == 1)
        QTest.qWait(20)
        self.assertEqual(self.manager._abandoned_inpaint_threads, [])
        self.assertFalse(M.ABANDONED_GPU_WORK.is_set())
        self.assertFalse(self.model.loaded)
        # The stroke was reported as timed out, so its late result is not applied.
        self.assertFalse(self.completed)
        self.assertEqual(len(self.failed), 1)

    def test_returning_worker_leaves_the_gpu_cache_while_another_job_runs(self) -> None:
        self.model.release.clear()
        created = []

        class HeldInpainter(ControlledInpainter):
            def __init__(model, **params) -> None:
                super().__init__(**params)
                model.release.clear()
                created.append(model)

        timed_out = QSignalSpy(self.manager.canvas_inpaint_timed_out)
        with (
            patch.object(M, 'canvas_inpaint_timeout_seconds', side_effect=[0, 30]),
            patch.object(M.InpaintThread, '_prepare_module_class', return_value=HeldInpainter),
            patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
            patch.object(M, 'soft_empty_cache') as empty_cache,
        ):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(timed_out) == 1)
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: bool(created) and created[0].started.is_set())
            # The old worker returns while the new stroke is on the GPU: its model
            # goes, but emptying the cache would wait for that stroke.
            self.model.release.set()
            self.wait_until(lambda: not self.manager._abandoned_inpaint_threads)
            self.assertFalse(self.model.loaded)
            empty_cache.assert_not_called()
            created[0].release.set()
            self.wait_until(lambda: len(self.completed) == 1)
            self.manager.inpaint_thread.wait(3000)
            # The next unload hands the memory back even though it frees no model itself.
            created[0].loaded = False
            self.manager.unload_all_models()
            empty_cache.assert_called_once_with()
            self.manager.unload_all_models()
            empty_cache.assert_called_once_with()

    def test_unload_waits_for_the_running_inpaint(self) -> None:
        self.model.release.clear()
        self.manager.canvas_inpaint(self.request())
        self.wait_until(self.model.started.is_set)
        # A chapter start or page step asks to unload mid-stroke; the model stays.
        self.manager.unload_all_models()
        self.assertTrue(self.model.loaded)
        self.model.release.set()
        self.wait_until(lambda: len(self.completed) == 1)
        self.wait_until(lambda: not self.model.loaded)
        self.manager.inpaint_thread.wait(3000)
        self.assertFalse(self.manager._unload_when_idle)

    def test_late_result_cannot_overwrite_real_canvas_undo(self) -> None:
        canvas = Canvas()
        canvas.imgtrans_proj = self.project
        self.project.mask_array = np.zeros((8, 8), np.uint8)
        panel = DrawingPanel(canvas, self.window)
        panel.initDLModule(self.manager)
        try:
            with patch.object(canvas, 'updateLayers'):
                canvas.push_undo_command(InpaintUndoCommand(
                    canvas, np.full((8, 8, 3), 20, np.uint8),
                    np.full((8, 8), 255, np.uint8), [0, 0, 8, 8],
                ))
                self.model.release.clear()
                self.manager.canvas_inpaint(self.request())
                self.wait_until(self.model.started.is_set)
                canvas.undo()
                self.model.release.set()
                self.wait_until(lambda: len(self.failed) == 1)
                self.assertFalse(self.completed)
                np.testing.assert_array_equal(self.project.inpainted_array, 10)
                np.testing.assert_array_equal(self.project.mask_array, 0)
                self.assertEqual(canvas.draw_undo_stack.index(), 0)
                canvas.redo()
                np.testing.assert_array_equal(self.project.inpainted_array, 20)
        finally:
            self.model.release.set()
            canvas.deleteLater()

    def test_outside_crop_edit_and_mutating_worker_keep_rgba_result_valid(self) -> None:
        self.project.inpainted_array = np.full((8, 8, 4), 10, np.uint8)
        self.project.mask_array = np.zeros((8, 8), np.uint8)
        canvas = Canvas()
        canvas.imgtrans_proj = self.project
        panel = DrawingPanel(canvas, self.window)
        panel.initDLModule(self.manager)
        request = {
            'img': self.project.inpainted_array[2:6, 2:6],
            'mask': np.full((4, 4), 255, np.uint8),
            'inpaint_rect': [2, 2, 6, 6],
        }
        self.model.release.clear()

        def mutate_input(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
            self.model.started.set()
            self.model.release.wait(3)
            image[..., :3] += 1
            return image

        try:
            with patch.object(self.model, 'inpaint', side_effect=mutate_input), patch.object(canvas, 'updateLayers'):
                self.manager.canvas_inpaint(request)
                self.wait_until(self.model.started.is_set)
                self.project.inpainted_array[0, 0] = 99
                self.model.release.set()
                self.wait_until(lambda: len(self.completed) == 1)
                self.assertFalse(self.failed)
                np.testing.assert_array_equal(self.project.inpainted_array[2:6, 2:6, :3], 11)
                np.testing.assert_array_equal(self.project.inpainted_array[2:6, 2:6, 3], 10)
                np.testing.assert_array_equal(self.project.inpainted_array[0, 0], 99)
                canvas.undo()
                np.testing.assert_array_equal(self.project.inpainted_array[2:6, 2:6], 10)
                np.testing.assert_array_equal(self.project.inpainted_array[0, 0], 99)
        finally:
            self.model.release.set()
            canvas.deleteLater()

    @unittest.skipIf(importlib.util.find_spec('torch') is None, 'torch is not installed')
    def test_a_stopped_request_is_passed_on_without_loading_torch(self) -> None:
        # Loading torch only to rule out its out-of-memory error took about 4 seconds after a stopped
        # request. A fresh process, since this one may have loaded torch already.
        script = textwrap.dedent('''
            import sys
            from ballontranslator.modules.exceptions import LLMRequestStopped
            from ballontranslator.modules.inpaint.base import InpainterBase

            class Stopped(InpainterBase):
                def _inpaint(self, *args, **kwargs):
                    raise LLMRequestStopped()

            try:
                Stopped.memory_safe_inpaint(object.__new__(Stopped), None, None)
            except LLMRequestStopped:
                print('stopped, torch loaded:', 'torch' in sys.modules)
        ''')
        done = subprocess.run([sys.executable, '-B', '-c', script], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.assertIn('stopped, torch loaded: False', done.stdout, done.stderr[-2000:])

    def test_after_running_out_of_gpu_memory_errors_and_results_are_kept_and_the_device_restored(self) -> None:
        from ballontranslator.modules.inpaint import base

        class OutOfMemory(RuntimeError):
            pass

        class Strained(base.InpainterBase):
            _load_model_keys = {'model'}

            def _inpaint(self, *args, **kwargs):
                outcome = self.outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            def moveToDevice(self, device: str, precision: str = None) -> None:
                self.moved.append((device, precision))
                if device != 'cpu' and self.gpu_full:
                    raise OutOfMemory('no room to move back')
                self.device = device

        def attempt(*outcomes: object, gpu_full: bool = False) -> tuple[object, list]:
            inpainter = object.__new__(Strained)
            inpainter.outcomes, inpainter.moved, inpainter.gpu_full = list(outcomes), [], gpu_full
            inpainter.name, inpainter.params, inpainter.precision = 'lama', {'device': {'value': 'cuda'}}, 'fp16'
            inpainter.device, inpainter.model = 'cuda', object()
            try:
                result = inpainter.memory_safe_inpaint(None, None)
            except Exception as error:
                result = error
            self.assertEqual(inpainter.device, 'cuda')
            # Not moved back: unloaded, so that the next request loads it on the GPU again.
            self.assertEqual(inpainter.all_model_loaded(), not gpu_full)
            return result, inpainter.moved

        # A torch OutOfMemoryError without a GPU to run out of; nothing is handed back to a driver.
        with patch.object(base, '_is_cuda_oom', lambda error: isinstance(error, OutOfMemory)), \
                patch.object(base, 'soft_empty_cache'), patch('ballontranslator.modules.base.soft_empty_cache'):
            broken = ValueError('mask and image differ in size')
            # Retried once and failing differently: that error, not an empty result.
            self.assertEqual(attempt(OutOfMemory(), broken), (broken, []))
            cpu = RuntimeError('cpu failed too')
            # Failing on the CPU too: the model still goes back to the GPU it was set to use.
            self.assertEqual(attempt(OutOfMemory(), OutOfMemory(), cpu), (cpu, [('cpu', None), ('cuda', 'fp16')]))
            self.assertEqual(attempt(OutOfMemory(), OutOfMemory(), 'done'), ('done', [('cpu', None), ('cuda', 'fp16')]))
            # The GPU still full on the way back: the CPU's result is kept, and so is its error.
            self.assertEqual(attempt(OutOfMemory(), OutOfMemory(), 'done', gpu_full=True),
                             ('done', [('cpu', None), ('cuda', 'fp16')]))
            self.assertEqual(attempt(OutOfMemory(), OutOfMemory(), cpu, gpu_full=True),
                             (cpu, [('cpu', None), ('cuda', 'fp16')]))

    def test_the_next_box_of_a_page_loads_the_model_again_after_it_was_unloaded(self) -> None:
        from ballontranslator.modules.inpaint import base

        class OutOfMemory(RuntimeError):
            pass

        class Box:
            def __init__(self, *xyxy: int) -> None:
                self.xyxy = list(xyxy)

        class Strained(base.InpainterBase):
            _load_model_keys = {'model'}

            def _load_model(self) -> None:
                self.loads.append(self.device)
                self.model = object()

            def _inpaint(self, img, mask, textblock_list=None, **kwargs):
                if self.model is None:
                    raise AttributeError("'NoneType' object is not callable")  # a model that is not there
                outcome = self.outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return np.full_like(img, outcome)

            def moveToDevice(self, device: str, precision: str = None) -> None:
                if device != 'cpu':
                    raise OutOfMemory('no room to move back')
                self.device = device

        inpainter = object.__new__(Strained)
        # The first box runs out of GPU memory twice and is inpainted on the CPU; the way back fails.
        inpainter.outcomes, inpainter.loads = [OutOfMemory(), OutOfMemory(), 200, 100], []
        inpainter.name, inpainter.params, inpainter.precision = 'lama', {'device': {'value': 'cuda'}}, 'fp32'
        inpainter.device, inpainter.model = 'cuda', object()
        image = np.zeros((40, 80, 3), np.uint8)
        mask = np.zeros((40, 80), np.uint8)
        mask[10:20, 5:15] = mask[10:20, 50:60] = 255
        with patch.object(base, '_is_cuda_oom', lambda error: isinstance(error, OutOfMemory)), \
                patch.object(base, 'soft_empty_cache'), patch('ballontranslator.modules.base.soft_empty_cache'), \
                patch.object(pcfg.module, 'filter_mask_by_bboxes', False), patch.object(pcfg.module, 'check_need_inpaint', False):
            result = inpainter.inpaint(image, mask, [Box(5, 10, 15, 20), Box(50, 10, 60, 20)])
        # The second box loaded it again, on the GPU, and both boxes are inpainted; nothing outside the mask changed.
        self.assertEqual(inpainter.loads, ['cuda'])
        self.assertEqual((result[15, 10, 0], result[15, 55, 0]), (200, 100))
        np.testing.assert_array_equal(result[mask == 0], 0)


if __name__ == '__main__':
    unittest.main()
