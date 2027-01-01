import io
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Callable
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtTest import QSignalSpy, QTest
from qtpy.QtWidgets import QApplication, QWidget

from ballontranslator.modules import INPAINTERS
from ballontranslator.modules.base import ABANDONED_GPU_WORK
from ballontranslator.modules.inpaint import helper as helper_process
from ballontranslator.modules.inpaint.helper import encode_message, take_message
from ballontranslator.ui import module_manager as M
from ballontranslator.ui.configpanel import ConfigPanel
from ballontranslator.ui.custom_widget import ImgtransProgressMessageBox
from ballontranslator.ui.inpaint_helper import InpaintHelper
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans

LAMA = 'lama_large_512px'

# A stand-in for the helper process. It speaks the real protocol (loaded from
# helper.py by path, without the application's packages) and answers with
# img + 1. Each started process takes the next mode from its arguments; the
# last mode repeats.
STAND_IN = r'''
import importlib.util, os, sys, time
folder, helper_path, *modes = sys.argv[1:]
spec = importlib.util.spec_from_file_location('helper_protocol', helper_path)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)
starts = os.path.join(folder, 'starts.txt')
with open(starts, 'a') as file:
    file.write(str(os.getpid()) + '\n')
with open(starts) as file:
    mode = modes[min(len(file.read().split()), len(modes)) - 1]
requests, replies = os.fdopen(0, 'rb'), os.fdopen(1, 'wb')

def reply(header, arrays=None):
    replies.write(protocol.encode_message(header, arrays))
    replies.flush()

buffer = bytearray()
while True:
    message = protocol.take_message(buffer)
    if message is None:
        chunk = requests.read1(1 << 20)
        if not chunk:
            break
        buffer += chunk
        continue
    header, arrays = message
    ident = header['id']
    if mode == 'garbage':
        replies.write(b'\x00\x00\x00\x05hello')
        replies.flush()
        time.sleep(60)
    if mode == 'crash':
        os._exit(3)
    reply({'op': 'step', 'id': ident, 'step': 'loading_model'})
    if mode == 'hang-loading':
        time.sleep(60)
    reply({'op': 'step', 'id': ident, 'step': 'inpainting'})
    if mode == 'hang':
        print('stand-in: stuck in inference', file=sys.stderr, flush=True)
        time.sleep(60)
    if mode == 'slow':
        time.sleep(0.25)
    if mode == 'error':
        reply({'op': 'error', 'id': ident, 'message': 'ValueError: inference failed'})
        mode = 'ok'
        continue
    reply({'op': 'result', 'id': ident}, {'inpainted': arrays['img'] + 1})
'''


class HelperProcessTests(unittest.TestCase):
    """The helper's own request loop, run in this process against a fake module."""

    def serve(self, *requests: bytes) -> list[tuple[dict, dict]]:
        replies = io.BytesIO()
        helper_process.serve(io.BytesIO(b''.join(requests)), replies)
        buffer, messages = bytearray(replies.getvalue()), []
        while buffer:
            messages.append(take_message(buffer))
        return messages

    def request(self, ident: int, **params: object) -> bytes:
        header = {'op': 'inpaint', 'id': ident, 'module': 'fake', 'params': params, 'limits': {'load': 30, 'inpaint': 30}}
        return encode_message(header, {'img': np.full((2, 3, 3), 10, np.uint8), 'mask': np.full((2, 3), 255, np.uint8)})

    def test_model_is_loaded_once_and_again_only_when_the_settings_change(self) -> None:
        events = []

        class Fake:
            def __init__(self, **params: object) -> None:
                self.params = params
                events.append(('created', params))

            def load_model(self) -> None:
                events.append('loaded')

            def unload_model(self, empty_cache: bool = False) -> None:
                events.append('unloaded')

            def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
                if self.params.get('fail'):
                    raise ValueError('inference failed')
                return img + mask[..., None] // 255

        with patch.object(INPAINTERS, 'resolve_module', return_value=Fake), patch('traceback.print_exc'):
            messages = self.serve(self.request(1, device='cuda'), self.request(2, device='cuda'),
                                  self.request(3, device='cpu'), self.request(4, device='cpu', fail=True))
        self.assertEqual(events, [('created', {'device': 'cuda'}), 'loaded',
                                  'unloaded', ('created', {'device': 'cpu'}), 'loaded',
                                  'unloaded', ('created', {'device': 'cpu', 'fail': True}), 'loaded'])
        steps = [(header['id'], header.get('step', header['op'])) for header, _ in messages]
        self.assertEqual(steps, [
            (1, 'importing'), (1, 'loading_model'), (1, 'inpainting'), (1, 'result'),
            (2, 'inpainting'), (2, 'result'),
            (3, 'importing'), (3, 'loading_model'), (3, 'inpainting'), (3, 'result'),
            (4, 'importing'), (4, 'loading_model'), (4, 'inpainting'), (4, 'error'),
        ])
        np.testing.assert_array_equal(messages[3][1]['inpainted'], 11)
        self.assertEqual(messages[-1][0]['message'], 'ValueError: inference failed')


class InpaintHelperSchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.old_config = pcfg.module.copy()
        self.old_draw_config = pcfg.drawpanel.copy()
        pcfg.module.inpainter = LAMA
        pcfg.drawpanel.inpainter = LAMA
        self.folder = tempfile.TemporaryDirectory()
        self.stand_in = Path(self.folder.name, 'stand_in.py')
        self.stand_in.write_text(STAND_IN, encoding='utf-8')
        self.project = ProjImgTrans()
        self.project.inpainted_array = np.full((8, 8, 3), 10, np.uint8)
        self.window = QWidget()
        self.config = ConfigPanel(self.window)
        self.progress = ImgtransProgressMessageBox(self.window)
        self.manager = M.ModuleManager(self.project)
        self.manager.setupThread(self.config, self.progress, self.window)
        # The module's files and packages count as in place, wherever the tests run.
        self.manager._helper_ready_modules = {LAMA}
        self.completed = QSignalSpy(self.manager.canvas_inpaint_finished)
        self.failed = QSignalSpy(self.manager.canvas_inpaint_failed)
        self.retrying = QSignalSpy(self.manager.canvas_inpaint_retrying)
        self.given_up = QSignalSpy(self.manager.canvas_inpaint_unapplied)
        self.busy = QSignalSpy(self.manager.canvas_inpaint_busy)
        limits = (patch.object(M, 'canvas_inpaint_timeout_seconds', return_value=0.5),
                  patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 10))
        for limit in limits:
            limit.start()
            self.addCleanup(limit.stop)

    def tearDown(self) -> None:
        self.manager.close_inpaint_helper()
        self.app.processEvents()
        ABANDONED_GPU_WORK.clear()
        self.manager.deleteLater()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        pcfg.module.merge(self.old_config)
        pcfg.drawpanel.merge(self.old_draw_config)
        self.folder.cleanup()

    def use(self, *modes: str) -> None:
        """Have the helper run the stand-in; each new process takes the next mode."""
        self.manager.inpaint_helper.command = [
            sys.executable, str(self.stand_in), self.folder.name, helper_process.__file__, *modes]

    def starts(self) -> int:
        path = Path(self.folder.name, 'starts.txt')
        return len(path.read_text().split()) if path.exists() else 0

    @contextmanager
    def hold_missing_files(self):
        entered, release = threading.Event(), threading.Event()
        def ensure(*_args, **_kwargs):
            entered.set()
            return release.wait(10)
        self.manager._helper_ready_modules.clear()
        with (patch.object(M, 'module_files_present', return_value=False),
              patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
              patch.object(M, 'ensure_module_files', side_effect=ensure) as prepare):
            try:
                yield entered, release, prepare
            finally:
                release.set()

    def loaded_editor_model(self, name):
        class Loaded:
            loaded = True
            unload_thread = None

            def all_model_loaded(model):
                return model.loaded

            def unload_model(model, empty_cache=True):
                model.loaded = False
                model.unload_thread = threading.get_ident()
                return True
        model = Loaded()
        model.name = name
        self.manager.inpaint_thread.module = model
        return model

    def request(self) -> dict:
        return {
            'img': self.project.inpainted_array,
            'mask': np.full((8, 8), 255, np.uint8),
            'inpaint_rect': [0, 0, 8, 8],
        }

    def wait_until(self, predicate: Callable[[], bool], seconds: float = 15) -> None:
        deadline = time.monotonic() + seconds
        while not predicate():
            self.assertLess(time.monotonic(), deadline, 'The helper did not get there in time.')
            QTest.qWait(10)

    def idle(self) -> bool:
        return not self.manager.helper_inpaint_running()

    def submit_three_disjoint_strokes(self) -> None:
        for i, key in enumerate(('A', 'B', 'C')):
            x = i * 2
            self.manager.canvas_inpaint({'img': self.project.inpainted_array[:2, x:x+2],
                                        'mask': np.full((2, 2), 255, np.uint8), 'img_key': key,
                                        'inpaint_rect': [x, 0, x+2, 2]})

    def test_three_strokes_finish_in_submission_order_without_a_replacement(self) -> None:
        self.use('slow')
        self.submit_three_disjoint_strokes()
        self.wait_until(lambda: len(self.completed) == 3)
        self.assertEqual([event[0]['img_key'] for event in self.completed], ['A', 'B', 'C'])
        self.assertEqual((len(self.failed), self.starts()), (0, 1))

    def test_invalid_middle_stroke_reports_its_key_and_does_not_hold_up_the_third(self) -> None:
        self.use('slow')
        self.project.mask_array = np.zeros((8, 8), np.uint8)
        self.submit_three_disjoint_strokes()
        self.project.mask_array[0, 2] = 255
        self.wait_until(lambda: len(self.completed) == 2)
        self.assertEqual([event[0]['img_key'] for event in self.completed], ['A', 'C'])
        self.assertEqual(list(self.given_up), [['source-changed', 'B']])

    def test_switching_page_cancels_the_entire_queue_and_only_applies_new_page_work(self) -> None:
        self.use('slow')
        self.submit_three_disjoint_strokes()
        self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
        self.manager.handle_page_changed()
        self.manager.canvas_inpaint({**self.request(), 'img_key': 'new'})
        self.wait_until(lambda: len(self.completed) == 1 and self.idle())
        self.assertEqual((self.completed[0][0]['img_key'], len(self.given_up), len(self.failed)), ('new', 0, 0))
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 21)

    def test_cancelled_preparation_from_old_page_does_not_remove_new_pages_first_stroke(self) -> None:
        self.use('ok')
        with self.hold_missing_files() as (entered, release, _), patch.object(M, 'create_error_dialog'):
            self.manager.canvas_inpaint({**self.request(), 'img_key': 'old'})
            self.wait_until(entered.is_set)
            self.manager.cancelModulePreparation()
            self.manager.handle_page_changed()
            self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
            self.manager.canvas_inpaint({**self.request(), 'img_key': 'new'})
            release.set()
            self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual((self.completed[0][0]['img_key'], len(self.failed)), ('new', 0))

    def test_strokes_run_in_one_helper_process_and_never_on_the_worker(self) -> None:
        self.use('ok')
        for expected in (1, 2):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == expected)
        np.testing.assert_array_equal(self.completed[1][0]['inpainted'], 11)
        np.testing.assert_array_equal(self.completed[1][0]['mask'], 255)
        self.assertEqual(self.completed[1][0]['inpaint_rect'], [0, 0, 8, 8])
        self.assertEqual(self.starts(), 1)
        self.assertIsNone(self.manager.inpaint_thread.module)
        self.assertEqual([args[0] for args in self.busy], [True, False, True, False])
        self.assertFalse(self.failed)

    def test_stroke_that_never_returns_is_ended_and_run_once_more_in_a_new_process(self) -> None:
        self.use('hang', 'ok')
        with self.assertLogs(M.LOGGER, level='WARNING') as logs:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 11)
        self.assertEqual((self.starts(), len(self.retrying), len(self.failed), len(self.given_up)), (2, 1, 0, 0))
        # One busy period: the window never saw the stroke end in between.
        self.assertEqual([args[0] for args in self.busy], [True, False])
        report = '\n'.join(logs.output)
        self.assertIn("at step 'inpainting' (attempt 1", report)
        self.assertIn('stand-in: stuck in inference', report)

    def test_model_load_that_never_returns_is_ended_and_run_once_more(self) -> None:
        self.use('hang-loading', 'ok')
        with patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 3), self.assertLogs(M.LOGGER, level='WARNING') as logs:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual((self.starts(), len(self.retrying), len(self.failed)), (2, 1, 0))
        self.assertIn("at step 'loading_model' (attempt 1", '\n'.join(logs.output))

    def test_second_run_without_a_result_gives_the_stroke_up(self) -> None:
        self.use('hang')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.failed) == 1)
        self.assertEqual([args[0] for args in self.given_up], ['retry-failed'])
        self.assertEqual((self.starts(), len(self.retrying), len(self.completed)), (2, 1, 0))
        self.assertTrue(self.idle())
        np.testing.assert_array_equal(self.project.inpainted_array, 10)
        # Nothing is left running, and the next stroke starts a third process.
        self.wait_until(lambda: self.manager.inpaint_helper.process is None)
        self.use('ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(self.starts(), 3)

    def test_page_change_during_a_stuck_stroke_is_neither_retried_nor_applied(self) -> None:
        self.use('hang', 'ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: self.manager._helper_job is not None and self.manager._helper_job['step'] == 'inpainting')
        self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
        self.manager.handle_page_changed()
        # A stroke on the new page waits for the old one to be ended, then runs.
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 21)
        np.testing.assert_array_equal(self.project.inpainted_array, 20)
        self.assertEqual((self.starts(), len(self.retrying), len(self.failed), len(self.given_up)), (2, 0, 0, 0))

    def test_late_result_for_a_page_that_was_left_is_discarded(self) -> None:
        self.use('slow')
        with self.assertLogs(M.LOGGER, level='INFO') as logs:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: self.manager._helper_job is not None
                            and self.manager._helper_job['step'] == 'inpainting')
            self.project.inpainted_array = np.full((8, 8, 3), 20, np.uint8)
            self.manager.handle_page_changed()
            self.wait_until(self.idle)
        self.assertTrue(any('completed in the helper process' in line for line in logs.output))
        self.assertTrue(any('result discarded: page changed' in line for line in logs.output))
        self.assertEqual((len(self.completed), len(self.failed), len(self.given_up)), (0, 0, 0))
        np.testing.assert_array_equal(self.project.inpainted_array, 20)

    def test_late_result_after_an_edit_under_the_stroke_is_discarded(self) -> None:
        self.use('slow')
        self.manager.canvas_inpaint({**self.request(), 'img_key': 'stroke-edited'})
        self.wait_until(lambda: self.manager._helper_job is not None
                        and self.manager._helper_job['step'] == 'inpainting')
        # Undo edits the same image object in place.
        self.project.inpainted_array[0, 0] = 99
        self.wait_until(lambda: len(self.failed) == 1)
        self.assertFalse(self.completed)
        self.assertEqual(list(self.given_up), [['source-changed', 'stroke-edited']])

    def test_request_cancelled_during_a_stuck_stroke_is_not_retried(self) -> None:
        self.use('hang', 'ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: self.manager._helper_job is not None and self.manager._helper_job['step'] == 'inpainting')
        # The same page is shown again: its pixels are unchanged, but the request was withdrawn.
        self.manager.handle_page_changed()
        self.wait_until(self.idle)
        self.wait_until(lambda: self.manager.inpaint_helper.process is None)
        self.assertEqual((self.starts(), len(self.retrying), len(self.failed), len(self.given_up), len(self.completed)),
                         (1, 0, 0, 0, 0))

    def test_edit_under_a_stuck_stroke_is_not_retried(self) -> None:
        self.use('hang', 'ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: self.manager._helper_job is not None and self.manager._helper_job['step'] == 'inpainting')
        # Undo edits the same image object in place.
        self.project.inpainted_array[0, 0] = 99
        self.wait_until(lambda: len(self.failed) == 1)
        self.assertEqual([args[0] for args in self.given_up], ['changed'])
        self.assertEqual((self.starts(), len(self.retrying), len(self.completed)), (1, 0, 0))

    def test_crashed_helper_is_replaced_and_the_stroke_run_once_more(self) -> None:
        self.use('crash', 'ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual((self.starts(), len(self.retrying), len(self.failed)), (2, 1, 0))

    def test_error_reported_by_the_helper_fails_the_stroke_without_a_second_run(self) -> None:
        self.use('error')
        with patch.object(M, 'create_error_dialog') as dialog:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.failed) == 1)
        dialog.assert_called_once()
        self.assertEqual(str(dialog.call_args.args[0]), 'ValueError: inference failed')
        self.assertEqual((len(self.retrying), len(self.given_up)), (0, 0))
        # The process answered, so it stays and takes the next stroke.
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(self.starts(), 1)

    def test_program_that_cannot_be_started_fails_after_one_more_try(self) -> None:
        self.manager.inpaint_helper.command = [str(Path(self.folder.name, 'no-such-program.exe'))]
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.failed) == 1)
        self.assertEqual([args[0] for args in self.given_up], ['retry-failed'])
        self.assertEqual(len(self.retrying), 1)

    def test_unreadable_reply_ends_the_helper(self) -> None:
        self.use('garbage', 'ok')
        with self.assertLogs(M.LOGGER, level='ERROR') as logs:
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual((self.starts(), len(self.retrying)), (2, 1))
        self.assertIn('unreadable reply', '\n'.join(logs.output))

    def test_process_not_confirmed_gone_refuses_strokes_until_it_is(self) -> None:
        self.use('hang', 'ok')
        helper = self.manager.inpaint_helper

        def pretend_to_kill() -> None:
            helper.ending = True

        with patch.object(M, 'HELPER_EXIT_SECONDS', 0.3), patch.object(helper, 'kill', pretend_to_kill):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.failed) == 1)
            self.assertEqual([args[0] for args in self.given_up], ['stuck'])
            self.assertEqual((self.starts(), len(self.retrying)), (1, 0))
            # No second process is started next to one that may still hold the GPU.
            self.manager.canvas_inpaint(self.request())
            self.assertEqual([args[0] for args in self.given_up], ['stuck', 'stuck'])
            self.assertEqual((len(self.failed), self.starts()), (2, 1))
        helper.process.kill()
        self.wait_until(lambda: helper.process is None)
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(self.starts(), 2)

    def test_worker_thread_finishing_does_not_end_the_helper_strokes_timeout(self) -> None:
        self.use('hang', 'ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: self.manager._helper_job is not None and self.manager._helper_job['step'] == 'inpainting')
        # The worker's queued finished notice (a model load, say) arrives while the helper works.
        self.manager._on_inpaint_thread_finished()
        self.assertTrue(self.manager.canvas_inpaint_timer.isActive())
        self.assertEqual([args[0] for args in self.busy], [True])
        self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(len(self.retrying), 1)

    def test_unload_waits_for_the_stroke_and_then_ends_the_helper(self) -> None:
        self.use('slow')
        helper = self.manager.inpaint_helper
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: self.manager._helper_job is not None and self.manager._helper_job['step'] == 'inpainting')
        self.manager.unload_all_models()
        self.assertIsNotNone(helper.process)
        self.wait_until(lambda: len(self.completed) == 1)
        # Its model is the editor's too: the process is ended once the stroke is in.
        self.wait_until(lambda: helper.process is None)
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 2)
        self.assertEqual(self.starts(), 2)
        self.manager.unload_all_models()
        self.wait_until(lambda: helper.process is None)

    def test_closing_the_window_ends_the_helper_and_drops_its_stroke(self) -> None:
        self.use('hang', 'ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: self.manager._helper_job is not None and self.manager._helper_job['step'] == 'inpainting')
        self.manager.close_inpaint_helper()
        self.assertIsNone(self.manager.inpaint_helper.process)
        self.assertFalse(ABANDONED_GPU_WORK.is_set())
        QTest.qWait(100)
        self.assertEqual((self.starts(), len(self.retrying), len(self.completed)), (1, 0, 0))

    def test_stroke_that_replaced_a_worker_request_still_goes_to_the_helper(self) -> None:
        self.use('ok')
        # The worker finished preparing for an earlier stroke with another
        # inpainter; meanwhile a LaMa stroke took its place. Even with LaMa
        # loaded in the editor (by a page run), it must not run on the worker.
        releases = []
        loaded = type('Loaded', (), {'name': LAMA, 'all_model_loaded': lambda self: True,
                                     'unload_model': lambda self, empty_cache: releases.append(empty_cache)})()
        self.manager.inpaint_thread.module = loaded
        with (patch.object(M, 'ensure_module_files', return_value=True),
              patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[])):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(releases, [True])
        self.assertIsNone(self.manager.inpaint_thread.module)
        with patch.object(self.manager, '_continue_canvas_inpaint'):
            self.manager.canvas_inpaint(self.request())
        self.manager._start_canvas_inpaint()
        self.wait_until(lambda: len(self.completed) == 2)
        self.assertFalse(self.manager.inpaint_thread.isRunning())
        self.assertEqual(self.starts(), 1)
        self.manager.inpaint_thread.module = None

    def test_only_prepared_local_lama_can_start_the_helper_immediately(self) -> None:
        request = {'inpainter': LAMA}
        self.assertTrue(self.manager._uses_inpaint_helper(request))
        self.assertFalse(self.manager._uses_inpaint_helper({'inpainter': 'opencv-tela'}))
        self.assertFalse(self.manager._uses_inpaint_helper({'inpainter': 'LLMInpaint'}))
        # Files still to download, or packages still to install: the editor's own preparation shows its dialogs.
        self.manager._helper_ready_modules = set()
        with patch.object(M, 'module_files_present', return_value=False):
            self.assertFalse(self.manager._uses_inpaint_helper(request))
        with (patch.object(M, 'module_files_present', return_value=True),
              patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=['torch'])):
            self.assertFalse(self.manager._uses_inpaint_helper(request))
        with (patch.object(M, 'module_files_present', return_value=True),
              patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]) as missing):
            self.assertTrue(self.manager._uses_inpaint_helper(request))
            self.assertTrue(self.manager._uses_inpaint_helper(request))
        # Checked once, then remembered.
        missing.assert_called_once()

    def test_switching_to_an_editor_inpainter_waits_for_real_helper_exit(self) -> None:
        self.use('ok')
        self.manager.canvas_inpaint(self.request())
        self.wait_until(lambda: len(self.completed) == 1)
        pcfg.drawpanel.inpainter = 'opencv-tela'
        with patch.object(self.manager, '_prepare_modules_then') as prepare:
            self.manager.canvas_inpaint(self.request())
            prepare.assert_not_called()
            self.wait_until(lambda: self.manager.inpaint_helper.process is None)
            prepare.assert_called_once()
            self.assertEqual(prepare.call_args.args[0], [('inpainter', 'opencv-tela')])

    def test_first_stroke_prepares_missing_files_without_loading_lama_in_the_editor(self) -> None:
        self.use('ok')
        self.manager._helper_ready_modules.clear()
        with (patch.object(M, 'module_files_present', return_value=False),
              patch.object(self.manager, '_missing_module_requirements_for_modules', return_value=[]),
              patch.object(M, 'ensure_module_files', return_value=True) as prepare_files,
              patch.object(INPAINTERS, 'resolve_module', side_effect=AssertionError('editor loaded LaMa')) as resolve):
            for n in (1, 2):
                self.manager.canvas_inpaint(self.request())
                self.wait_until(lambda: len(self.completed) == n)
        prepare_files.assert_called_once()
        resolve.assert_not_called()
        self.assertIsNone(self.manager.inpaint_thread.module)
        self.assertEqual(self.starts(), 1)


    def test_cancelled_file_preparation_keeps_the_previous_model_and_allows_retry(self) -> None:
        self.use('ok')
        previous = self.loaded_editor_model('opencv-tela')
        with self.hold_missing_files() as (entered, release, prepare):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(entered.is_set)
            self.manager.cancelModulePreparation()
            release.set()
            self.wait_until(lambda: len(self.failed) == 1 and not self.manager.inpaint_thread.isRunning())
            self.assertIs(self.manager.inpaint_thread.module, previous)
            self.assertTrue(previous.all_model_loaded())
            self.assertFalse(self.starts())
            self.assertNotIn(LAMA, self.manager._helper_ready_modules)
            self.manager.canvas_inpaint(self.request())
            self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(self.starts(), 1)

    def test_page_change_during_file_preparation_applies_only_the_new_pages_stroke(self) -> None:
        self.use('ok')
        with self.hold_missing_files() as (entered, release, prepare):
            self.manager.canvas_inpaint({**self.request(), 'img_key': 'page A'})
            self.wait_until(entered.is_set)
            self.manager.handle_page_changed()
            self.project.inpainted_array = np.full_like(self.project.inpainted_array, 42)
            self.manager.canvas_inpaint({**self.request(), 'img_key': 'page B'})
            release.set()
            self.wait_until(lambda: len(self.completed) == 1 and self.idle())
        prepare.assert_called_once()
        self.assertEqual(self.starts(), 1)
        self.assertEqual(self.completed[0][0]['img_key'], 'page B')
        np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 43)
        self.assertFalse(self.failed)

    def test_loaded_editor_lama_is_released_before_the_first_helper_request(self) -> None:
        self.use('ok')
        previous = self.loaded_editor_model(LAMA)
        request = self.manager.inpaint_helper.request
        loaded_at_request = []
        def send(*args, **kwargs):
            loaded_at_request.append(previous.all_model_loaded())
            return request(*args, **kwargs)
        with (self.hold_missing_files() as (entered, release, prepare),
              patch.object(self.manager.inpaint_helper, 'request', side_effect=send),
              patch.object(self.manager, 'inpaint') as editor_inpaint):
            self.manager.canvas_inpaint(self.request())
            self.wait_until(entered.is_set)
            release.set()
            self.wait_until(lambda: len(self.completed) == 1)
        prepare.assert_called_once()
        editor_inpaint.assert_not_called()
        self.assertEqual(loaded_at_request, [False])
        self.assertIsNotNone(previous.unload_thread)
        self.assertNotEqual(previous.unload_thread, threading.get_ident())

    def test_mask_only_undo_discards_a_late_answer_and_prevents_a_retry(self) -> None:
        self.use('slow', 'hang', 'ok')
        for mode in ('slow', 'hang'):
            with self.subTest(mode=mode):
                self.project.mask_array = np.full((8, 8), 255, np.uint8)
                before = len(self.failed)
                self.manager.canvas_inpaint(self.request())
                self.wait_until(lambda: self.manager._helper_job is not None
                                and self.manager._helper_job['step'] == 'inpainting')
                self.project.mask_array[3, 3] = 0  # Undo on a uniform image, no colour changes.
                self.wait_until(self.idle)
                self.assertEqual(len(self.failed), before + 1)
                self.assertFalse(self.completed)
                self.assertFalse(self.retrying)
                self.assertEqual(self.project.mask_array[3, 3], 0)
                self.manager.close_inpaint_helper()
        self.assertEqual([signal[0] for signal in self.given_up], ['source-changed', 'changed'])

    def test_equal_mask_in_the_crop_survives_array_replacement_and_allows_retry(self) -> None:
        self.use('hang', 'ok')
        self.project.mask_array = np.zeros((8, 8), np.uint8)
        img = self.project.inpainted_array[1:5, 2:6]
        self.manager.canvas_inpaint({'img': img, 'mask': np.ones((4, 4), np.uint8),
                                     'inpaint_rect': [2, 1, 6, 5]})
        self.wait_until(lambda: self.manager._helper_job['step'] == 'inpainting')
        self.project.mask_array = self.project.mask_array.copy()
        self.project.mask_array[5, 4] = 255  # Outside the requested rectangle.
        self.wait_until(lambda: len(self.completed) == 1)
        self.assertEqual((len(self.retrying), self.starts(), len(self.failed)), (1, 2, 0))

    def test_mask_appearing_or_disappearing_during_a_stroke_invalidates_it(self) -> None:
        mask = np.zeros((8, 8), np.uint8)
        for before, after, valid in ((None, None, True), (None, mask, False), (mask, None, False)):
            with self.subTest(before_none=before is None, after_none=after is None):
                self.project.mask_array = before
                completed, failed = len(self.completed), len(self.failed)
                with patch.object(self.manager.inpaint_helper, 'request', return_value=1):
                    self.manager.canvas_inpaint(self.request())
                    self.project.mask_array = after
                    self.manager._on_helper_result(1, self.project.inpainted_array.copy())
                self.assertEqual((len(self.completed) - completed, len(self.failed) - failed),
                                 (int(valid), int(not valid)))

    def test_settings_and_deadlines_are_frozen_before_a_queued_strokes_first_attempt(self) -> None:
        params = {'device': {'value': 'cuda'}, 'extras': {'value': [1]}}
        with (patch.dict(pcfg.module.inpainter_params, {LAMA: params}),
              patch.object(self.manager.inpaint_helper, 'request', side_effect=[1, 2]) as sent):
            with (patch.object(M, 'CANVAS_INPAINT_LOAD_SECONDS', 19),
                  patch.object(M, 'canvas_inpaint_timeout_seconds', return_value=23),
                  patch.object(self.manager, '_continue_canvas_inpaint')):
                self.manager.canvas_inpaint(self.request())
            params['device']['value'] = 'cpu'
            params['extras']['value'].append(2)
            self.manager._continue_canvas_inpaint()
            self.assertEqual(self.manager.canvas_job_seconds, 19)
            self.manager._on_helper_step(1, 'inpainting')
            self.assertEqual(self.manager.canvas_job_seconds, 23)
            self.manager._on_helper_exited()
            self.assertEqual(self.manager.canvas_job_seconds, 19)
            self.manager._on_helper_step(2, 'inpainting')
            self.assertEqual(self.manager.canvas_job_seconds, 23)
            self.manager._on_helper_result(2, self.project.inpainted_array.copy())
            for call in sent.call_args_list:
                self.assertEqual(call.args[1], {'device': 'cuda', 'extras': [1]})
                self.assertEqual(call.args[4], {'load': 19, 'inpaint': 23})
        self.assertEqual((sent.call_count, len(self.completed), len(self.retrying)), (2, 1, 1))

    def test_error_from_old_page_does_not_pop_up_over_the_new_page(self) -> None:
        with (patch.object(self.manager.inpaint_helper, 'request', side_effect=[1, 2]),
              patch.object(M, 'create_error_dialog') as dialog):
            self.manager.canvas_inpaint(self.request())
            self.project.inpainted_array = np.full((8, 8, 3), 50, np.uint8)
            self.manager.handle_page_changed()
            self.manager.canvas_inpaint(self.request())
            with self.assertLogs(M.LOGGER, level='ERROR'):
                self.manager._on_helper_error(1, 'failure on the old page')
            dialog.assert_not_called()
            self.assertFalse(self.failed)
            self.manager._on_helper_result(2, self.project.inpainted_array + 1)
            np.testing.assert_array_equal(self.completed[0][0]['inpainted'], 51)


class InpaintHelperClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_real_helper_program_starts_and_reports_an_unknown_module(self) -> None:
        # The real bootstrap and package import, without loading a model.
        helper = InpaintHelper()
        errors = QSignalSpy(helper.error)
        exited = QSignalSpy(helper.exited)
        try:
            ident = helper.request('no-such-inpainter', {}, np.zeros((2, 2, 3), np.uint8),
                                   np.zeros((2, 2), np.uint8), {'load': 30, 'inpaint': 30})
            deadline = time.monotonic() + 60
            while not errors and not exited:
                self.assertLess(time.monotonic(), deadline, 'The helper program did not answer.')
                QTest.qWait(20)
            self.assertFalse(exited, '\n'.join(helper.recent_output))
            self.assertEqual(errors[0][0], ident)
            self.assertIn('no-such-inpainter', errors[0][1])
        finally:
            helper.kill()
            if helper.process is not None:
                helper.process.waitForFinished(5000)
            helper.deleteLater()


if __name__ == '__main__':
    unittest.main()
