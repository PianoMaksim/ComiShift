import copy
import os
import threading
import unittest
from types import SimpleNamespace
from typing import List
from unittest import mock
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtTest import QSignalSpy
from qtpy.QtWidgets import QApplication

from ballontranslator.modules.exceptions import LLMOutputLimitError, LLMUserActionRequiredError, ModuleRunError
from ballontranslator.modules.ocr.base import OCRBase
from ballontranslator.ui import module_manager
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.utils import global_callbacks, shared
from ballontranslator.utils.config import RunStatus, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class FakeModuleSignal:
    def connect(self, _slot):
        pass


class FakeTranslateThread:
    module_thread_stopped = FakeModuleSignal()
    finished = FakeModuleSignal()

    def __init__(self, translator):
        self.module = translator
        self.translator = translator
        self.pipeline_calls = []
        self.queued_page_keys = []
        self.finished_counter = 0

    def isRunning(self):
        return False

    def runTranslatePipeline(self, project, stop_event):
        self.pipeline_calls.append((project, stop_event))

    def push_pagekey_queue(self, page_key):
        self.queued_page_keys.append(page_key)


class UnavailableTranslator:
    def set_stop_event(self, stop_event):
        self.stop_event = stop_event

    def translate_textblk_lst(
        self,
        _blk_list,
        *,
        project=None,
        page_key=None,
        full_page=False,
    ):
        raise LLMUserActionRequiredError('Local module unavailable')


class SuccessfulTranslator:
    lang_source = 'English'
    lang_target = 'English'
    low_vram_mode = False

    def __init__(self):
        self.calls = []
        self.computational_intensive = False

    def is_computational_intensive(self):
        return self.computational_intensive

    def set_stop_event(self, stop_event):
        self.stop_event = stop_event

    def on_page_translation_finished(self, project, page_key):
        pass

    def translate_textblk_lst(
        self,
        blk_list,
        *,
        project=None,
        page_key=None,
        full_page=False,
    ):
        self.calls.append((blk_list, project, page_key, full_page))
        for block in blk_list:
            block.translation = 'ａ! hero'


class FailingTranslator(SuccessfulTranslator):
    def translate_textblk_lst(
        self,
        blk_list,
        *,
        project=None,
        page_key=None,
        full_page=False,
    ):
        self.calls.append((blk_list, project, page_key, full_page))
        raise RuntimeError('translation failed')


class OutputLimitedTranslator(SuccessfulTranslator):
    def on_page_translation_finished(self, project, page_key):
        raise LLMOutputLimitError('profile-1', 'Profile 1', 8192, 'low')


class FailingDetector:
    def detect(self, _img, _project):
        raise ModuleRunError('textdetector', 'failing', 'failed')


class FakeTextDetectThread:
    def __init__(self, detector):
        self.textdetector = detector


class UnavailableOCR(OCRBase):
    def _ocr_blk_list(self, _img, blk_list, *args, **kwargs):
        blk_list[0].text = ['partial text']
        raise LLMUserActionRequiredError('Local module unavailable')


class FailingRuntimeOCR(OCRBase):
    def _ocr_blk_list(self, _img, _blk_list, *args, **kwargs):
        raise RuntimeError('ocr failed')


class ReorderingOCR(OCRBase):
    def _ocr_blk_list(self, _img, blk_list, *args, **kwargs):
        for index, block in enumerate(blk_list):
            block.text = [f'text {index}']
        return list(reversed(blk_list))


class LegacySignatureOCR(OCRBase):
    def __init__(self) -> None:
        super().__init__()
        self.called = False

    def run_ocr(
        self,
        _img: np.ndarray,
        blk_list: List[TextBlock],
    ) -> List[TextBlock]:
        self.called = True
        return blk_list


class UnavailableInpainter:
    def inpaint(self, _img, _mask):
        raise LLMUserActionRequiredError('Local module unavailable')


class FailingInpainter:
    def inpaint(self, *_args) -> None:
        raise RuntimeError('inpainting failed')


class FakeOCRThread:
    def __init__(self, ocr):
        self.module = ocr
        self.ocr = ocr


class PipelineErrorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch.object(shared, 'HEADLESS', False))
        self.enterContext(mock.patch.object(shared, 'create_errdialog_in_mainthread'))

    def test_page_failure_message_includes_the_page(self):
        with mock.patch.object(
            shared,
            'create_errdialog_in_mainthread',
        ) as show_error:
            module_manager._create_page_error_dialog(
                RuntimeError('ocr failed'),
                'OCR Failed.',
                'PageFailureTest',
                'page-1',
            )

        self.assertIn('Page: page-1', show_error.call_args.args[0])

    def _assert_translation_stops(self, translator: UnavailableTranslator) -> None:
        thread = module_manager.ImgtransThread(None, None, FakeTranslateThread(translator), None)
        self.assertFalse(thread.isStopRequested())
        self.assertFalse(thread._translate_textblocks([]))
        self.assertTrue(thread.isStopRequested())
        self.assertIs(translator.stop_event, thread.stop_event)

    def test_unavailable_module_stops_imgtrans_thread(self) -> None:
        self._assert_translation_stops(UnavailableTranslator())

    def _assert_fatal_error_stops_pipeline(self, module: str, error: Exception) -> None:
        stop_event = threading.Event()
        thread = module_manager.ModuleThread(module, None)
        thread.pipeline_stop_event = stop_event

        def fail() -> None:
            raise error

        thread.job = fail
        thread.run()
        self.assertTrue(stop_event.is_set())

    def test_actionable_error_sets_pipeline_stop_event(self) -> None:
        self._assert_fatal_error_stops_pipeline('translator', LLMUserActionRequiredError('Local module unavailable'))

    def test_full_page_completion_reflects_translation_outcome(self) -> None:
        for worker in (module_manager.TranslateThread, module_manager.ImgtransThread):
            for translator_type, expected_success in ((SuccessfulTranslator, True), (FailingTranslator, False)):
                with self.subTest(thread=worker.__name__, translator=translator_type.__name__):
                    translator = translator_type()
                    page = [TextBlock(text=['source'], translation='old')]
                    project = ProjImgTrans()
                    project.pages = {'page-1': page}
                    project._image_info = {'page-1': {'finish_code': 0}}
                    project.mark_translation_finished('page-1', 'English')

                    with mock.patch.object(module_manager, 'create_error_dialog') as show_error:
                        if worker is module_manager.TranslateThread:
                            thread = worker()
                            thread.translator = translator
                            success = thread._translate_page(project, 'page-1')
                        else:
                            thread = worker(
                                SimpleNamespace(textdetector=None), FakeOCRThread(None),
                                FakeTranslateThread(translator), SimpleNamespace(inpainter=None),
                            )
                            success = thread._translate_full_page(project, 'page-1', page)

                    self.assertIs(success, expected_success)
                    self.assertEqual(len(translator.calls), 1)
                    blocks, owner, page_key, full_page = translator.calls[0]
                    self.assertEqual(len(blocks), 1)
                    self.assertIs(blocks[0], page[0])
                    self.assertIs(owner, project)
                    self.assertEqual(page_key, 'page-1')
                    self.assertIs(full_page, True)
                    info = project._image_info['page-1']
                    self.assertIs(bool(info['finish_code'] & RunStatus.FIN_TRANSLATE), expected_success)
                    if expected_success:
                        self.assertEqual(info['translation_target'], 'English')
                    else:
                        self.assertNotIn('translation_target', info)
                        self.assertIn('Page: page-1', show_error.call_args.args[1])

    def test_output_limit_dialog_stops_parallel_translation(self):
        translator = OutputLimitedTranslator()
        thread = module_manager.TranslateThread()
        thread.translator = translator
        thread.pipeline_stop_event = threading.Event()
        project = ProjImgTrans()
        project.pages = {
            'page-1': [TextBlock(text=['source'], translation='old')],
        }
        project._image_info = {'page-1': {'finish_code': 0}}

        with mock.patch(
            'ballontranslator.ui.module_manager.create_error_dialog',
        ) as show_error:
            success = thread._translate_page(project, 'page-1')

        self.assertFalse(success)
        self.assertTrue(thread.pipeline_stop_event.is_set())
        self.assertTrue(
            project._image_info['page-1']['finish_code']
            & RunStatus.FIN_TRANSLATE
        )
        self.assertIsInstance(show_error.call_args.args[0], LLMOutputLimitError)
        self.assertIn('increase Max Tokens', str(show_error.call_args.args[0]))

    def test_pipeline_translation_modes_share_the_expected_boundaries(self):
        """Headless runs this same router; there is no headless-only boundary."""
        old_stages = [pcfg.module.stage_enabled(index) for index in range(4)]
        try:
            for index in range(4):
                pcfg.module.set_stage_enabled(index, index == 2)

            for mode in ('parallel', 'direct', 'low-vram'):
                with self.subTest(mode=mode):
                    translator = SuccessfulTranslator()
                    translator.computational_intensive = mode == 'direct'
                    translator.low_vram_mode = mode == 'low-vram'
                    translate_thread = FakeTranslateThread(translator)
                    thread = module_manager.ImgtransThread(
                        SimpleNamespace(textdetector=None),
                        FakeOCRThread(None),
                        translate_thread,
                        SimpleNamespace(inpainter=None),
                    )
                    block = TextBlock(text=['source'], translation='old')
                    project = ProjImgTrans()
                    project.pages = {'page-1': [block]}
                    project._image_info = {'page-1': {'finish_code': 0}}
                    project.read_img = lambda _page: np.zeros(
                        (12, 12, 3),
                        dtype=np.uint8,
                    )
                    thread.imgtrans_proj = project
                    thread.pages_to_process = None
                    thread.process_idx_to_page_idx = {}

                    with mock.patch.object(
                        thread,
                        '_translate_full_page',
                        return_value=True,
                    ) as full_page, mock.patch(
                        'ballontranslator.ui.module_manager.unload_modules',
                    ):
                        thread._imgtrans_pipeline()

                    if mode == 'parallel':
                        self.assertEqual(
                            translate_thread.pipeline_calls,
                            [(project, thread.stop_event)],
                        )
                        self.assertEqual(
                            translate_thread.queued_page_keys,
                            ['page-1'],
                        )
                        full_page.assert_not_called()
                    else:
                        self.assertEqual(translate_thread.pipeline_calls, [])
                        self.assertEqual(translate_thread.queued_page_keys, [])
                        full_page.assert_called_once_with(
                            project,
                            'page-1',
                            [block],
                        )
        finally:
            for index, enabled in enumerate(old_stages):
                pcfg.module.set_stage_enabled(index, enabled)

    def test_selected_translation_refreshes_complete_page_target(self):
        for saved_target in ('English', '简体中文', None):
            with self.subTest(saved_target=saved_target):
                translator = SuccessfulTranslator()
                thread = module_manager.ImgtransThread(
                    None,
                    None,
                    FakeTranslateThread(translator),
                    None,
                )
                block = TextBlock(text=['source'], translation='old')
                project = ProjImgTrans()
                project.pages = {'page-1': [block]}
                project._image_info = {'page-1': {'finish_code': 0}}
                project.current_img = 'page-1'
                project.img_array = np.zeros((12, 12, 3), dtype=np.uint8)
                project.mask_array = None
                project.mark_translation_finished('page-1', 'English')
                if saved_target is None:
                    project._image_info['page-1'].pop('translation_target')
                else:
                    project._image_info['page-1'][
                        'translation_target'
                    ] = saved_target
                thread.imgtrans_proj = project

                run = module_manager.SelectionRun(project, -1, [0])
                thread._blktrans_pipeline(run)
                self.assertTrue(run.successful)
                self.assertIsNot(run.blocks[0], block)
                if run.history:
                    run.history.apply(project, True)

                info = project._image_info['page-1']
                self.assertEqual(block.translation, 'old')
                self.assertEqual(run.blocks[0].translation, 'ａ! hero')
                self.assertIsNot(run.project, project)
                self.assertEqual(
                    translator.calls,
                    [(run.blocks, run.project, 'page-1', False)],
                )
                self.assertTrue(info['finish_code'] & RunStatus.FIN_TRANSLATE)
                self.assertEqual(info['translation_target'], 'English')

    def test_selected_translation_marks_only_complete_page(self):
        for remaining_translation, expected_complete in (
            ('', False),
            ('done', True),
        ):
            with self.subTest(remaining_translation=remaining_translation):
                translator = SuccessfulTranslator()
                thread = module_manager.ImgtransThread(
                    None,
                    None,
                    FakeTranslateThread(translator),
                    None,
                )
                selected = TextBlock(text=['selected'])
                remaining = TextBlock(
                    text=['remaining'],
                    translation=remaining_translation,
                )
                empty_source = TextBlock(text=[''], translation='')
                project = ProjImgTrans()
                project.pages = {
                    'page-1': [selected, remaining, empty_source],
                }
                project._image_info = {'page-1': {'finish_code': 0}}
                project.current_img = 'page-1'
                project.img_array = np.zeros((12, 12, 3), dtype=np.uint8)
                project.mask_array = None
                thread.imgtrans_proj = project

                run = module_manager.SelectionRun(project, -1, [0])
                thread._blktrans_pipeline(run)
                self.assertTrue(run.successful)
                self.assertIsNot(run.blocks[0], selected)
                if run.history:
                    run.history.apply(project, True)

                info = project._image_info['page-1']
                self.assertIs(
                    bool(info['finish_code'] & RunStatus.FIN_TRANSLATE),
                    expected_complete,
                )
                if expected_complete:
                    self.assertEqual(info['translation_target'], 'English')
                else:
                    self.assertNotIn('translation_target', info)

    def test_detection_failure_still_invalidates_translation(self):
        block = TextBlock(text=['source'], translation='old')
        project = ProjImgTrans()
        project.pages = {'page-1': [block]}
        project._image_info = {'page-1': {'finish_code': 0}}
        project.read_img = lambda _page: np.zeros(
            (12, 12, 3),
            dtype=np.uint8,
        )
        project.mark_translation_finished('page-1', 'English')
        ocr_thread = SimpleNamespace(ocr=None)
        inpaint_thread = SimpleNamespace(inpainter=None)
        thread = module_manager.ImgtransThread(
            FakeTextDetectThread(FailingDetector()),
            ocr_thread,
            FakeTranslateThread(None),
            inpaint_thread,
        )
        thread.imgtrans_proj = project
        thread.process_idx_to_page_idx = {}
        old_stages = [pcfg.module.stage_enabled(index) for index in range(4)]
        try:
            for index in range(4):
                pcfg.module.set_stage_enabled(index, index == 0)
            with mock.patch(
                'ballontranslator.ui.module_manager.create_error_dialog',
            ) as show_error:
                thread._imgtrans_pipeline()
        finally:
            for index, enabled in enumerate(old_stages):
                pcfg.module.set_stage_enabled(index, enabled)

        info = project._image_info['page-1']
        self.assertFalse(info['finish_code'] & RunStatus.FIN_TRANSLATE)
        self.assertNotIn('translation_target', info)
        self.assertIn('Page: page-1', show_error.call_args.args[1])

    def test_ocr_and_inpaint_pipeline_failures_include_page_name(self) -> None:
        ocr = FailingRuntimeOCR()
        ocr.name = 'failing'
        cases = (
            (
                'ocr',
                1,
                FakeOCRThread(ocr),
                SimpleNamespace(inpainter=None),
            ),
            (
                'inpaint',
                3,
                FakeOCRThread(None),
                SimpleNamespace(inpainter=FailingInpainter()),
            ),
        )
        old_stages = [pcfg.module.stage_enabled(index) for index in range(4)]
        try:
            for name, stage_index, ocr_thread, inpaint_thread in cases:
                with self.subTest(stage=name):
                    project = ProjImgTrans()
                    project.pages = {
                        'page-1': [TextBlock(
                            xyxy=[0, 0, 10, 10], text=['old'],
                        )],
                    }
                    project._image_info = {
                        'page-1': {'finish_code': 0},
                    }
                    project.read_img = lambda _page: np.zeros(
                        (12, 12, 3),
                        dtype=np.uint8,
                    )
                    project.load_mask_by_imgname = lambda _page: np.ones(
                        (12, 12),
                        dtype=np.uint8,
                    )
                    thread = module_manager.ImgtransThread(
                        SimpleNamespace(textdetector=None),
                        ocr_thread,
                        FakeTranslateThread(None),
                        inpaint_thread,
                    )
                    thread.imgtrans_proj = project
                    thread.process_idx_to_page_idx = {}
                    for index in range(4):
                        pcfg.module.set_stage_enabled(
                            index,
                            index == stage_index,
                        )
                    with mock.patch(
                        'ballontranslator.ui.module_manager.create_error_dialog',
                    ) as show_error:
                        thread._imgtrans_pipeline()

                    self.assertIn(
                        'Page: page-1',
                        show_error.call_args.args[1],
                    )
        finally:
            for index, enabled in enumerate(old_stages):
                pcfg.module.set_stage_enabled(index, enabled)

    def _run_page_ocr(self, ocr: OCRBase, blocks: list[TextBlock], size: int) -> ProjImgTrans:
        project = ProjImgTrans()
        project.pages = {'page-1': blocks}
        project._image_info = {'page-1': {'finish_code': 0}}
        project.read_img = lambda _page: np.zeros((size, size, 3), dtype=np.uint8)
        thread = module_manager.ImgtransThread(
            SimpleNamespace(textdetector=None), FakeOCRThread(ocr),
            FakeTranslateThread(None), SimpleNamespace(inpainter=None),
        )
        thread.imgtrans_proj = project
        thread.process_idx_to_page_idx = {}
        old_stages = [pcfg.module.stage_enabled(index) for index in range(4)]
        with mock.patch.object(pcfg, 'restore_ocr_empty', False):
            try:
                for index in range(4):
                    pcfg.module.set_stage_enabled(index, index == 1)
                thread._imgtrans_pipeline()
            finally:
                for index, enabled in enumerate(old_stages):
                    pcfg.module.set_stage_enabled(index, enabled)
        return project

    def test_full_pipeline_commits_ocr_returned_block_order(self) -> None:
        first = TextBlock(xyxy=[0, 0, 4, 4])
        second = TextBlock(xyxy=[4, 0, 8, 4])
        ocr = ReorderingOCR()
        project = self._run_page_ocr(ocr, [first, second], 8)
        self.assertEqual(project.pages['page-1'], [second, first])

    def test_full_pipeline_preserves_legacy_ocr_call_signature(self) -> None:
        block = TextBlock(xyxy=[0, 0, 4, 4])
        ocr = LegacySignatureOCR()
        project = self._run_page_ocr(ocr, [block], 4)
        self.assertTrue(ocr.called)
        self.assertEqual(project.pages['page-1'], [block])

    def _assert_block_ocr_stops(self, ocr: OCRBase) -> None:
        thread = module_manager.ImgtransThread(None, FakeOCRThread(ocr), FakeTranslateThread(None), None)
        thread.imgtrans_proj = SimpleNamespace(
            img_array=np.zeros((12, 12, 3), dtype=np.uint8),
            mask_array=None,
        )
        block = TextBlock(xyxy=[0, 0, 10, 10], text=['old text'])
        thread.imgtrans_proj.current_img = 'page'
        thread.imgtrans_proj.pages = {'page': [block]}
        thread._blktrans_pipeline(module_manager.SelectionRun(thread.imgtrans_proj, 0, [0]))
        self.assertTrue(thread.isStopRequested())
        self.assertEqual(block.text, ['old text'])

    def test_unavailable_module_stops_ocr_block_pipeline(self) -> None:
        self._assert_block_ocr_stops(UnavailableOCR())
    def _assert_inpainting_stops(
        self, inpainter: UnavailableInpainter,
    ) -> None:
        stop_event = threading.Event()
        thread = module_manager.InpaintThread()
        thread.module = inpainter
        thread.pipeline_stop_event = stop_event
        thread._inpaint(
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.ones((2, 2), dtype=np.uint8),
        )
        self.assertTrue(stop_event.is_set())

    def test_unavailable_module_stops_inpaint_thread(self) -> None:
        self._assert_inpainting_stops(UnavailableInpainter())


class TranslationStopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.saved_module = copy.deepcopy(pcfg.module.__dict__)
        self.callback_patch = patch.dict(global_callbacks._REGISTERED_CALLBACKS, clear=True)
        self.callback_patch.start()
        self.addCleanup(self.callback_patch.stop)
        self.show_error = self.enterContext(patch.object(module_manager, 'create_error_dialog'))
        self.image = np.zeros((12, 12, 3), np.uint8)

    def tearDown(self) -> None:
        pcfg.module.__dict__.update(self.saved_module)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def _project(self) -> ProjImgTrans:
        project = ProjImgTrans()
        project.pages = {
            key: [TextBlock(xyxy=[1, 1, 10, 10], text=['source'])]
            for key in ('one', 'two')
        }
        project._image_info = {key: {'finish_code': 0} for key in project.pages}
        project.current_img = 'one'
        project.img_array = self.image
        project.mask_array = np.full((12, 12), 255, np.uint8)
        project.inpainted_array = self.image.copy()
        project.read_img = Mock(return_value=self.image)
        return project

    def _translator_thread(self, *, low_vram: bool = False) -> module_manager.TranslateThread:
        thread = module_manager.TranslateThread()
        thread.module = thread.translator = SimpleNamespace(
            lang_source='English', lang_target='English', low_vram_mode=low_vram,
            is_computational_intensive=Mock(return_value=True),
            delay=Mock(return_value=0), set_stop_event=Mock(),
            translate_textblk_lst=Mock(side_effect=LLMUserActionRequiredError('Local model unavailable')),
            on_page_translation_finished=Mock(),
        )
        self.addCleanup(thread.deleteLater)
        return thread

    def _pipeline(self, translator_thread: module_manager.TranslateThread) -> module_manager.ImgtransThread:
        thread = module_manager.ImgtransThread(
            SimpleNamespace(textdetector=None),
            SimpleNamespace(module=SimpleNamespace(run_ocr=Mock()), ocr=None),
            translator_thread,
            SimpleNamespace(inpainter=SimpleNamespace(inpaint=Mock())),
        )
        thread.imgtrans_proj = self._project()
        thread.process_idx_to_page_idx = {}
        self.addCleanup(thread.deleteLater)
        return thread

    def test_selected_blocks_stop_before_native_inpainting_after_translator_failure(self) -> None:
        translate = self._translator_thread()
        thread = self._pipeline(translate)
        finished = QSignalSpy(thread.finish_blktrans)
        thread._blktrans_pipeline(module_manager.SelectionRun(thread.imgtrans_proj, 2, [0]))
        self.assertTrue(thread.isStopRequested())
        thread.inpainter.inpaint.assert_not_called()
        self.assertTrue(finished)
        self.show_error.assert_called_once()
        self.assertIsInstance(self.show_error.call_args.args[0], LLMUserActionRequiredError)

    def test_serial_and_low_vram_runs_do_not_translate_next_page_or_count_failure(self) -> None:
        for index in range(4):
            pcfg.module.set_stage_enabled(index, index == 2)
        for low_vram in (False, True):
            with self.subTest(low_vram=low_vram):
                translate = self._translator_thread(low_vram=low_vram)
                thread = self._pipeline(translate)
                progress = QSignalSpy(thread.update_translate_progress)
                stopped = QSignalSpy(thread.pipeline_stopped)
                with patch.object(module_manager, 'unload_modules'):
                    thread._imgtrans_pipeline()
                self.assertTrue(thread.isStopRequested())
                self.assertEqual(thread.translate_counter, 0)
                self.assertEqual(len(progress), 0)
                self.assertEqual(len(stopped), 1)
                translate.translator.translate_textblk_lst.assert_called_once()
                self.assertEqual(translate.translator.translate_textblk_lst.call_args.kwargs['page_key'], 'one')
                for info in thread.imgtrans_proj._image_info.values():
                    self.assertFalse(info['finish_code'] & RunStatus.FIN_TRANSLATE)

    def test_parallel_translation_stops_without_counting_or_processing_queued_page(self) -> None:
        thread = self._translator_thread()
        thread.imgtrans_proj = self._project()
        thread.num_process_pages = 2
        thread.pipeline_stop_event = threading.Event()
        thread.pipeline_pagekey_queue = ['one', 'two']
        progress = QSignalSpy(thread.progress_changed)
        stopped = QSignalSpy(thread.module_thread_stopped)
        thread._run_translate_pipeline()
        self.assertTrue(thread.pipeline_stop_event.is_set())
        self.assertEqual(thread.finished_counter, 0)
        self.assertEqual(thread.pipeline_pagekey_queue, ['two'])
        self.assertEqual(len(progress), 0)
        self.assertEqual(len(stopped), 1)
        thread.translator.translate_textblk_lst.assert_called_once()

    def test_stopped_run_cannot_emit_success_before_workers_exit(self) -> None:
        manager = module_manager.ModuleManager(ProjImgTrans())
        self.addCleanup(manager.deleteLater)
        manager.imgtrans_thread = SimpleNamespace(isStopRequested=lambda: True)
        manager.progress_msgbox = SimpleNamespace(hide=Mock())
        finished = QSignalSpy(manager.imgtrans_pipeline_finished)
        with patch.object(manager, 'proj_finished', return_value=True):
            manager.finishImgtransPipeline()
        self.assertEqual(len(finished), 0)
        manager.on_imgtrans_thread_stopped()
        self.assertEqual(len(finished), 1)

    def test_headless_stop_finishes_pending_saves_and_exits_without_next_directory(self) -> None:
        window = SimpleNamespace(
            backup_blkstyles=[], module_manager=SimpleNamespace(
                imgtrans_thread=SimpleNamespace(isStopRequested=lambda: True),
            ),
            imsave_thread=SimpleNamespace(wait_for_saves=Mock(return_value=True), failed_paths=set()),
            app=SimpleNamespace(quit=Mock()), run_next_dir=Mock(),
        )
        window._finish_headless_saves = lambda: MainWindow._finish_headless_saves(window)
        with patch.object(shared, 'HEADLESS', True), patch.object(shared, 'args', SimpleNamespace(
            export_translation_txt=False, export_source_txt=False,
        )):
            MainWindow.on_imgtrans_pipeline_finished(window)
        # The queue is drained, not only the thread waited for: an image queued
        # while the writer was exiting would otherwise stay unwritten.
        window.imsave_thread.wait_for_saves.assert_called_once_with(None)
        window.app.quit.assert_called_once()
        window.run_next_dir.assert_not_called()


if __name__ == '__main__':
    unittest.main()
