"""Exercise the portable translation pass without a live server or any real chapters."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from PIL import Image

os.environ.setdefault('BT_PORTABLE_TOOLS', str(Path(__file__).resolve().parents[2] / 'tools'))
from ballontranslator.modules.translators.trans_llm import LLMTranslator
from ballontranslator.modules.translators.trans_local_novel import LocalSakura
from ballontranslator.ui import module_manager as mm, portable_queue
from ballontranslator.utils import shared
from ballontranslator.utils.config import RunStatus, _portable_choices
from ballontranslator.utils.portable_models import LOCAL_OLLAMA_URL
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock
import launch


class QueuedTranslationTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.names = ['01.png', '02.png', '03.png']
        (self.folder / 'mask').mkdir()
        for name in self.names:
            img = Image.new('RGB', (12, 12))
            img.save(self.folder / name)
            img.save(self.folder / 'mask' / name)
        self.project = project = ProjImgTrans(str(self.folder))
        for name in self.names:
            project.set_page_progress(name, RunStatus.FIN_DET | RunStatus.FIN_OCR)
            project.pages[name] = [TextBlock(text=['朝'])]
        project.pages[self.names[0]] = [TextBlock(text=['．．．？']), TextBlock(text=['．．．ッ'])]
        project.pages[self.names[2]] = [TextBlock(text=['……！'])]
        project.save()
        launch.write(self.folder / launch.MARKER, {'complete': True})
        self.enterContext(patch.dict(os.environ, BT_STAGE_PAGES='test-pages.json', OLLAMA_HOST=LOCAL_OLLAMA_URL))
        self.enterContext(patch.object(shared, 'HEADLESS', True))
        self.enterContext(patch.multiple(mm.cfg_module, enable_detect=False, enable_translate=True,
                                         enable_ocr=False, enable_inpaint=False))
        self.enterContext(patch.object(mm.pcfg, 'tidy_manga_punctuation', True))
        translator = mm.TranslateThread()
        translator.translator = LocalSakura('日本語', '简体中文')
        self.worker = mm.ImgtransThread(SimpleNamespace(), SimpleNamespace(), translator, SimpleNamespace())
        self.worker.imgtrans_proj = project
        self.processed = []
        self.worker.update_translate_progress.connect(self.processed.append)
        self.report = self.enterContext(patch.object(mm, 'create_error_dialog'))
        self.generate = self.enterContext(patch.object(translator.translator, '_generate'))
        self.prepare = self.enterContext(patch.object(portable_queue, 'prepare_stage', return_value=([], {})))

    def run_pages(self, replies, pages=None):
        self.worker.pages_to_process = pages or self.names
        self.worker.process_idx_to_page_idx = {}
        self.generate.side_effect = replies
        self.worker._imgtrans_pipeline()
        self.project.save()

    @staticmethod
    def reply(text):
        return {'response': text, 'done': True, 'done_reason': 'stop'}

    def test_bad_box_does_not_hold_following_pages_or_replace_prior_results(self):
        first, second, third = self.names
        self.run_pages([self.reply(''), self.reply('早晨')])
        self.assertFalse(self.worker.isStopRequested())
        self.assertEqual(self.processed, [1, 2, 3])
        self.report.assert_not_called()
        self.assertEqual(self.generate.call_count, 2)
        # One page is atomic. Even the punctuation bypass on its first box must wait.
        self.assertEqual([b.translation for b in self.project.pages[first]], ['', ''])
        self.assertEqual(self.project.pages[second][0].translation, '早晨')
        self.assertEqual(self.project.pages[third][0].translation, '…！')
        self.assertEqual(launch.pending(self.folder, 8, {}), [first])
        reloaded = ProjImgTrans(str(self.folder))
        self.assertFalse(reloaded.get_page_progress(first, 8))
        self.assertTrue(reloaded.get_page_progress(second, 8))
        status = launch.chapter_status(self.folder, {})
        self.assertEqual(status['review'], [first])
        self.assertEqual(len(status['checks']), 1)
        self.assertEqual(status['checks'][0][:2], (first, 2))
        self.assertIn('翻译失败', status['checks'][0][2])
        self.assertNotIn('ッ', str(status['checks']))
        plan = portable_queue.plan_next_stage(self.folder, {}, set(), (8, self.names))
        self.assertEqual(plan['skip'], {first})
        self.assertEqual(plan['names'], [second, third])
        self.assertEqual(plan['index'], 3)
        # After the other two pages are published, a retry touches only the failed page.
        for subdir in ('inpainted', 'result'):
            (self.folder / subdir).mkdir(exist_ok=True)
            for n in (second, third):
                Image.new('L', (12, 12)).save(self.folder / subdir / n)
                self.project.update_page_progress(n, 4)
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['resume'], [first])
        with patch.object(portable_queue, 'read', return_value={}):
            retry = portable_queue.plan_next_stage(self.folder, None, set(), None)
        self.assertEqual((retry['index'], retry['names']), (2, [first]))
        self.run_pages([self.reply('啊！')], retry['names'])
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertNotIn('translation_failure', launch.checked_project(self.folder)[1][first])
        self.assertEqual(self.project.pages[second][0].translation, '早晨')
        self.assertEqual(launch.pending(self.folder, 4, {}), [first])

    def test_saved_failure_follows_dialogue_after_deleting_an_earlier_box(self):
        first = self.names[0]
        self.run_pages([self.reply('')], [first])
        page, box, reason = launch.chapter_status(self.folder, {})['checks'][0]
        self.assertEqual((page, box), (first, 2))
        project = ProjImgTrans(str(self.folder))
        project.pages[first].pop(0)
        project.save()
        status = launch.chapter_status(self.folder, {})
        self.assertEqual(status['checks'], [(first, 1, reason)])
        self.assertIn(first, status['resume'])
        project.pages[first][0].translation = '啊！'
        project.save()
        self.assertNotIn((first, 1, reason), launch.chapter_status(self.folder, {})['checks'])

    def test_reordered_failure_requires_a_unique_dialogue_match(self):
        first = self.names[0]
        self.run_pages([self.reply('')], [first])
        blocks = self.project.pages[first]
        blocks.reverse()
        self.project.save()
        checks = launch.chapter_status(self.folder, {})['checks']
        self.assertEqual([item[:2] for item in checks], [(first, 1)])
        blocks.append(TextBlock(text=list(blocks[0].text)))
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])

    def test_changed_original_and_malformed_notes_do_not_point_to_the_wrong_box(self):
        first = self.names[0]
        self.run_pages([self.reply('两个\n回答')], [first])
        data, info = launch.checked_project(self.folder)
        self.assertEqual(launch.translation_problem(data[first], info[first])[0], 2)
        data[first][1]['text'] = ['已修正']
        self.assertIsNone(launch.translation_problem(data[first], info[first]))
        for note in (None, 'bad', {'box': True, 'reason': 'x'}, {'box': 9, 'reason': 'x'},
                     {'box': 1, 'reason': 'x'}, {'box': 0, 'reason': []}):
            self.assertIsNone(launch.translation_problem(data[first], {'translation_failure': note}))

    def test_not_yet_translated_is_not_a_manual_check_but_ocr_gaps_are(self):
        first, second, third = self.names
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.project.pages[first][0].translation = '人工保留'
        self.project.pages[second][0].text = []
        self.project.set_page_progress(third, 1)
        self.project.pages[third][0].text = []
        self.project.save()
        status = launch.chapter_status(self.folder, {})
        self.assertNotIn(first, status['resume'])
        self.assertEqual(status['checks'], [(first, 2, '缺原文或译文'), (second, 1, '缺原文或译文')])

    def _qwen(self):
        self.enterContext(patch.multiple(mm.cfg_module, translator='LLMTranslator', llm_profiles=[],
                                         translator_llm_id='', llm_translate_vision=False,
                                         llm_translate_summary_memory=False))
        _portable_choices(mm.pcfg, stage=True)
        translator = LLMTranslator('日本語', '简体中文')
        self.worker.translate_thread.translator = translator
        self.enterContext(patch.object(translator, '_wait'))
        return translator

    def _queued_qwen(self):
        return self.enterContext(patch.object(self._qwen(), '_request_translation'))

    def _http_qwen(self, *responses):
        # Keep the real SDK's response parsing and error types. No socket or SDK retry delays.
        self.enterContext(patch.dict(os.environ, OLLAMA_CONTEXT_LENGTH='4096'))
        translator = self._qwen()
        respond = Mock(side_effect=responses)
        client = self.enterContext(httpx.Client(transport=httpx.MockTransport(respond)))
        self.enterContext(patch.object(translator, '_http_client', return_value=client))
        translator._initialize_client(translator.profile).max_retries = 0
        return respond

    @staticmethod
    def _completion(content, finish='stop'):
        return httpx.Response(200, json={'choices': [{'index': 0, 'finish_reason': finish,
                                                    'message': {'role': 'assistant', 'content': content}}]})

    def _run_qwen_queue(self):
        thread = self.worker.translate_thread
        thread.initImgtransPipeline(self.project, self.worker.stop_event)
        thread.num_process_pages = len(self.names)
        thread.progress_changed.connect(self.processed.append)
        for name in self.names:
            thread.push_pagekey_queue(name)
        thread._run_translate_pipeline()
        self.project.save()

    def test_qwen_output_limit_splits_before_skipping_only_the_failed_page(self):
        first, second, third = self.names
        blocks = self.project.pages[first]
        blocks.append(TextBlock(text=['夕方']))
        too_long = self._completion('截断内容', 'length')
        request = self._http_qwen(too_long, self._completion('{"1":"啊！"}'),
                                  self._completion('未完', 'length'), self._completion('{"1":"早晨"}'))
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 4)
        self.assertFalse(self.worker.isStopRequested())
        self.assertEqual(self.processed, [1, 2, 3])
        self.report.assert_not_called()
        self.assertEqual([b.translation for b in blocks], ['', '', ''])
        self.assertEqual(self.project.pages[second][0].translation, '早晨')
        self.assertEqual(self.project.pages[third][0].translation, '…！')
        status = launch.chapter_status(self.folder, {})
        self.assertEqual([item[:2] for item in status['checks']], [(first, 3)])
        self.assertIn('输出上限', status['checks'][0][2])
        self.assertNotIn('未完', status['checks'][0][2])
        self.assertIn(first, status['resume'])
        # A retry containing only this page should identify the problem too.
        with self.assertRaisesRegex(RuntimeError, r'01\.png.*第 3 框.*输出上限'):
            portable_queue.plan_next_stage(self.folder, {}, set(), (8, [first]))
        self._http_qwen(self._completion('{"1":"啊！","2":"傍晚"}'))
        self.assertTrue(self.worker._translate_full_page(self.project, first, blocks))
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertEqual([b.translation for b in blocks], ['…？', '啊！', '傍晚'])

    def test_qwen_overflow_preserves_existing_manual_translation_and_protection(self):
        first = self.names[0]
        blocks = self.project.pages[first]
        blocks[1].translation = '原有译文'
        self._http_qwen(self._completion('未完', 'length'))
        self.assertFalse(self.worker._translate_full_page(self.project, first, blocks))
        self.assertFalse(self.worker.isStopRequested())
        self.project.save()
        status = launch.chapter_status(self.folder, {})
        self.assertNotIn(first, status['resume'])
        self.assertTrue(any(name == first and box == 2 and '输出上限' in text
                            for name, box, text in status['checks']))
        self.assertEqual(ProjImgTrans(str(self.folder)).pages[first][1].translation, '原有译文')

    def test_qwen_optional_recheck_output_limit_keeps_complete_first_reply(self):
        request = self._http_qwen(self._completion('{"1":["，","过河"],"2":"夜"}'),
                                  self._completion('未完', 'length'))
        translator = self.worker.translate_thread.translator
        self.assertEqual(translator.translate(['朝', '夜', '川'], groups=[0, 1, 0]), ['，', '夜', '过河'])
        self.assertEqual(request.call_count, 2)

    def test_qwen_joined_overflow_reports_the_page_and_editor_still_raises_output_limit(self):
        from ballontranslator.modules.exceptions import LLMOutputLimitError, PageTranslationError
        self._http_qwen(self._completion('未完', 'length'), self._completion('未完', 'length'))
        translator = self.worker.translate_thread.translator
        with self.assertRaises(PageTranslationError) as error:
            translator.translate(['朝', '夜'], groups=[1, 1])
        self.assertEqual(error.exception.box, 0)
        with patch.dict(os.environ, BT_STAGE_PAGES=''), self.assertRaises(LLMOutputLimitError):
            translator.translate(['朝', '夜'], groups=[1, 1])

    def test_qwen_repeat_splits_preserving_punctuation_then_publishes_complete_page(self):
        first = self.names[0]
        blocks = self.project.pages[first]
        blocks.append(TextBlock(text=['川']))
        request = self._http_qwen(
            httpx.Response(500, json={'error': {'message': 'prediction aborted, token repeat limit reached'}}),
            self._completion('{"1":"啊！"}'), self._completion('{"1":"河"}'))
        self.assertTrue(self.worker._translate_full_page(self.project, first, blocks))
        self.assertEqual(request.call_count, 3)
        self.assertEqual([b.translation for b in blocks], ['…？', '啊！', '河'])
        self.assertFalse(self.worker.isStopRequested())

    def test_qwen_persistent_repeat_records_the_original_box_and_continues(self):
        first, second, third = self.names
        blocks = self.project.pages[first]
        blocks.append(TextBlock(text=['川']))
        request = self._http_qwen(
            httpx.Response(500, json={'error': 'prediction aborted, token repeat limit reached'}),
            self._completion('{"1":"啊！"}'),
            httpx.Response(500, json={'error': {'message': 'private detail, TOKEN REPEAT LIMIT REACHED'}}),
            self._completion('{"1":"早晨"}'))
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 4)
        self.assertEqual(self.processed, [1, 2, 3])
        self.assertFalse(self.worker.isStopRequested())
        self.report.assert_not_called()
        self.assertEqual([b.translation for b in blocks], ['', '', ''])
        self.assertEqual(self.project.pages[second][0].translation, '早晨')
        self.assertEqual(self.project.pages[third][0].translation, '…！')
        status = launch.chapter_status(self.folder, {})
        self.assertEqual([entry[:2] for entry in status['checks']], [(first, 3)])
        reason = status['checks'][0][2]
        self.assertIn('Qwen', reason)
        self.assertIn('重复', reason)
        self.assertNotIn('private detail', reason)
        self.assertIn(first, status['resume'])
        self._http_qwen(self._completion('{"1":"啊！","2":"河"}'))
        self.assertTrue(self.worker._translate_full_page(self.project, first, blocks))
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])

    def test_qwen_repeat_does_not_split_joined_bubbles_or_lose_first_reply_on_recheck(self):
        from ballontranslator.modules.exceptions import PageTranslationError
        request = self._http_qwen(
            httpx.Response(500, json={'error': {'message': 'token repeat limit reached'}}),
            self._completion('{"1":["，","过河"],"2":"夜"}'),
            httpx.Response(500, json={'error': {'message': 'token repeat limit reached'}}))
        translator = self.worker.translate_thread.translator
        with self.assertRaisesRegex(PageTranslationError, '重复') as error:
            translator.translate(['朝', '夜'], groups=[1, 1])
        self.assertEqual(error.exception.box, 0)
        self.assertEqual(translator.translate(['朝', '夜', '川'], groups=[0, 1, 0]), ['，', '夜', '过河'])
        self.assertEqual(request.call_count, 3)

    def test_qwen_repeat_marker_outside_the_error_message_does_not_hide_service_failure(self):
        request = self._http_qwen(httpx.Response(500, json={
            'error': {'message': 'model runner failed', 'details': 'token repeat limit reached'}}))
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 1)
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])

    def test_qwen_pause_during_repeat_response_leaves_no_failure_or_service_error(self):
        def pause(_request):
            self.worker.requestStop()
            return httpx.Response(500, json={'error': {'message': 'token repeat limit reached'}})

        request = self._http_qwen()
        request.side_effect = pause
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 1)
        self.assertEqual(self.processed, [])
        self.report.assert_not_called()
        self.assertFalse(self.worker.translate_thread.service_failed)
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertEqual(launch.pending(self.folder, 8, {}), self.names)

    def test_qwen_parse_failure_in_second_chunk_keeps_original_box_number(self):
        first = self.names[0]
        blocks = self.project.pages[first]
        blocks.extend([TextBlock(text=['']), TextBlock(text=['夕方'])])
        request = self._queued_qwen()
        from ballontranslator.modules.exceptions import LLMOutputLimitError
        attempts = self.worker.translate_thread.translator.get_param_value('retry attempts')
        request.side_effect = [LLMOutputLimitError('local', 'Qwen', 1024, 'low'),
                               '{"1":"啊！"}'] + ['{"9":"错位"}'] * attempts
        with patch.dict(os.environ, OLLAMA_CONTEXT_LENGTH='4096'):
            self.assertFalse(self.worker._translate_full_page(self.project, first, blocks))
        self.project.save()
        self.assertEqual(request.call_count, attempts + 2)
        note = launch.checked_project(self.folder)[1][first]['translation_failure']
        self.assertEqual(note['box'], 4)
        self.assertIn('编号', note['reason'])
        self.assertTrue(all(not b.translation for b in blocks))

    def test_qwen_context_limit_is_a_page_problem_even_when_reported_as_http_400(self):
        request = self._http_qwen(httpx.Response(400, json={'error': {'code': 'context_length_exceeded'}}),
                                  self._completion('{"1":"早晨"}'))
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 2)
        self.assertFalse(self.worker.isStopRequested())
        checks = launch.chapter_status(self.folder, {})['checks']
        self.assertEqual([item[:2] for item in checks], [(self.names[0], 2)])
        self.assertIn('上下文', checks[0][2])
        self.assertEqual(self.project.pages[self.names[1]][0].translation, '早晨')

    def test_qwen_unreachable_service_stops_before_next_page(self):
        request = self._http_qwen(httpx.ConnectError('offline'))
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 1)
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(self.processed, [])
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertEqual(launch.pending(self.folder, 8, {}), self.names)
        self.assertIn('Ollama', str(self.report.call_args.args[0]))

    def test_qwen_missing_model_stops_after_preserving_an_earlier_success(self):
        request = self._http_qwen(self._completion('{"1":"啊！"}'),
                                  httpx.Response(404, json={'error': {'message': 'model not found'}}))
        self._run_qwen_queue()
        self.assertEqual(request.call_count, 2)
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(self.processed, [1])
        self.assertEqual(launch.pending(self.folder, 8, {}), self.names[1:])
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertIn('模型', str(self.report.call_args.args[0]))
        # The queue subprocess must tell its parent why it stopped, even after a success.
        from ballontranslator.ui.mainwindow import MainWindow
        window = SimpleNamespace(backup_blkstyles=[], module_manager=SimpleNamespace(imgtrans_thread=self.worker),
                                 app=Mock(), _finish_headless_saves=Mock(), run_next_dir=Mock())
        with patch.object(shared, 'args', SimpleNamespace(export_translation_txt=False,
                                                         export_source_txt=False), create=True):
            MainWindow.on_imgtrans_pipeline_finished(window)
        window._finish_headless_saves.assert_called_once()
        window.app.exit.assert_called_once_with(portable_queue.TRANSLATION_BLOCKED_EXIT)
        window.run_next_dir.assert_not_called()

    def test_qwen_server_error_in_serial_queue_stops_without_content_warning(self):
        request = self._http_qwen(httpx.Response(500, json={'error': {'message': 'private detail'}}))
        first = self.names[0]
        self.assertFalse(self.worker._translate_full_page(self.project, first, self.project.pages[first]))
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(request.call_count, 1)
        self.assertNotIn('private detail', str(self.report.call_args.args[0]))
        self.assertTrue(self.worker.translate_thread.service_failed)
        self.worker.clearStopRequest()
        self.assertFalse(self.worker.translate_thread.service_failed)
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])

    def test_qwen_wrong_ids_leave_a_saved_warning_and_allow_retry(self):
        request = self._queued_qwen()
        first, second = self.names[:2]
        thread = self.worker.translate_thread
        request.return_value = '{"9":"错位的回复"}'
        self.assertFalse(thread._translate_page(self.project, first))
        self.assertEqual(request.call_count, thread.translator.get_param_value('retry attempts'))
        self.assertFalse(self.worker.isStopRequested())
        request.return_value = '{"1":"早晨"}'
        self.assertTrue(thread._translate_page(self.project, second))
        self.project.save()
        status = launch.chapter_status(self.folder, {})
        self.assertEqual([item[:2] for item in status['checks']], [(first, 2)])
        self.assertIn('翻译失败', status['checks'][0][2])
        self.assertIn('编号', status['checks'][0][2])
        self.assertNotIn('错位的回复', status['checks'][0][2])
        self.assertIn(first, status['resume'])
        self.assertEqual(self.project.pages[second][0].translation, '早晨')
        self.assertTrue(all(not b.translation for b in self.project.pages[first]))
        request.return_value = '{"1":"啊！"}'
        self.assertTrue(thread._translate_page(self.project, first))
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertEqual(self.project.pages[first][0].translation, '…？')

    def test_qwen_bad_json_in_serial_queue_reports_page_without_guessing_a_box(self):
        request = self._queued_qwen()
        first = self.names[0]
        blocks = self.project.pages[first]
        blocks.append(TextBlock(text=['夕方']))
        request.return_value = 'not json'
        self.assertFalse(self.worker._translate_full_page(self.project, first, blocks))
        self.project.save()
        checks = launch.chapter_status(self.folder, {})['checks']
        self.assertEqual([item[:2] for item in checks], [(first, 0)])
        self.assertIn('翻译失败', checks[0][2])
        self.assertIn('格式异常', checks[0][2])
        self.assertFalse(self.worker.isStopRequested())
        self.assertTrue(all(not b.translation for b in blocks))

    def test_qwen_service_failure_after_a_parse_retry_still_stops_the_queue(self):
        from ballontranslator.modules.exceptions import LLMUserActionRequiredError
        request = self._queued_qwen()
        request.side_effect = ['not json', LLMUserActionRequiredError('服务不可用')]
        first = self.names[0]
        self.assertFalse(self.worker._translate_full_page(self.project, first, self.project.pages[first]))
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(request.call_count, 2)
        self.project.save()
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])

    def test_service_error_stops_stage_and_does_not_produce_a_content_warning(self):
        from ballontranslator.modules.exceptions import LLMUserActionRequiredError
        self.run_pages([LLMUserActionRequiredError('服务不可用')])
        self.assertTrue(self.worker.isStopRequested())
        self.report.assert_called_once()
        self.assertEqual(self.processed, [])
        self.assertEqual(self.generate.call_count, 1)
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])
        self.assertEqual(launch.pending(self.folder, 8, {}), self.names)
