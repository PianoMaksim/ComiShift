import base64
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock

from PIL import Image

from ballontranslator.modules import TRANSLATORS
from ballontranslator.modules.exceptions import LLMRequestStopped, LLMUserActionRequiredError, PageTranslationError
from ballontranslator.modules.translators.portable_compare import prepare_page, translate_box, translate_snapshot
from ballontranslator.modules.translators.trans_local_novel import LocalGalTransl, LocalSakura
from ballontranslator.utils.config import RunStatus, pcfg
from ballontranslator.utils.llm_profiles import default_profile
from ballontranslator.utils.portable_models import QWEN_PROFILE
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


def completion(text, reason='stop'):
    return {'done': True, 'done_reason': reason, 'response': text}


def ollama_reply(status: int, payload: dict) -> mock.Mock:
    reply = mock.Mock(status_code=status)
    reply.json.return_value = payload
    return reply


def repeat_reply() -> mock.Mock:
    return ollama_reply(500, {'error': 'prediction aborted, token repeat limit reached'})


class LocalNovelTranslationTest(TestCase):
    def setUp(self) -> None:
        # Use the runner's closed port even in standalone runs. Responses are mocked.
        self.enterContext(mock.patch.dict(os.environ, OLLAMA_HOST='127.0.0.1:1'))
        self.enterContext(mock.patch(
            'ballontranslator.modules.translators.trans_local_novel.LOCAL_OLLAMA_URL', 'http://127.0.0.1:1',
        ))

    def test_comparison_uses_configured_profile_and_requested_page_image(self):
        profile = default_profile('OpenAI')
        profile.id = QWEN_PROFILE
        profile.model = 'test-vision'
        profile.model_options = [profile.model]
        profile.base_url = 'http://example.invalid:5678/custom/v1'
        profile.support_vision = True
        with TemporaryDirectory() as directory:
            path = Path(directory)
            Image.new('RGB', (8, 8)).save(path / '001.png')
            Image.new('RGB', (21, 13), 'white').save(path / '002.png')
            project = ProjImgTrans(directory)
            project.pages['002.png'] = [TextBlock(text=['古い原文'], translation='原稿')]
            project.save()
            saved = Path(project.proj_path).read_bytes()
            snapshot = prepare_page(directory, '002.png', (TextBlock(text=['校正済み']),))
            with mock.patch.multiple(pcfg.module, llm_profiles=[profile], llm_translate_vision=True,
                                     llm_translate_summary_memory=True), \
                    mock.patch.object(TRANSLATORS.resolve_module('LLMTranslator'), '_request_translation',
                                      return_value='{"translations":{"1":"已校正"},"page_summary":"场景"}') as request:
                self.assertEqual(translate_snapshot('LLMTranslator', snapshot, Event()), ['已校正'])
            used_profile, messages = request.call_args.args
            self.assertEqual((used_profile.model, used_profile.base_url), (profile.model, profile.base_url))
            self.assertTrue(request.call_args.kwargs['summary_enabled'])
            image = next(part for part in messages[-1]['content'] if part['type'] == 'image_url')
            with Image.open(BytesIO(base64.b64decode(image['image_url']['url'].split(',', 1)[1]))) as decoded:
                self.assertEqual(decoded.size, (21, 13))
            self.assertIsNone(snapshot.get_llm_visual_summary('002.png'))
            self.assertFalse(snapshot.pages['002.png'][0].translation)
            self.assertEqual(Path(project.proj_path).read_bytes(), saved)

    def test_comparison_uses_unsaved_ocr_without_touching_the_project(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            Image.new('RGB', (8, 8)).save(path / '001.png')
            project = ProjImgTrans(directory)
            project.pages['001.png'] = [TextBlock(text=['昔'], translation='已经手改过的译文')]
            project.save()
            project_file = Path(project.proj_path)
            saved = project_file.read_bytes()
            sources = ('校正した台詞', '', 'こんにちは')
            snapshot = prepare_page(directory, '001.png', tuple(TextBlock(text=[source]) for source in sources))
            for cls, key, answer in ((LocalSakura, 'LocalSakura', '甲'), (LocalGalTransl, 'LocalGalTransl', '乙')):
                with mock.patch.object(cls, '_generate', return_value=completion(answer + '\n你好')) as request:
                    self.assertEqual(translate_snapshot(key, snapshot, Event()), [answer, '', '你好'])
                    self.assertIn(sources[0], request.call_args.args[-1])
                    self.assertNotIn('已经手改过的译文', request.call_args.args[-1])
                self.assertTrue(all(not block.translation for block in snapshot.pages['001.png']))
            self.assertEqual(project_file.read_bytes(), saved)

    def test_native_requests_use_active_chapter_history_and_terms(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for name in ('001.png', '002.png', '003.png'):
                Image.new('RGB', (10, 10)).save(path / name)
            project = ProjImgTrans(directory)
            for name, source, target in [
                ('001.png', '以前の台詞', '前一页译文'),
                ('002.png', '桜井さん', '原来的译文'),
                ('003.png', '後の台詞', '后一页译文'),
            ]:
                project.pages[name] = [TextBlock(text=[source], translation=target)]
                project.mark_translation_finished(name, '简体中文')
            (path / '术语表.txt').write_text('桜井->樱井\n花子->花子姐\n', encoding='utf-8')
            for key, model in [('LocalSakura', 'sakura-local:7b-iq4-xs'), ('LocalGalTransl', 'galtransl-local:4b-q6-k')]:
                with self.subTest(key=key):
                    translator = TRANSLATORS.resolve_module(key)('日本語', '简体中文')
                    with mock.patch.object(pcfg.module, 'llm_translate_context', 'history'), \
                            mock.patch('requests.Session.post') as post:
                        post.return_value.json.return_value = completion('樱井小姐')
                        post.return_value.status_code = 200
                        translator.translate_textblk_lst(project.pages['002.png'], project=project, page_key='002.png')
                    payload = post.call_args.kwargs['json']
                    prompt = payload['prompt']
                    self.assertTrue(payload['raw'])
                    self.assertEqual(payload['model'], model)
                    self.assertNotIn('format', payload)
                    self.assertIn('桜井->樱井', prompt)
                    self.assertIn('前一页译文', prompt)
                    self.assertNotIn('后一页译文', prompt)
                    self.assertNotIn('樱井小姐', prompt)
                    self.assertNotIn('原来的译文', prompt)
                    self.assertNotIn('花子姐', prompt)
                    self.assertEqual(project.pages['002.png'][0].translation, '樱井小姐')
                    if key == 'LocalSakura':
                        self.assertIn('以前の台詞', prompt)
                        self.assertIn('将下面的日文文本根据对应关系和备注翻译成中文：桜井さん', prompt)
                    else:
                        self.assertIn('历史翻译：前一页译文', prompt)
                        self.assertIn('根据以上术语表的对应关系和备注，结合历史剧情和上下文', prompt)

    def test_history_crosses_kept_artwork_but_stops_at_a_missing_translation(self):
        with TemporaryDirectory() as directory:
            for name in ('1.png', '2.png', '3.png', '4.png'):
                Image.new('RGB', (10, 10)).save(Path(directory) / name)
            project = ProjImgTrans(directory)
            project.pages['1.png'] = [TextBlock(text=['雨'], translation='下雨')]
            project.pages['2.png'] = [TextBlock(text=['♪'], keep_original=True)]
            art = TextBlock(text=['！？'], keep_original=True)
            project.pages['3.png'] = [art, TextBlock(text=['晴れ'], translation='晴天')]
            for name in ('1.png', '2.png', '3.png'):
                project.mark_translation_finished(name, '简体中文')
            for cls in (LocalSakura, LocalGalTransl):
                with self.subTest(cls=cls), mock.patch.object(pcfg.module, 'llm_translate_context', 'history'):
                    model = cls('日本語', '简体中文')
                    self.assertEqual(model._history(project, '4.png'), [('雨', '下雨'), ('晴れ', '晴天')])
                    with mock.patch.object(art, 'keep_original', False):
                        self.assertEqual(model._history(project, '4.png'), [])

    def test_one_box_is_translated_again_with_an_unsaved_glossary_and_nothing_is_written(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for name in ('001.png', '002.png'):
                Image.new('RGB', (10, 10)).save(path / name)
            project = ProjImgTrans(directory)
            project.pages['001.png'] = [TextBlock(text=['以前の台詞'], translation='前一页译文')]
            project.pages['002.png'] = [TextBlock(text=['はい'], translation='好'),
                                        TextBlock(text=['夢子さん'], translation='梦子小姐')]
            for name in project.pages:
                project.mark_translation_finished(name, '简体中文')
            project.save()
            glossary = path / '术语表.txt'
            glossary.write_text('夢子->梦子\n', encoding='utf-8')
            saved = {file: file.read_bytes() for file in (Path(project.proj_path), glossary)}
            listing = sorted(path.rglob('*'))
            folder = Path(project.proj_path).parent
            with mock.patch.multiple(pcfg.module, translator='LocalSakura', llm_translate_context='history'), \
                    mock.patch('requests.Session.post') as post:
                post.return_value.json.return_value = completion('由梅子小姐')
                post.return_value.status_code = 200
                self.assertEqual(translate_box(folder, '002.png', 2, '夢子->由梅子 #人名\n', Event()), '由梅子小姐')
                prompt = post.call_args.kwargs['json']['prompt']
                with self.assertRaisesRegex(ValueError, '第 3 个文字框'):
                    translate_box(folder, '002.png', 3, '', Event())
            self.assertIn('夢子->由梅子', prompt)
            self.assertNotIn('夢子->梦子', prompt)
            self.assertIn('以前の台詞', prompt)
            self.assertIn('夢子さん', prompt)
            self.assertNotIn('梦子小姐', prompt)
            self.assertEqual(post.call_count, 1)
            self.assertEqual({file: file.read_bytes() for file in saved}, saved)
            self.assertEqual(sorted(path.rglob('*')), listing)

    def test_retries_truncated_group_without_mixing_bubbles(self):
        translator = LocalGalTransl('日本語', '简体中文')
        with mock.patch.object(translator, '_generate', side_effect=[
                completion('不完整', 'length'), completion('甲'), completion('乙\n丙')]) as call:
            result = translator.translate(['一\n二', '三'])
        self.assertEqual(call.call_count, 3)
        self.assertEqual(result, ['甲\n乙', '丙'])

    def test_splits_an_ollama_repeat_error_preserving_bubble_boundaries(self):
        for cls, prefix in ((LocalSakura, '将下面的日文文本翻译成中文：'),
                            (LocalGalTransl, '将下面的文本从日文翻译成简体中文：\n')):
            with self.subTest(cls=cls), mock.patch('requests.Session.post', side_effect=[
                ollama_reply(500, {'error': 'token repeat limit reached'}),
                ollama_reply(200, completion('甲')), ollama_reply(200, completion('乙\n丙')),
            ]) as post:
                result = cls('日本語', '简体中文').translate(['一\n二', '三'])
                self.assertEqual(result, ['甲\n乙', '丙'])
                for call, source in zip(post.call_args_list, ['一\n二\n三', '一', '二\n三'], strict=True):
                    self.assertIn(prefix + source + '<|im_end|>', call.kwargs['json']['prompt'])

    def test_single_repeating_line_keeps_the_old_page_and_allows_the_next_page(self):
        for cls, label in ((LocalSakura, 'Sakura'), (LocalGalTransl, 'GalTransl')):
            with self.subTest(cls=cls):
                self._check_single_repeating_line(cls, label)

    def _check_single_repeating_line(self, cls, label):
        from ballontranslator.ui import module_manager

        with TemporaryDirectory() as directory:
            for name in ('01.png', '02.png'):
                Image.new('RGB', (4, 4)).save(Path(directory) / name)
            project = ProjImgTrans(directory)
            page = project.pages['01.png'] = [TextBlock(text=['一'], translation='原甲'),
                                              TextBlock(text=['二'], translation='原乙')]
            next_page = project.pages['02.png'] = [TextBlock(text=['三'], translation='原丙')]
            project.mark_translation_finished('01.png', '简体中文')
            translate_thread = module_manager.TranslateThread()
            translate_thread.translator = cls('日本語', '简体中文')
            worker = module_manager.ImgtransThread(None, None, translate_thread, None)
            with mock.patch('requests.Session.post', side_effect=[
                repeat_reply(), ollama_reply(200, completion('新甲')),
                repeat_reply(), ollama_reply(200, completion('新丙')),
            ]), mock.patch.object(module_manager, 'create_error_dialog') as report:
                self.assertFalse(worker._translate_full_page(project, '01.png', page))
                error = report.call_args.args[0]
                self.assertIsInstance(error, PageTranslationError)
                self.assertEqual(error.box, 2)
                self.assertIn(label, error.reason)
                self.assertIn('单句仍重复', error.reason)
                self.assertNotIn('二', str(error))
                self.assertFalse(worker.stop_event.is_set())
                self.assertFalse(project.get_page_progress('01.png', RunStatus.FIN_TRANSLATE))
                self.assertEqual([block.translation for block in page], ['原甲', '原乙'])
                self.assertTrue(worker._translate_full_page(project, '02.png', next_page))
                self.assertEqual(next_page[0].translation, '新丙')
                self.assertTrue(project.get_page_progress('02.png', RunStatus.FIN_TRANSLATE))

    def test_non_object_service_error_stops_page_translation(self) -> None:
        from requests import Response
        from ballontranslator.ui import module_manager

        with TemporaryDirectory() as directory:
            Image.new('RGB', (4, 4)).save(Path(directory) / '01.png')
            project = ProjImgTrans(directory)
            page = project.pages['01.png'] = [TextBlock(text=['一'], translation='原甲')]
            for cls in (LocalSakura, LocalGalTransl):
                for body in (b'[]', b'null', b'"unavailable"'):
                    response = Response()
                    response.status_code = 503
                    response._content = body
                    thread = module_manager.TranslateThread()
                    thread.translator = cls('日本語', '简体中文')
                    worker = module_manager.ImgtransThread(None, None, thread, None)
                    with self.subTest(cls=cls, body=body), \
                            mock.patch('requests.Session.post', return_value=response) as post, \
                            mock.patch.object(module_manager, '_show_llm_user_action_required_dialog') as report, \
                            mock.patch.object(module_manager, '_create_page_error_dialog'):
                        self.assertFalse(worker._translate_full_page(project, '01.png', page))
                        self.assertTrue(thread.service_failed)
                        self.assertTrue(worker.stop_event.is_set())
                        self.assertIn('503', str(report.call_args.args[0]))
                        self.assertEqual(page[0].translation, '原甲')
                        post.assert_called_once()

    def test_other_ollama_errors_do_not_split(self):
        for cls in (LocalSakura, LocalGalTransl):
            for status, detail in ((404, 'model not found'), (500, 'model not found'),
                                   (503, 'token repeat limit reached')):
                reply = ollama_reply(status, {'error': detail})
                with self.subTest(cls=cls, status=status), \
                        mock.patch('requests.Session.post', return_value=reply) as post:
                    with self.assertRaisesRegex(LLMUserActionRequiredError, detail):
                        cls('日本語', '简体中文').translate(['一', '二'])
                    post.assert_called_once()

    def test_cancel_during_repeat_error_prevents_split_and_single_line_failure(self):
        stop = Event()

        def cancel(*args, **kwargs):
            stop.set()
            return repeat_reply()

        for cls in (LocalSakura, LocalGalTransl):
            translator = cls('日本語', '简体中文')
            translator.set_stop_event(stop)
            for lines in (['一', '二'], ['一']):
                with self.subTest(cls=cls, lines=lines), \
                        mock.patch('requests.Session.post', side_effect=cancel) as post:
                    stop.clear()
                    with self.assertRaises(LLMRequestStopped):
                        translator.translate(lines)
                    post.assert_called_once()

    def test_failed_last_line_preserves_all_edits(self):
        translator = LocalSakura('日本語', '简体中文')
        blocks = [TextBlock(text=['一'], translation='原甲'), TextBlock(text=['二'], translation='原乙')]
        with mock.patch.object(translator, '_generate', side_effect=[
                completion('漏一行'), completion('成功'), completion('')]):
            with self.assertRaises(PageTranslationError) as caught:
                translator.translate_textblk_lst(blocks, full_page=True)
        self.assertEqual(caught.exception.box, 2)
        self.assertIn('译文为空', caught.exception.reason)
        self.assertEqual([block.translation for block in blocks], ['原甲', '原乙'])

    def test_punctuation_keeps_finalization_and_options_without_model_requests(self) -> None:
        rule = {'keyword': '☆', 'sub': '．．．！', 'use_reg': False, 'case_sens': True}
        sources = ('．．．！', '⋯⋯？', '！！！', '，，', '☆', '、', '……')
        for key in ('LocalSakura', 'LocalGalTransl', 'LLMTranslator'):
            cls = TRANSLATORS.resolve_module(key)
            backend = '_request_translation' if key == 'LLMTranslator' else '_generate'
            for tidy in (True, False):
                for full_page in (True, False):
                    blocks = [TextBlock(text=[s]) for s in sources]
                    with self.subTest(key=key, tidy=tidy, full_page=full_page), \
                            mock.patch.multiple(pcfg, tidy_manga_punctuation=tidy, manga_comma_to_space=True,
                                                pre_mt_sublist=[rule], mt_sublist=[dict(rule, keyword='！！！', sub='！？')]), \
                            mock.patch.object(cls, backend, side_effect=AssertionError('unexpected request')) as request:
                        cls('日本語', '简体中文').translate_textblk_lst(blocks, full_page=full_page)
                        request.assert_not_called()
                        expected = (['…！', '…？', '！？', '，，', '…！', '、', '…'] if tidy else
                                    ['．．．！', '⋯⋯？', '！？', '，，', '．．．！', '、', '……'])
                        self.assertEqual([b.translation for b in blocks], expected)
                        self.assertEqual(tuple(b.get_text() for b in blocks), sources)

    def test_local_requests_keep_kana_digits_and_nonpunctuation_symbols(self) -> None:
        for cls in (LocalSakura, LocalGalTransl):
            translator = cls('日本語', '简体中文')
            with self.subTest(cls=cls), mock.patch.object(
                    translator, '_generate', return_value=completion('啊\n三\n星')) as request:
                result = translator.translate(['．．．ッ', '……\n\n３', '☆', '！'])
                self.assertEqual(result, ['啊', '……\n\n三', '星', '！'])
                request.assert_called_once()
                self.assertIn('．．．ッ\n３\n☆', request.call_args.args[-1])

    def test_qwen_mixed_page_sends_only_dialogue_and_finalizes_each_original_box(self) -> None:
        translator = TRANSLATORS.resolve_module('LLMTranslator')('日本語', '简体中文')
        sources = ['．．．！', 'ッ', '……？', '３', '☆', '！！！']
        blocks = [TextBlock(text=[s], translation='旧稿') for s in sources]
        with mock.patch.multiple(pcfg, tidy_manga_punctuation=True, pre_mt_sublist=[], mt_sublist=[]), \
                mock.patch.object(translator, '_request_translation',
                                  return_value='{"1":"啊","2":"三","3":"星"}') as request:
            translator.translate_textblk_lst(blocks, full_page=True)
        request.assert_called_once()
        prompt = request.call_args.args[1][-1]['content']
        self.assertEqual(json.loads(prompt[prompt.index('['):]), [
            {'id': 1, 'source': 'ッ'}, {'id': 2, 'source': '３'}, {'id': 3, 'source': '☆'}])
        self.assertEqual([b.translation for b in blocks], ['…！', '啊', '…？', '三', '星', '！！！'])
        self.assertEqual([b.get_text() for b in blocks], sources)

    def test_qwen_japanese_to_english_still_sends_punctuation(self) -> None:
        translator = TRANSLATORS.resolve_module('LLMTranslator')('日本語', 'English')
        with mock.patch.object(translator, '_request_translation', return_value='{"1":"...!"}') as request:
            self.assertEqual(translator.translate(['．．．！']), ['...!'])
        request.assert_called_once()
        self.assertIn('．．．！', request.call_args.args[1][-1]['content'])

    def test_qwen_restores_punctuation_around_joined_boxes(self) -> None:
        translator = TRANSLATORS.resolve_module('LLMTranslator')('日本語', '简体中文')
        with mock.patch.object(translator, '_request_translation',
                               return_value='{"1":["甲","乙"],"2":"丙"}') as request:
            result = translator.translate(['一', '．．．！', '三', '二', '？！'], groups=[0, 0, 2, 0, 4])
        self.assertEqual(result, ['甲', '．．．！', '丙', '乙', '？！'])
        request.assert_called_once()
        self.assertEqual(request.call_args.kwargs['part_counts'], (2, 1))
        self.assertNotIn('．．．！', request.call_args.args[1][-1]['content'])

    def test_qwen_does_not_publish_a_stale_summary_after_a_punctuation_only_rerun(self) -> None:
        translator = TRANSLATORS.resolve_module('LLMTranslator')('日本語', '简体中文')
        with TemporaryDirectory() as directory, \
                mock.patch.multiple(pcfg.module, llm_translate_summary_memory=True, llm_translate_vision=False), \
                mock.patch.object(translator, '_request_translation',
                                  return_value='{"translations":{"1":"好"},"page_summary":"旧摘要"}') as request:
            for name in ('01.png', '02.png'):
                Image.new('RGB', (4, 4)).save(Path(directory) / name)
            project = ProjImgTrans(directory)
            project.pages['01.png'] = [TextBlock(text=['はい'])]
            translator.translate_textblk_lst(project.pages['01.png'], project=project, page_key='01.png', full_page=True)
            self.assertTrue(request.call_args.kwargs['summary_enabled'])
            # A rerun replaces a previous request whose results were never committed.
            project.pages['01.png'] = [TextBlock(text=['．．．？'])]
            translator.translate_textblk_lst(project.pages['01.png'], project=project, page_key='01.png', full_page=True)
            translator.on_page_translation_finished(project, '01.png')
            request.assert_called_once()
            self.assertIsNone(project.get_llm_visual_summary('01.png'))

    def test_failed_split_tracks_original_box_even_with_omissions_and_line_breaks(self) -> None:
        for cls in (LocalSakura, LocalGalTransl):
            translator = cls('日本語', '简体中文')
            blocks = [TextBlock(text=[s], translation='旧稿') for s in ('', '…。', '一', '二\n？\n三')]
            with self.subTest(cls=cls), mock.patch.object(translator, '_generate', side_effect=[
                    completion('少一行'), completion('甲'), completion('重试', 'length'),
                    completion('乙'), completion('<think>')]):
                with self.assertRaises(PageTranslationError) as caught:
                    translator.translate_textblk_lst(blocks, full_page=True)
                self.assertEqual(caught.exception.box, 4)
                self.assertIn('推理标记', caught.exception.reason)
                self.assertEqual([b.translation for b in blocks], ['旧稿'] * 4)

    def test_selected_failure_maps_to_project_box_and_global_errors_still_stop(self) -> None:
        translator = LocalSakura('日本語', '简体中文')
        with TemporaryDirectory() as directory:
            Image.new('RGB', (4, 4)).save(Path(directory) / '01.png')
            project = ProjImgTrans(directory)
            page = project.pages['01.png'] = [TextBlock(text=[s]) for s in ('甲', '乙', '丙')]
            with mock.patch.object(translator, '_generate', return_value=completion('', 'length')), \
                    self.assertRaises(PageTranslationError) as caught:
                translator.translate_textblk_lst([page[2]], project=project, page_key='01.png')
            self.assertEqual(caught.exception.box, 3)
            self.assertIn('过长', caught.exception.reason)
            with mock.patch.object(translator, '_generate', return_value=completion('一\n二')), \
                    self.assertRaisesRegex(PageTranslationError, '行数'):
                translator.translate('一')
        for result in (None, {'done': False}, {'done': True, 'done_reason': 'stop', 'response': 123}):
            with self.subTest(result=result), mock.patch.object(translator, '_generate', return_value=result) as request, \
                    self.assertRaises(LLMUserActionRequiredError):
                translator.translate(['第一行', '第二行'])
            request.assert_called_once()

    def test_cancel_prevents_even_a_punctuation_only_page_from_being_replaced(self) -> None:
        stop = Event()
        stop.set()
        for key in ('LocalSakura', 'LocalGalTransl', 'LLMTranslator'):
            translator = TRANSLATORS.resolve_module(key)('日本語', '简体中文')
            translator.set_stop_event(stop)
            block = TextBlock(text=['．．．？'], translation='旧稿')
            with self.subTest(key=key), self.assertRaises(LLMRequestStopped):
                translator.translate_textblk_lst([block], full_page=True)
            self.assertEqual(block.translation, '旧稿')

    def test_short_sakura_line_retries_without_history_once_and_keeps_original_position(self):
        model = LocalSakura('日本語', '简体中文')
        history = [('前の台詞', '前一句')]
        with mock.patch.object(model, '_history', return_value=history), \
                mock.patch.object(model, '_generate', side_effect=[
                    completion('第一行\n第二行'), completion('…！')]) as request:
            self.assertEqual(model.translate(['．．．！', '．．．ッ']), ['．．．！', '…！'])
        self.assertEqual(request.call_count, 2)
        prompt, retry = [call.args[-1] for call in request.call_args_list]
        self.assertIn('前一句', prompt)
        self.assertNotIn('前一句', retry)
        self.assertIn('．．．ッ', retry)
        with mock.patch.object(model, '_history', return_value=history), \
                mock.patch.object(model, '_generate', return_value=completion('')) as request, \
                self.assertRaises(PageTranslationError) as caught:
            model.translate(['…', 'ッ！'])
        self.assertEqual(request.call_count, 2)
        self.assertEqual(caught.exception.box, 2)

    def test_sakura_history_retry_stops_at_one_ideograph_or_two_kana(self) -> None:
        history = [('前の台詞', '前一句')]
        for cls, source, retry in ((LocalSakura, '雨！', True), (LocalSakura, 'はい', True),
                                   (LocalSakura, '雨だ', False), (LocalSakura, 'いいえ', False),
                                   (LocalGalTransl, 'はい', False)):
            model = cls('日本語', '简体中文')
            for response in ('', '第一行\n第二行'):
                with self.subTest(cls=cls, source=source, response=response), \
                        mock.patch.object(model, '_history', return_value=history), \
                        mock.patch.object(model, '_generate', side_effect=[
                            completion(response), completion('重试译文')]) as request:
                    if retry:
                        self.assertEqual(model.translate([source]), ['重试译文'])
                        self.assertNotIn('前一句', request.call_args.args[-1])
                    else:
                        with self.assertRaises(PageTranslationError):
                            model.translate([source])
                    self.assertEqual(request.call_count, 2 if retry else 1)
                    self.assertIn('前一句', request.call_args_list[0].args[-1])

    def test_oversize_line_never_sent(self):
        translator = LocalSakura('日本語', '简体中文')
        with mock.patch.object(translator, '_generate') as request:
            with self.assertRaisesRegex(PageTranslationError, '过长'):
                translator.translate('猫' * 2000)
            request.assert_not_called()
