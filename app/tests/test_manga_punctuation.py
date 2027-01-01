import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtWidgets import QApplication, QCheckBox

from ballontranslator.modules.translators import portable_compare
from ballontranslator.modules.translators.base import postprocess_translation_text
from ballontranslator.modules.translators.trans_local_novel import LocalSakura
from ballontranslator.ui.keywordsubwidget import KeywordSubWidget
from ballontranslator.utils.config import ProgramConfig, json_dump_program_config, pcfg
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.text_processing import manga_punctuation
from ballontranslator.utils.textblock import TextBlock


class MangaPunctuationTests(TestCase):
    def test_ocr_endings_quotes_and_punctuation_only_blocks(self) -> None:
        cases = (
            ('「待って」', '“等……。 ”\n', '“等… ”\n'),
            ('『待って。』', '「等……。」', '「等…。」'),
            ('だよ｡', '是的。', '是的。'),
            ('待って．', '等等。', '等等。'),
            ('待って.', '等等。', '等等。'),
            ('待って...', '等等。', '等等'),
            ('待って', '等等。还有话。', '等等。还有话'),
            ('だよ？', '真的吗？！', '真的吗？！'),
            ('うん', '嗯！？。', '嗯！？'),
            ('うん', '好～♡', '好～♡'),
            ('…', '……', '…'),
            ('！', '。', '。'),
            ('！', '「。」', '「。」'),
            ('…', '！？', '！？'),
            ('うん', '嗯、好，走吧,现在', '嗯、好，走吧,现在'),
            ('うん', '小·林・明：3.14，v1.2.3，1...3', '小·林・明：3.14，v1.2.3，1...3'),
            ('うん', '嗯..…．再...好．．．呀⋯⋯说..', '嗯…再…好…呀…说..'),
        )
        for source, text, expected in cases:
            with self.subTest(source=source, text=text):
                self.assertEqual(manga_punctuation(text, source, tidy=True, comma_to_space=False), expected)

    def test_comma_option_is_independent_and_preserves_numbers_and_urls(self) -> None:
        text = '等……，甲、乙,要1,234，和１，２３４。'
        for tidy, comma, expected in (
            (False, False, text),
            (False, True, '等…… 甲、乙 要1,234 和１，２３４。'),
            (True, False, '等…，甲、乙,要1,234，和１，２３４'),
            (True, True, '等… 甲、乙 要1,234 和１，２３４'),
        ):
            with self.subTest(tidy=tidy, comma=comma):
                self.assertEqual(manga_punctuation(text, '待って', tidy=tidy, comma_to_space=comma), expected)
        for url in ('https://example.org/a...b?xy=a,b', 'example.org/a...b,a', 'www.example.org/漫画,a'):
            self.assertEqual(manga_punctuation(url + '，好。', 'うん', tidy=True, comma_to_space=True), url + ' 好')
        for text in ('，,', '「，」'):
            self.assertEqual(manga_punctuation(text, 'うん', tidy=True, comma_to_space=True), text)

    def test_comma_option_drops_only_final_commas_without_adding_blank_space(self) -> None:
        for text, expected in (
            ('社长持有的别墅里，', '社长持有的别墅里'),
            ('等等,', '等等'),
            ('「好，走吧,」', '「好 走吧」'),
            ('『好，，』  \n', '『好』  \n'),
            ('数字1,234，下一行，\n又来，', '数字1,234 下一行\n又来'),
            ('https://example.org/a,b，', 'https://example.org/a,b'),
            ('「，」', '「，」'),
        ):
            for tidy in (False, True):
                with self.subTest(text=text, tidy=tidy):
                    self.assertEqual(manga_punctuation(text, 'うん', tidy=tidy, comma_to_space=True), expected)
                    self.assertEqual(manga_punctuation(text, 'うん', tidy=tidy, comma_to_space=False), text)
        self.assertEqual(manga_punctuation('「好，。」', 'うん', tidy=True, comma_to_space=True), '「好」')

    def test_uses_each_raw_source_before_pretranslation_substitutions(self) -> None:
        rule = {'keyword': 'はい', 'sub': 'はい。', 'use_reg': False, 'case_sens': True}
        translator = LocalSakura('日本語', '简体中文')
        for full_page in (False, True):
            blocks = [TextBlock(text=[source]) for source in ('はい', '', '「はい。」')]
            with self.subTest(full_page=full_page), \
                    mock.patch.multiple(pcfg, pre_mt_sublist=[rule], mt_sublist=[dict(rule, keyword='答', sub='好')],
                                        tidy_manga_punctuation=True, manga_comma_to_space=False), \
                    mock.patch.object(translator, 'translate', return_value=['答......。', '答……。']) as call:
                translator.translate_textblk_lst(blocks, full_page=full_page)
                self.assertEqual(call.call_args.args[0], ['はい。', '「はい。。」'])
                self.assertEqual([block.translation for block in blocks], ['好…', '', '好…。'])
                self.assertEqual([block.get_text() for block in blocks], ['はい', '', '「はい。」'])

    def test_other_language_pairs_keep_existing_behavior(self) -> None:
        for pair in (('English', '简体中文'), ('日本語', '繁體中文'), ('日本語', 'English'), ('Auto', '简体中文')):
            for full_page in (False, True):
                with self.subTest(pair=pair, full_page=full_page):
                    result = postprocess_translation_text('A...、B,C', *pair, (), source_text='はい',
                                                          full_page=full_page, comma_to_space=True)
                    self.assertEqual(result, 'A...、B,C')

    def test_name_table_and_comparison_share_finalization_and_keep_saved_text(self) -> None:
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            Image.new('RGB', (8, 8)).save(folder / '001.png')
            project = ProjImgTrans(directory)
            project.pages['001.png'] = [TextBlock(text=['「返事」'], translation='手改……。')]
            project.save()
            saved_file = Path(project.proj_path)
            saved = saved_file.read_bytes()
            corrected = portable_compare.prepare_page(directory, '001.png', (TextBlock(text=['「返事。」']),))
            reply = {'done': True, 'done_reason': 'stop', 'response': '回答……，好。'}
            with mock.patch.multiple(pcfg, tidy_manga_punctuation=True, manga_comma_to_space=True), \
                    mock.patch.multiple(pcfg.module, translator='LocalSakura', translate_source='日本語',
                                        translate_target='简体中文'), \
                    mock.patch.dict(os.environ, OLLAMA_HOST='127.0.0.1:1'), \
                    mock.patch('ballontranslator.modules.translators.trans_local_novel.LOCAL_OLLAMA_URL',
                               'http://127.0.0.1:1'), \
                    mock.patch.object(LocalSakura, '_generate', return_value=reply), \
                    mock.patch.object(portable_compare, 'release_ollama'):
                self.assertEqual(portable_compare.translate_box(folder, '001.png', 1, '', Event()), '回答… 好')
                self.assertEqual(portable_compare.translate_snapshot('LocalSakura', corrected, Event()), ['回答… 好。'])
                for key in ('LocalGalTransl', 'LLMTranslator'):
                    translator = portable_compare.TRANSLATORS.resolve_module(key)
                    with self.subTest(model=key), mock.patch.object(translator, 'translate', return_value=['回答……，好。']):
                        self.assertEqual(portable_compare.translate_snapshot(key, corrected, Event()), ['回答… 好。'])
            self.assertEqual(saved_file.read_bytes(), saved)
            self.assertEqual(project.pages['001.png'][0].translation, '手改……。')

    def test_settings_toggle_and_round_trip_with_old_or_malformed_config(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as directory, \
                mock.patch.multiple(pcfg, tidy_manga_punctuation=True, manga_comma_to_space=False):
            path = Path(directory) / 'config.json'
            path.write_text('{}', encoding='utf-8')
            old = ProgramConfig.load(str(path))
            self.assertEqual((old.tidy_manga_punctuation, old.manga_comma_to_space), (True, False))
            standard = KeywordSubWidget('OCR')
            dialog = KeywordSubWidget('机翻结果', manga_punctuation_options=True)
            self.addCleanup(standard.deleteLater)
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            self.app.processEvents()
            self.assertFalse(standard.findChildren(QCheckBox))
            boxes = {box.text(): box for box in dialog.findChildren(QCheckBox)}
            tidy, comma = boxes['漫画标点整理（日译简中）'], boxes['逗号换成空格']
            self.assertTrue(tidy.isVisible() and tidy.isChecked())
            self.assertTrue(comma.isVisible() and not comma.isChecked())
            tidy.click()
            comma.click()
            path.write_text(json_dump_program_config(pcfg), encoding='utf-8')
            saved = ProgramConfig.load(str(path))
            self.assertEqual((saved.tidy_manga_punctuation, saved.manga_comma_to_space), (False, True))
            path.write_text(json.dumps({'tidy_manga_punctuation': 'false', 'manga_comma_to_space': True}),
                            encoding='utf-8')
            with self.assertLogs('BallonTranslator', level='WARNING'):
                recovered = ProgramConfig.load(str(path))
            self.assertEqual((recovered.tidy_manga_punctuation, recovered.manga_comma_to_space), (True, True))
