import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ballontranslator.utils import proj_imgtrans
from ballontranslator.utils.config import (
    LLMGlossaryMode,
    LLMTranslateContext,
    ModuleConfig,
    ProgramConfig,
    RunStatus,
    json_dump_program_config,
)
from ballontranslator.utils.llm_profiles import LLMProfile
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


def _module_config(**kwargs):
    kwargs.setdefault('llm_profiles', [LLMProfile(id='test-profile')])
    return ModuleConfig(**kwargs)


class LLMContextConfigTest(unittest.TestCase):

    def test_legacy_translate_context_is_migrated_without_manual_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps({'module': {'translate_by_textblock': True}}), encoding='utf8')
            loaded = ProgramConfig.load(str(path))

        self.assertEqual(loaded.module.translate_context, 'textblock')
        self.assertFalse(hasattr(loaded.module, 'translate_by_textblock'))

    def test_llm_context_defaults_and_invalid_values_are_safe(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps({'module': {}}), encoding='utf8')
            loaded = ProgramConfig.load(str(path))

        self.assertEqual(
            (
                loaded.module.llm_translate_context,
                loaded.module.llm_prior_context_token_budget,
                loaded.module.llm_glossary_path,
                loaded.module.llm_glossary_mode,
                loaded.module.llm_translate_vision,
                loaded.module.llm_translate_summary_memory,
                loaded.module.llm_translate_overwrite_summary,
            ),
            (
                LLMTranslateContext.PAGE,
                10000,
                '',
                LLMGlossaryMode.Matching,
                False,
                False,
                False,
            ),
        )

        invalid_cases = (
            ('llm_glossary_mode', (None, '', 'everything'), LLMGlossaryMode.Matching),
            ('llm_prior_context_token_budget', (0, -1, False, '4096'), 10000),
            (
                'llm_translate_context',
                (None, '', True, 'textblock', [], {}),
                LLMTranslateContext.PAGE,
            ),
            ('llm_glossary_path', (None, False, 1, [], {}), ''),
            ('llm_translate_vision', (None, 0, 1, 'yes', [], {}), False),
            (
                'llm_translate_summary_memory',
                (None, 0, 1, 'yes', [], {}),
                False,
            ),
            (
                'llm_translate_overwrite_summary',
                (None, 0, 1, 'yes', [], {}),
                False,
            ),
        )
        for field, values, expected in invalid_cases:
            for value in values:
                with self.subTest(field=field, value=value):
                    self.assertEqual(
                        getattr(_module_config(**{field: value}), field),
                        expected,
                    )

    def test_llm_context_settings_roundtrip_directly_under_module(self):
        cfg = ProgramConfig(module=_module_config(
            llm_translate_context=LLMTranslateContext.HISTORY,
            llm_prior_context_token_budget=2048,
            llm_glossary_path='glossaries/terms.tsv',
            llm_glossary_mode=LLMGlossaryMode.All,
            llm_translate_vision=True,
            llm_translate_summary_memory=True,
            llm_translate_overwrite_summary=True,
        ))
        raw = json.loads(json_dump_program_config(cfg))

        self.assertEqual(
            {
                key: raw['module'][key]
                for key in (
                    'llm_translate_context',
                    'llm_prior_context_token_budget',
                    'llm_glossary_path',
                    'llm_glossary_mode',
                    'llm_translate_vision',
                    'llm_translate_summary_memory',
                    'llm_translate_overwrite_summary',
                )
            },
            {
                'llm_translate_context': LLMTranslateContext.HISTORY,
                'llm_prior_context_token_budget': 2048,
                'llm_glossary_path': 'glossaries/terms.tsv',
                'llm_glossary_mode': LLMGlossaryMode.All,
                'llm_translate_vision': True,
                'llm_translate_summary_memory': True,
                'llm_translate_overwrite_summary': True,
            },
        )

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(raw), encoding='utf8')
            loaded = ProgramConfig.load(str(path))

        self.assertEqual(
            loaded.module.llm_translate_context,
            LLMTranslateContext.HISTORY,
        )
        self.assertEqual(loaded.module.llm_prior_context_token_budget, 2048)
        self.assertEqual(
            loaded.module.llm_glossary_path,
            'glossaries/terms.tsv',
        )
        self.assertEqual(loaded.module.llm_glossary_mode, LLMGlossaryMode.All)
        self.assertTrue(loaded.module.llm_translate_vision)
        self.assertTrue(loaded.module.llm_translate_summary_memory)
        self.assertTrue(loaded.module.llm_translate_overwrite_summary)

class ProjectLoadIdentityTest(unittest.TestCase):

    def test_identity_is_stable_until_project_contents_are_replaced(self):
        project = ProjImgTrans()
        initial_identity = project.load_identity

        self.assertIs(initial_identity, project.load_identity)
        project.directory = '/unused'
        with patch(
            'ballontranslator.utils.proj_imgtrans.find_all_imgs',
            return_value=[],
        ):
            project.load_from_dict({'pages': {}, 'image_info': {}})
            first_load_identity = project.load_identity
            project.load_from_dict({'pages': {}, 'image_info': {}})

        self.assertIsNot(first_load_identity, initial_identity)
        self.assertIsNot(project.load_identity, first_load_identity)
        self.assertNotIn('load_identity', project.to_dict())
        self.assertNotIn('_load_identity', project.to_dict())

    def test_reloading_same_path_and_new_project_replace_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            project = ProjImgTrans(directory)
            new_project_identity = project.load_identity
            project.load(directory)
            first_reload_identity = project.load_identity
            project.load(directory)

            self.assertIsNot(first_reload_identity, new_project_identity)
            self.assertIsNot(project.load_identity, first_reload_identity)

            before_new_project = project.load_identity
            project.new_project()
            self.assertIsNot(project.load_identity, before_new_project)


class ProjectTranslationTargetTest(unittest.TestCase):

    @staticmethod
    def _project(*page_names):
        project = ProjImgTrans()
        project.pages = {
            page_name: [TextBlock()]
            for page_name in page_names
        }
        project._image_info = {
            page_name: {'finish_code': 0}
            for page_name in page_names
        }
        return project

    def test_mark_and_progress_updates_manage_translation_target(self):
        project = self._project('001.png')
        info = project._image_info['001.png']
        info['finish_code'] = RunStatus.FIN_DET

        project.mark_translation_finished('001.png', '简体中文')

        self.assertEqual(
            info['finish_code'],
            RunStatus.FIN_DET | RunStatus.FIN_TRANSLATE,
        )
        self.assertEqual(info['translation_target'], '简体中文')
        self.assertEqual(
            project.to_dict()['image_info']['001.png']['translation_target'],
            '简体中文',
        )

        project.clear_page_progress('001.png', RunStatus.FIN_DET)
        self.assertEqual(info['translation_target'], '简体中文')

        project.set_page_progress(
            '001.png',
            RunStatus.FIN_OCR | RunStatus.FIN_TRANSLATE,
        )
        self.assertEqual(info['translation_target'], '简体中文')

        project.set_page_progress('001.png', RunStatus.FIN_OCR)
        self.assertNotIn('translation_target', info)

        project.mark_translation_finished('001.png', 'English')
        project.clear_page_progress('001.png', RunStatus.FIN_TRANSLATE)
        self.assertNotIn('translation_target', info)

    def test_load_from_dict_preserves_target_and_legacy_absence(self):
        for expected_target, image_info in (
            ('English', {
                'finish_code': RunStatus.FIN_TRANSLATE,
                'translation_target': 'English',
            }),
            (None, {'finish_code': RunStatus.FIN_TRANSLATE}),
        ):
            with self.subTest(target=expected_target):
                project = ProjImgTrans()
                project.directory = '/unused'
                raw = {
                    'pages': {'001.png': []},
                    'image_info': {'001.png': image_info},
                }
                with patch(
                    'ballontranslator.utils.proj_imgtrans.find_all_imgs',
                    return_value=['001.png'],
                ), patch.object(project, 'set_current_img'):
                    project.load_from_dict(raw)

                loaded_info = project._image_info['001.png']
                if expected_target is None:
                    self.assertNotIn('translation_target', loaded_info)
                else:
                    self.assertEqual(
                        loaded_info['translation_target'],
                        expected_target,
                    )

    def test_malformed_visual_summary_does_not_block_project_loading(self):
        project = ProjImgTrans()
        project.directory = '/unused'
        raw = {
            'pages': {'001.png': []},
            'image_info': {
                '001.png': {
                    'finish_code': RunStatus.FIN_TRANSLATE,
                    'translation_target': 'English',
                    'llm_visual_summary': {'version': 999, 'text': 'stale'},
                },
            },
        }

        with patch(
            'ballontranslator.utils.proj_imgtrans.find_all_imgs',
            return_value=['001.png'],
        ), patch.object(project, 'set_current_img'):
            project.load_from_dict(raw)

        self.assertEqual(
            project._image_info['001.png']['translation_target'],
            'English',
        )
        self.assertNotIn(
            'llm_visual_summary',
            project._image_info['001.png'],
        )

    def test_user_context_roundtrips_without_provenance_requirements(self):
        project = self._project('001.png')
        project.directory = '/unused'
        project.set_llm_visual_summary_text(
            '001.png',
            'User-edited page context.\nSecond line.',
        )
        project.set_llm_compact_memory({
            'version': 1,
            'text': 'Memory body.',
            'covered_pages': ['001.png'],
        })
        raw = project.to_dict()

        loaded = ProjImgTrans()
        loaded.directory = '/unused'
        with patch(
            'ballontranslator.utils.proj_imgtrans.find_all_imgs',
            return_value=['001.png'],
        ), patch.object(loaded, 'set_current_img'):
            loaded.load_from_dict(raw)

        self.assertEqual(
            loaded.get_llm_visual_summary('001.png')['text'],
            'User-edited page context.\nSecond line.',
        )
        self.assertEqual(
            loaded.get_llm_compact_memory(),
            {
                'version': 1,
                'text': 'Memory body.',
                'covered_pages': ['001.png'],
            },
        )

    def test_malformed_compact_memory_does_not_block_project_loading(self):
        project = ProjImgTrans()
        project.directory = '/unused'
        raw = {
            'pages': {'001.png': []},
            'image_info': {
                '001.png': {'finish_code': RunStatus.FIN_TRANSLATE},
            },
            'llm_compact_memory': {
                'version': 1,
                'text': ['not text'],
                'covered_pages': '001.png',
            },
        }

        with patch(
            'ballontranslator.utils.proj_imgtrans.find_all_imgs',
            return_value=['001.png'],
        ), patch.object(project, 'set_current_img'):
            project.load_from_dict(raw)

        self.assertIn('001.png', project.pages)
        self.assertIsNone(project.get_llm_compact_memory())
        self.assertNotIn('llm_compact_memory', project.to_dict())

    def test_import_updates_completion_per_page(self):
        imported_pages = [
            {'page_name': '001.png', 'blk_list': ['one']},
            {'page_name': '002.png', 'blk_list': ['two']},
        ]
        project = self._project('001.png', '002.png')

        with patch(
            'ballontranslator.utils.proj_imgtrans.parse_txt_translation',
            return_value=imported_pages,
        ):
            all_matched, _ = project.load_translation_from_txt(
                'translation.md',
                target_language='English',
            )

        self.assertTrue(all_matched)
        for info in project._image_info.values():
            self.assertTrue(info['finish_code'] & RunStatus.FIN_TRANSLATE)
            self.assertEqual(info['translation_target'], 'English')

        legacy_project = self._project('001.png', '002.png')
        for info in legacy_project._image_info.values():
            info['translation_target'] = 'stale-target'
        with patch(
            'ballontranslator.utils.proj_imgtrans.parse_txt_translation',
            return_value=imported_pages,
        ):
            all_matched, _ = legacy_project.load_translation_from_txt(
                'translation.md',
            )

        self.assertTrue(all_matched)
        for info in legacy_project._image_info.values():
            self.assertTrue(info['finish_code'] & RunStatus.FIN_TRANSLATE)
            self.assertNotIn('translation_target', info)

        partial_project = self._project('001.png', '002.png', '003.png')
        for page_name in partial_project.pages:
            partial_project.mark_translation_finished(page_name, 'stale-target')
        partial_pages = [
            {'page_name': '001.png', 'blk_list': ['one']},
            {'page_name': '002.png', 'blk_list': ['two', 'extra']},
        ]
        with patch(
            'ballontranslator.utils.proj_imgtrans.parse_txt_translation',
            return_value=partial_pages,
        ):
            all_matched, _ = partial_project.load_translation_from_txt(
                'partial.md',
                target_language='English',
            )

        self.assertFalse(all_matched)
        imported_info = partial_project._image_info['001.png']
        self.assertTrue(imported_info['finish_code'] & RunStatus.FIN_TRANSLATE)
        self.assertEqual(imported_info['translation_target'], 'English')

        malformed_info = partial_project._image_info['002.png']
        self.assertFalse(malformed_info['finish_code'] & RunStatus.FIN_TRANSLATE)
        self.assertNotIn('translation_target', malformed_info)

        missing_info = partial_project._image_info['003.png']
        self.assertTrue(missing_info['finish_code'] & RunStatus.FIN_TRANSLATE)
        self.assertEqual(missing_info['translation_target'], 'stale-target')

class PortableTranslationPreviewTest(unittest.TestCase):

    def test_partial_export_roundtrips_multiline_entries_with_bom_and_crlf(self):
        with tempfile.TemporaryDirectory() as directory:
            project = ProjImgTrans()
            project.directory = directory
            project.pages = {
                ' 01.jpg': [TextBlock(translation='答案是\n3.14\n\n没错。'),
                            TextBlock(translation='2. 还有一句')],
                '02.jpg': [],
            }
            project.dump_txt('translation', suffix='.md', portable=True)
            path = Path(project.dump_txt_path('translation', '.md'))
            content = path.read_text(encoding='utf8').replace('\n', '\r\n').encode('utf-8-sig')
            path.write_bytes(content)

            valid, issues = proj_imgtrans.preview_translation_txt(
                path, {' 01.jpg': ['旧译一', '旧译二'], '02.jpg': [], '03.jpg': [''] * 4})
            self.assertEqual(valid, {' 01.jpg': ['答案是\n3.14\n\n没错。', '2. 还有一句']})
            self.assertEqual(issues, [])
            self.assertEqual(path.read_bytes(), content)

    def test_portable_export_names_ambiguous_continuation_and_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            project = ProjImgTrans()
            project.directory = directory
            block = TextBlock()
            project.pages = {'02.jpg': [TextBlock(translation='正常'), block]}
            path = Path(project.dump_txt_path('translation', '.txt'))
            path.write_bytes(b'old')
            for marker in ('### 03.jpg', '###', '2. 下一框', '2.'):
                with self.subTest(marker=marker):
                    block.translation = '前文\r\n' + marker
                    with self.assertRaisesRegex(ValueError, '「02.jpg」第 2 框'):
                        project.dump_txt('translation', portable=True)
                    self.assertEqual(path.read_bytes(), b'old')
            project.dump_txt('translation')
            self.assertTrue(path.read_text(encoding='utf8').endswith('\n2.'))

    def test_text_export_keeps_old_bytes_on_encoding_or_publish_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            project = ProjImgTrans()
            project.directory = directory
            block = TextBlock(translation='甲\udc00')
            project.pages = {'01.jpg': [block]}
            path = Path(project.dump_txt_path('translation', '.txt'))
            path.write_bytes(b'old')
            with self.assertRaises(UnicodeEncodeError):
                project.dump_txt('translation')
            self.assertEqual(path.read_bytes(), b'old')
            block.translation = '新译文'
            with patch.object(proj_imgtrans.os, 'replace', side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    project.dump_txt('translation')
            self.assertEqual(path.read_bytes(), b'old')
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_invalid_numbering_counts_or_empty_text_exclude_whole_page(self):
        cases = (
            ('1. 只有一条', '文件里有 1 条'),
            ('1. 甲\n2. 乙\n3. 丙', '文件里有 3 条'),
            ('1. 甲\n1. 乙', '连续编号'),
            ('1. 甲\n3. 丙', '连续编号'),
            ('2. 乙\n1. 甲', '连续编号'),
            ('1. 甲\n2.   ', '第 2 框译文为空'),
            ('没有编号\n1. 甲\n2. 乙', '有未编号的正文'),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, '译文.txt')
            for body, reason in cases:
                with self.subTest(body=body):
                    path.write_text(f'### 01.jpg\n{body}\n### 02.jpg\n1. 能导入', encoding='utf8')
                    valid, issues = proj_imgtrans.preview_translation_txt(
                        path, {'01.jpg': ['旧译一', '旧译二'], '02.jpg': ['旧译文']})
                    self.assertEqual(valid, {'02.jpg': ['能导入']})
                    self.assertEqual(len(issues), 1)
                    self.assertIn('01.jpg', issues[0])
                    self.assertIn(reason, issues[0])

    def test_repeated_and_unknown_page_headings_never_overwrite_a_live_page(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, '译文.txt')
            path.write_text('### A\n1. 甲\n### B\n1. 乙\n### A\n1. 丙\n'
                            '### A\n1. 丁\n### C\n1. 戊', encoding='utf8')
            valid, issues = proj_imgtrans.preview_translation_txt(path, {'A': ['旧甲'], 'B': ['旧乙']})
        self.assertEqual(valid, {'B': ['乙']})
        self.assertEqual(len(issues), 2)
        self.assertIn('「A」页名重复', issues[0])
        self.assertIn('没有「C」', issues[1])

    def test_unreadable_files_and_documents_without_valid_pages_have_named_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, '译文.txt')
            for content, reason in (
                (None, '无法读取'), (b'\xff\xfe', 'UTF-8'),
                (b'plain text', '开头需要'), (b'', '没有可导入的页面'),
                (b'###\n1. text', '没有可导入的页面'),
            ):
                with self.subTest(content=content):
                    if content is not None:
                        path.write_bytes(content)
                    valid, issues = proj_imgtrans.preview_translation_txt(path, {'01.jpg': ['旧译文']})
                    self.assertFalse(valid)
                    self.assertIn(path.name, issues[-1])
                    self.assertIn(reason, issues[-1])


if __name__ == '__main__':
    unittest.main()
