"""Editor, queue and chapter reruns with intentionally untranslated boxes."""
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_keep_original_files import KeptPageCase, launch
from chapter_rerun import create_rerun
from ballontranslator.ui import portable_queue
from ballontranslator.ui.portable_chapter_ui import PortableChapter
from ballontranslator.utils.textblock import TextBlock


class KeepOriginalToolsTests(KeptPageCase):
    def setUp(self) -> None:
        super().setUp()
        config = self.base / 'config.json'
        launch.write(config, {})
        self.enterContext(patch.object(portable_queue, 'CONFIG', config))

    def test_kept_page_reaches_render_and_leaves_queue(self) -> None:
        self.save([self.kept], 11)
        launch.verify_text(self.folder, [self.page])
        with patch.object(portable_queue, 'prepare_stage', return_value=([], {})):
            plan = portable_queue.plan_next_stage(self.folder, None, set(), None)
        self.assertEqual((plan['index'], plan['names'], plan['skip']), (3, [self.page], set()))
        self.save([self.kept], 15)
        for previous in ((4, [self.page]), None):
            plan = portable_queue.plan_next_stage(self.folder, {}, set(), previous)
            self.assertEqual((plan['index'], plan['skip']), (None, set()))

    def test_editor_and_reopened_chapter_show_the_ocr_note_without_a_gap(self) -> None:
        self.save([self.kept], 15)
        item = SimpleNamespace(blk=TextBlock(**self.kept), idx=0, toPlainText=lambda: '')
        project = SimpleNamespace(current_img=self.page, directory=str(self.folder))
        window = SimpleNamespace(imgtrans_proj=project, st_manager=SimpleNamespace(textblk_item_list=[item]))
        chapter = SimpleNamespace(window=window, current=self.folder, translating=False, ui=SimpleNamespace(manual=True),
                                  found=[], marks={}, checks=[], check_index=None, check_key=lambda p, b: (p, b),
                                  show_check_position=lambda: None)
        chapter.list_checks = PortableChapter.list_checks.__get__(chapter)
        PortableChapter.on_page_saved(chapter)
        self.assertEqual(len(chapter.checks), 1)
        page, number, reason = chapter.checks[0]
        self.assertEqual((page, number), (self.page, 1))
        self.assertIn('保留原图', reason)
        self.assertIn('…！', reason)
        status = launch.chapter_status(self.folder, {})
        self.assertEqual(status['checks'], chapter.checks)
        self.assertTrue(status['complete'])
        self.assertEqual(status['resume'], [])
        launch.mark_page(self.folder, self.page, launch.toggled_mark(None, True, [(1, reason)]))
        chapter.marks = launch.chapter_status(self.folder, {})['marks']
        PortableChapter.on_page_saved(chapter)
        self.assertEqual(chapter.checks, [])
        self.assertEqual(launch.chapter_status(self.folder, {})['checks'], [])

    def test_retranslation_copies_preserved_and_explicitly_processed_choices(self) -> None:
        blocks = [self.kept, dict(self.kept, keep_original=False, translation='！'),
                  {'text': ['帰ろう'], 'translation': '回家吧'}, dict(self.kept, translation='手动修改')]
        self.save(blocks, 15)
        copy = create_rerun(self.folder, {}, from_scratch=False)
        copied = launch.checked_project(copy)[0][self.page]
        self.assertIs(copied[0]['keep_original'], True)
        self.assertIs(copied[1]['keep_original'], False)
        self.assertNotIn('keep_original', copied[2])
        self.assertIs(copied[3]['keep_original'], False)
        self.assertEqual(launch.pages_missing_text(copy), {self.page: [2, 3, 4]})
        self.assertEqual(launch.checked_project(self.folder)[0][self.page], blocks)

    def test_chapter_rerun_does_not_publish_a_malformed_choice(self) -> None:
        self.save([dict(self.kept, keep_original='true')], 15)
        with self.assertRaisesRegex(ValueError, '第 1 框'):
            create_rerun(self.folder, {}, from_scratch=False)
        self.assertEqual(list(launch.PROJECTS.iterdir()), [self.folder])
