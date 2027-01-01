"""Acknowledgements survive chapter/editor saves and expire when a box needs a new review."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault('BT_PORTABLE_TOOLS', str(Path(__file__).resolve().parents[2] / 'tools'))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtCore import QRectF
from ballontranslator.ui import portable_chapter_ui, portable_queue
from ballontranslator.ui.portable_chapter_ui import PortableChapter
from ballontranslator.ui.text_engine import local_review
from ballontranslator.utils.textblock import TextBlock
import launch


class ReviewAcknowledgementTests(unittest.TestCase):
    overflow = '文字可能超出排版区域'

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.page, self.other = '1.jpg', '2.jpg'
        self.block = TextBlock(text=['どう', 'した'], translation='怎么了')
        self.other_block = TextBlock(text=['またね'], translation='再见')
        self.proj_file = self.folder / f'imgtrans_{self.folder.name}.json'
        self.report = self.folder / launch.LAYOUT_REPORT
        for page in (self.page, self.other):
            img = Image.new('L', (8, 8), 255)
            img.save(self.folder / page)
            for subdir in ('result', 'mask', 'inpainted'):
                dest = self.folder / subdir
                dest.mkdir(exist_ok=True)
                img.save(dest / Path(page).with_suffix('.png'))
        launch.write(self.folder / launch.MARKER, {'complete': True})
        self.persist_dialogue()

        self.item = SimpleNamespace(blk=self.block, idx=0, fits=False, absBoundingRect=lambda **_: QRectF(0, 0, 20, 20),
                                    toPlainText=lambda: self.block.translation,
                                    layout=SimpleNamespace(max_font_size=lambda **_: 12.))
        # The review's measured result is deterministic independently of available fonts.
        fit = mock.patch.object(local_review, '_ink_fits', side_effect=lambda item, rect: item.fits)
        fit.start()
        self.addCleanup(fit.stop)
        proj = SimpleNamespace(current_img=self.page, directory=str(self.folder))
        self.chapter = SimpleNamespace(
            window=SimpleNamespace(imgtrans_proj=proj, st_manager=SimpleNamespace(textblk_item_list=[self.item])),
            current=self.folder, translating=False, ui=mock.Mock(manual=True), found=[], marks={}, checks=[],
            check_index=None, check_key=lambda page, box: (page, box), show_check_position=lambda: None)
        self.chapter.list_checks = PortableChapter.list_checks.__get__(self.chapter)

    def persist_dialogue(self) -> None:
        blocks = {name: [{'text': block.text, 'translation': block.translation}]
                  for name, block in ((self.page, self.block), (self.other, self.other_block))}
        launch.write(self.proj_file, {'pages': blocks, 'image_info': {n: {'finish_code': 15} for n in blocks}})

    def save(self) -> None:
        self.persist_dialogue()
        PortableChapter.on_page_saved(self.chapter)
        self.chapter.ui.notify.assert_not_called()

    def status(self) -> dict:
        return launch.chapter_status(self.folder, {'imgsave_ext': '.png', 'intermediate_imgsave_ext': '.png'})

    def mark_visible_warning(self) -> None:
        self.save()
        self.assertEqual(self.chapter.checks, [(self.page, 1, self.overflow)])
        mark = launch.toggled_mark(None, True, [(1, self.overflow)])
        launch.mark_page(self.folder, self.page, mark)
        saved = self.status()
        self.chapter.found, self.chapter.marks = saved['found'], saved['marks']
        self.chapter.list_checks()
        self.assertEqual(self.chapter.checks, [])

    def save_pending_page(self, failure=None) -> None:
        self.item.fits = True
        self.block.translation = ''
        self.persist_dialogue()
        data = launch.read(self.proj_file)
        info = data['image_info'][self.page]
        info['finish_code'] = 3  # Detection and OCR finished, translation pending.
        if failure is not None:
            info['translation_failure'] = failure
        launch.write(self.proj_file, data)
        self.chapter.window.imgtrans_proj._image_info = data['image_info']
        PortableChapter.on_page_saved(self.chapter)
        self.chapter.ui.notify.assert_not_called()
        self.assertEqual(self.status()['checks'], self.chapter.checks)

    def test_editor_save_suppresses_pending_translation_but_keeps_missing_ocr(self) -> None:
        self.save_pending_page()
        self.assertEqual(self.chapter.checks, [])
        self.assertIn(self.page, self.status()['resume'])
        self.block.text = []
        self.save_pending_page()
        self.assertEqual(self.chapter.checks, [(self.page, 1, '缺原文或译文')])

    def test_editor_save_shows_queue_failure_until_the_dialogue_changes(self) -> None:
        note = {'box': 1, 'reason': '译文行数不符', 'stamp': launch.dialogue_stamp(self.block.text, '')}
        self.save_pending_page(note)
        self.assertEqual(self.chapter.checks, [(self.page, 1, '翻译失败 · 译文行数不符')])
        self.block.text = ['別の台詞']
        self.save_pending_page(note)
        self.assertEqual(self.chapter.checks, [])

    def test_same_warning_returns_after_resolution_even_with_same_dialogue(self) -> None:
        self.mark_visible_warning()
        self.item.fits = True
        self.save()
        self.assertEqual(self.chapter.checks, [])
        self.item.fits = False
        self.save()
        self.assertEqual(self.chapter.checks, [(self.page, 1, self.overflow)])
        self.assertEqual(self.status()['checks'], self.chapter.checks)

    def test_translation_change_while_overflowing_reopens_same_place_in_both_views(self) -> None:
        self.mark_visible_warning()
        self.block.translation = '你怎么了'
        self.persist_dialogue()
        # The chapter view can reopen between a worker writing dialogue and the next layout pass.
        expected = [(self.page, 1, self.overflow)]
        self.assertEqual(self.status()['checks'], expected)
        self.save()
        self.assertEqual(self.chapter.checks, expected)
        self.assertEqual(self.status()['checks'], expected)

    def test_save_unchanged_visible_dialogue_keeps_acknowledgements_on_both_pages(self) -> None:
        self.mark_visible_warning()
        data = launch.read(self.report)
        other_note = [{'文字框': 1, '请检查': ['复查第二页']}]
        data[self.other] = other_note
        launch.write(self.report, data)
        launch.mark_page(self.folder, self.other, {'done': True, 'seen': {(1, '复查第二页')}})
        before = launch.read(self.report)[launch.PAGE_MARKS][self.other]
        saved = self.status()
        self.chapter.found, self.chapter.marks = saved['found'], saved['marks']
        self.assertEqual(saved['checks'], [])
        # SceneTextManager populates the source editor with get_text() and writes
        # [editor.toPlainText()] on a normal save, including unedited multi-line OCR.
        self.block.text = [self.block.get_text()]
        self.save()
        self.assertEqual(self.chapter.checks, [])
        self.assertEqual(self.status()['checks'], [])
        after = launch.read(self.report)
        self.assertEqual(after[launch.PAGE_MARKS][self.other], before)
        self.assertEqual(after[self.other], other_note)

    def test_unrecognized_mark_container_survives_read_report_update_and_attempted_mark(self) -> None:
        broken = [{'新格式': '将来可能读得懂'}]
        launch.write(self.report, {launch.PAGE_MARKS: broken, self.page: [{'文字框': 1, '请检查': [self.overflow]}]})
        original = self.report.read_bytes()
        with self.assertLogs('launch', 'WARNING'):
            status = self.status()
        self.assertEqual(status['checks'], [(self.page, 1, self.overflow)])
        self.assertEqual(status['marks'], {})
        self.assertEqual(self.report.read_bytes(), original)
        for choice in (None, {'done': False}, {'done': True, 'seen': {(1, self.overflow)}}):
            with self.assertRaises(ValueError):
                launch.mark_page(self.folder, self.page, choice)
            self.assertEqual(self.report.read_bytes(), original)
        self.save()
        self.assertEqual(launch.read(self.report)[launch.PAGE_MARKS], broken)

    def test_unknown_entry_in_readable_marks_survives_edits_on_other_page(self) -> None:
        unknown = {'状态': '留给新版处理', '备注': ['保留原样']}
        launch.write(self.report, {launch.PAGE_MARKS: {self.other: unknown}})
        with self.assertLogs('launch', 'WARNING'):
            self.mark_visible_warning()
        self.save()
        self.assertEqual(launch.read(self.report)[launch.PAGE_MARKS][self.other], unknown)

    def test_null_source_or_translation_in_older_chapter_can_be_acknowledged(self) -> None:
        reason = '缺原文或译文'
        for source, translation in ((None, '怎么了'), (['どうした'], None)):
            with self.subTest(source=source, translation=translation):
                data = launch.read(self.proj_file)
                data['pages'][self.page][0] = {'text': source, 'translation': translation}
                launch.write(self.proj_file, data)
                launch.mark_page(self.folder, self.page, None)
                self.assertEqual(self.status()['checks'], [(self.page, 1, reason)])
                launch.mark_page(self.folder, self.page, {'done': True, 'seen': {(1, reason)}})
                self.assertEqual(self.status()['checks'], [])

    def test_unknown_content_stamp_never_hides_warning_or_disappears_in_an_ordinary_save(self) -> None:
        self.mark_visible_warning()
        data = launch.read(self.report)
        place = data[launch.PAGE_MARKS][self.page]['当时的提示'][0]
        place['内容校验'] = {'未来格式': '未确认'}
        launch.write(self.report, data)
        with self.assertLogs('launch', 'WARNING'):
            self.assertEqual(self.status()['checks'], [(self.page, 1, self.overflow)])
        with self.assertLogs('launch', 'WARNING'):
            self.save()
        self.assertEqual(self.chapter.checks, [(self.page, 1, self.overflow)])
        self.assertEqual(launch.read(self.report)[launch.PAGE_MARKS][self.page]['当时的提示'], [place])
        # Replacing this entry is appropriate after the person explicitly reviews it again.
        launch.mark_page(self.folder, self.page, {'done': True, 'seen': {(1, self.overflow)}})
        self.assertEqual(self.status()['checks'], [])

    def set_stage_bits(self, **bits: int) -> None:
        data = launch.read(self.proj_file)
        for page, value in bits.items():
            data['image_info'][page]['finish_code'] = value
        launch.write(self.proj_file, data)

    def test_single_page_success_retires_only_its_stage_and_allows_exact_warning_again(self) -> None:
        self.set_stage_bits(**{self.page: 7})
        name, box, missing = self.status()['found'][0]
        self.assertEqual((name, box), (self.page, 0))
        self.assertIn('缺翻译', missing)
        other_stage = '缺识别 · 本页有手动改过的内容，队列不会覆盖'
        launch.mark_page(self.folder, self.page, {'done': True, 'seen': {(0, missing), (0, other_stage), (1, self.overflow)}})
        launch.mark_page(self.folder, self.other, {'done': False})
        before = self.report.read_bytes()
        self.assertEqual(self.status()['checks'], [(self.other, 0, launch.MARKED_TODO)])
        self.assertEqual(self.report.read_bytes(), before)

        # An actual run_step with model execution replaced by the worker's persisted outcome.
        chapter = self.chapter
        proj = chapter.window.imgtrans_proj
        chapter.window = mock.Mock(imgtrans_proj=proj)
        chapter.window.modeBar.texteditChecker.isChecked.return_value = False
        proj.get_page_progress = lambda page, bit: launch.read(self.proj_file)['image_info'][page]['finish_code'] & bit
        chapter._save_edits = lambda: True
        chapter.ext_config = lambda: {}
        chapter.statuses = {}
        chapter.refresh_status = lambda folder: chapter.statuses.update({folder: self.status()})
        chapter.refresh_rows = chapter.preselect_step = lambda: None
        chapter.editing_folder = lambda: self.folder
        def succeed(bit: int, targets: list[str]) -> bool:
            self.assertEqual((bit, targets), (8, [self.page]))
            self.set_stage_bits(**{self.page: 15})
            return True
        with mock.patch.object(portable_chapter_ui, 'pcfg'):
            chapter.process_stage = lambda *_: False
            PortableChapter.run_step(chapter, 8, '翻译', self.page)
            self.assertEqual(self.report.read_bytes(), before)
            chapter.process_stage = succeed
            PortableChapter.run_step(chapter, 8, '翻译', self.page)
        got = self.status()['marks']
        self.assertEqual(got[self.page], {'done': True, 'seen': {(0, other_stage), (1, self.overflow)}})
        self.assertEqual(got[self.other], {'done': False})
        self.set_stage_bits(**{self.page: 7})  # e.g. a later OCR invalidation
        self.assertIn((self.page, 0, missing), self.status()['checks'])
        # A stop just after the worker saves has the same effect as success.
        launch.mark_page(self.folder, self.page, {'done': True, 'seen': {(0, missing)}})
        def saved_but_stopped(bit: int, targets: list[str]) -> bool:
            succeed(bit, targets)
            return False
        with mock.patch.object(portable_chapter_ui, 'pcfg'):
            chapter.process_stage = saved_but_stopped
            PortableChapter.run_step(chapter, 8, '翻译', self.page)
        self.set_stage_bits(**{self.page: 7})
        self.assertIn((self.page, 0, missing), self.status()['checks'])

    def test_pause_checks_only_its_planned_saved_pages_and_skips_deleted_or_closing_projects(self) -> None:
        self.set_stage_bits(**{self.page: 13, self.other: 13})
        places = self.status()['found']
        for page, box, reason in places:
            self.assertIn('缺识别', reason)
            launch.mark_page(self.folder, page, {'done': True, 'seen': {(box, reason)}})
        before = self.report.read_bytes()
        queue = SimpleNamespace(running=self.folder, names=[self.page], index=1, translating=False,
                                stopping=True, _closing=False, _config={}, process=None, _drop_process=lambda: None,
                                _end=lambda: None)
        portable_queue.ChapterQueue._on_finished(queue)
        self.assertEqual(self.report.read_bytes(), before)  # Neither page was saved.
        self.set_stage_bits(**{self.page: 15, self.other: 15})
        queue._closing = True
        portable_queue.ChapterQueue._on_finished(queue)
        self.assertEqual(self.report.read_bytes(), before)
        queue._closing = False
        portable_queue.ChapterQueue.stop_running(queue, finish_page=False)
        portable_queue.ChapterQueue._on_finished(queue)
        self.assertEqual(self.report.read_bytes(), before)
        queue._config = {}
        portable_queue.ChapterQueue._on_finished(queue)
        marks = self.status()['marks']
        self.assertEqual(marks[self.page]['seen'], set())
        self.assertEqual(marks[self.other]['seen'], {places[1][1:]})  # Completed outside this run.

    def test_queue_retires_only_pages_its_finished_stage_actually_saved(self) -> None:
        self.set_stage_bits(**{self.page: 7, self.other: 7})
        places = self.status()['found']
        self.assertEqual([entry[:2] for entry in places], [(self.page, 0), (self.other, 0)])
        for page, box, reason in places:
            launch.mark_page(self.folder, page, {'done': True, 'seen': {(box, reason)}})
        before = self.report.read_bytes()
        self.assertEqual(self.status()['checks'], [])
        # The service is not needed to validate saved pages. Never contact a real Ollama.
        with mock.patch.object(portable_queue, 'release_ollama'):
            with self.assertRaises(RuntimeError):
                portable_queue.plan_next_stage(self.folder, {}, set(), (8, [self.page, self.other]))
            self.assertEqual(self.report.read_bytes(), before)
            self.set_stage_bits(**{self.page: 15})
            plan = portable_queue.plan_next_stage(self.folder, {}, set(), (8, [self.page, self.other]))
        self.assertEqual(plan['skip'], {self.other})
        reason = places[0][2]
        got = self.status()['marks']
        self.assertEqual(got[self.page]['seen'], set())
        self.assertEqual(got[self.other]['seen'], {(0, reason)})
        self.set_stage_bits(**{self.page: 7})
        self.assertEqual(self.status()['checks'], [(self.page, 0, reason)])
