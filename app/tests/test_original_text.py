"""Whole-page preservation through the staged OCR / translation / repair boundary."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from ballontranslator.modules.exceptions import PageTranslationError
from ballontranslator.modules.translators.base import translate_page_blocks
from ballontranslator.ui import module_manager as mm
from ballontranslator.ui.text_engine.local_review import record_layout_review
from ballontranslator.utils.config import RunStatus
from ballontranslator.utils.original_text import mark_originals, non_japanese, original_area
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class OriginalTextTests(unittest.TestCase):
    def test_classify_the_whole_source_and_keep_ocr_failures_distinct(self):
        for text in ('！', '!!', '…！', '⋯♪', '「」', '・', '…\n!', '80%', '８０％',
                     'WINTER JOURNEY', 'ｓｏｋｚ＿ｚｃｒｉｏｍｅ'):
            self.assertTrue(non_japanese(text), text)
        for text in ('', ' \n', 'っ', 'ー', 'ッ', 'ｰ', 'ｯ', '々', '第2話', '80％の確率',
                     '!!\nあ', 'ㇰ', '𠮷', '神', 'Aあ', 'カタカナ', '㐀'):
            self.assertFalse(non_japanese(text), text)

    def test_never_overwrite_manual_or_forced_choices(self):
        blocks = [TextBlock(text=['！！'], **kw) for kw in
                  ({'translation': '手改'}, {'rich_text': '<b>改</b>'}, {'keep_original': False}, {})]
        mark_originals(blocks)
        self.assertEqual([b.keep_original for b in blocks], [None, None, False, True])
        self.assertEqual(blocks[0].translation, '手改')
        self.assertEqual(blocks[1].rich_text, '<b>改</b>')

    def test_legacy_and_invalid_flags_do_not_suppress_translation(self):
        legacy = TextBlock(text=['!'])
        self.assertNotIn('keep_original', legacy.to_dict())
        for invalid in ('false', 1, {'value': True}):
            with patch.object(mm.LOGGER, 'warning') as warn:
                block = TextBlock(text=['!'], keep_original=invalid)
            warn.assert_called_once()
            self.assertIsNone(block.keep_original)
            legacy.keep_original = invalid
            with self.assertRaises(ValueError):
                legacy.to_dict()
        self.assertIs(TextBlock(text=['！'], keep_original=True, translation='手改').keep_original, False)

    def test_damaged_held_ink_remains_explicitly_empty_after_reload(self):
        with patch.object(mm.LOGGER, 'warning') as warn:
            block = TextBlock(text=['！'], keep_original=True, kept_mask=[1, 10, 10, 4, 8, 'broken'])
        warn.assert_called_once()
        self.assertEqual(block.kept_mask, [])
        self.assertEqual(TextBlock(**block.to_dict()).kept_mask, [])
        self.assertIsNone(TextBlock(text=['！'], keep_original=True).kept_mask)

    def test_report_retains_ocr_text_and_does_not_count_it_as_a_gap(self):
        with TemporaryDirectory() as folder:
            project = SimpleNamespace(directory=folder, current_img='a')
            item = SimpleNamespace(idx=3, blk=TextBlock(text=['…！'], keep_original=True), toPlainText=lambda: '')
            expected = [{'文字框': 4, '请检查': ['已保留原图，识别为「…！」']}]
            self.assertEqual(record_layout_review(project, [item]), expected)
            self.assertEqual(json.loads(Path(folder, '排版复核.json').read_text('utf8'))['a'], expected)

    def test_kept_edges_and_marks_take_priority_only_at_their_source(self):
        kept = TextBlock([8, 10, 20, 40], text=['!'], keep_original=True,
                         overlay_columns=[[8, 10, 20, 40]], overlay_marks=[[23, 12, 26, 16]])
        other = TextBlock([18, 0, 31, 50], text=['字'])
        mask = original_area([kept, other], (60, 90))
        self.assertTrue(mask[15, 19])
        self.assertTrue(mask[15, 24])
        self.assertTrue(mask[11, 7])
        self.assertFalse(mask[17, 24])
        self.assertFalse(mask[15, 89])
        self.assertIsNone(original_area([other], (60, 90)))

    def test_error_number_is_an_editor_position_even_after_filtering(self):
        blocks = [TextBlock(text=[text], keep_original=flag)
                  for text, flag in [('♪', True), ('話', None), ('…', True), ('雨', None)]]
        translator = Mock()
        translator.translate_textblk_lst.side_effect = PageTranslationError('failed', 2)
        with self.assertRaises(PageTranslationError) as error:
            translate_page_blocks(translator, blocks, project=None, page_key='a')
        self.assertEqual(error.exception.box, 4)
        self.assertEqual([b.get_text() for b in translator.translate_textblk_lst.call_args.args[0]], ['話', '雨'])


class PageStagesTests(unittest.TestCase):
    page = '01.png'

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        for name in (self.page, '02.png'):
            Image.new('RGB', (128, 96), 'black').save(self.folder / name)
        self.project = project = ProjImgTrans(str(self.folder))
        project.pages[self.page] = [TextBlock([10, 20, 36, 60]), TextBlock([80, 20, 118, 60])]
        self.lines = ['♪', '雨']
        project.set_page_progress(self.page, RunStatus.FIN_DET)
        self.mask = np.zeros((96, 128), np.uint8)
        self.mask[20:60, 10:36] = self.mask[20:60, 80:118] = 255
        project.save_mask(self.page, self.mask)
        self.enterContext(patch.multiple(mm.cfg_module, enable_detect=False, enable_translate=False,
                                         enable_ocr=False, enable_inpaint=False,
                                         translate_source='日本語', translate_target='简体中文'))
        translator = mm.TranslateThread()
        translator.translator = self.translator = Mock(low_vram_mode=False, lang_target='简体中文')
        self.translator.is_computational_intensive.return_value = True
        self.translator.translate_textblk_lst.side_effect = self.translate
        self.repair = Mock()
        # Simulate a uniform-paper fill crossing the boundary of an enlarged crop.
        self.repair.inpaint.side_effect = lambda img, mask, blocks: np.full_like(img, 128)
        self.worker = mm.ImgtransThread(SimpleNamespace(), SimpleNamespace(ocr=SimpleNamespace(run_ocr=self.ocr)),
                                       translator, SimpleNamespace(inpainter=self.repair))
        self.worker.pages_to_process = [self.page]
        self.worker.process_idx_to_page_idx = {}

    def ocr(self, image, blocks):
        for block, text in zip(blocks, self.lines):
            block.text = [text]
        return blocks

    def translate(self, blocks, **kwargs):
        for block in blocks:
            block.translation = '译'

    def run_stage(self, stage):
        self.worker.imgtrans_proj = self.project
        with patch.object(mm.cfg_module, 'enable_' + stage, True):
            self.worker._imgtrans_pipeline()
        self.assertFalse(self.worker.isStopRequested())
        self.project.save()
        self.project = ProjImgTrans(str(self.folder))
        self.project.set_current_img('02.png')
        self.project.set_current_img(self.page)

    def test_fresh_detection_cannot_opt_retained_textlines_into_original_artwork(self):
        # Both OCR results qualify. Only the new detection owns a new mask.
        existing, fresh = self.project.pages[self.page]
        self.project.pages[self.page] = [existing]
        self.lines = ['♪', '♪']
        self.worker.textdetect_thread.textdetector = SimpleNamespace(
            detect=lambda image, project: (self.mask.copy(), [fresh]))
        with patch.object(mm.cfg_module, 'enable_detect', True), \
                patch.object(mm.pcfg.module, 'keep_exist_textlines', True):
            self.run_stage('ocr')
        saved = {b.xyxy[0]: b for b in self.project.pages[self.page]}
        self.assertIsNone(saved[10].keep_original)
        self.assertIs(saved[80].keep_original, True)
        self.assertEqual(self.project.mask_array[24, 20], 255)
        self.assertEqual(self.project.mask_array[24, 90], 0)

    def test_mixed_page_persists_choice_across_processes_and_keeps_original_pixels(self):
        self.run_stage('ocr')
        first, other = self.project.pages[self.page]
        self.assertIs(first.keep_original, True)
        self.assertIsNone(other.keep_original)
        self.assertEqual(first.get_text(), '♪')
        self.assertEqual(self.project.mask_array[24, 20], 0)
        self.assertEqual(self.project.mask_array[24, 90], 255)
        self.run_stage('translate')
        request = self.translator.translate_textblk_lst.call_args.args[0]
        self.assertEqual([b.get_text() for b in request], ['雨'])
        self.assertEqual([b.translation for b in self.project.pages[self.page]], ['', '译'])
        self.run_stage('inpaint')
        self.assertEqual(len(self.repair.inpaint.call_args.args[2]), 1)
        self.assertTrue(np.all(self.project.inpainted_array[20:60, 10:36] == 0))
        self.assertTrue(np.all(self.project.inpainted_array[20:60, 80:118] == 128))

    def test_second_ocr_reserves_new_ink_without_overwriting_the_first_record(self):
        self.run_stage('ocr')
        first, second = self.project.pages[self.page]
        previous = first.kept_mask
        self.assertTrue(previous)
        self.assertIsNone(second.kept_mask)
        self.assertFalse(self.project.mask_array[:, :64].any())
        remaining = mm.pack_mask(self.project.mask_array)
        self.assertTrue(remaining)
        # Recognising a second symbol triggers a fresh assignment on a page
        # whose first symbol has already been removed from the working mask.
        self.lines[1] = '！'
        self.run_stage('ocr')
        first, second = self.project.pages[self.page]
        self.assertEqual(first.kept_mask, previous)
        self.assertEqual(second.kept_mask, remaining)
        self.assertFalse(self.project.mask_array.any())

    def test_kept_ink_survives_ocr_save_and_repair_until_translation(self):
        from ballontranslator.utils.erase_mask import pack_mask

        self.run_stage('ocr')
        original = self.project.pages[self.page][0]
        record = pack_mask(self.mask[:, :64])
        self.assertEqual(original.kept_mask, record)
        self.assertIsNone(original.erase_mask)
        self.run_stage('inpaint')
        original = self.project.pages[self.page][0]
        self.assertEqual(original.kept_mask, record)
        self.assertFalse(self.project.mask_array[:, :64].any())
        original.translation = '手改'
        original.keep_original = False
        original.adjust_pos(30, 12)
        self.run_stage('inpaint')
        first, other = self.project.pages[self.page]
        self.assertEqual(first.erase_mask, record)
        self.assertNotIn('kept_mask', first.to_dict())
        np.testing.assert_array_equal(self.project.mask_array, self.mask)
        self.assertTrue(other.erase_mask)
        # Once consumed the reserve must not undo a later manual restoration.
        self.project.mask_array[20:60, 10:36] = 0
        self.project.save_mask(self.page, self.project.mask_array)
        self.run_stage('inpaint')
        self.assertFalse(self.project.mask_array[:, :64].any())

    def test_missing_ink_after_legacy_override_stops_the_page(self):
        self.run_stage('ocr')
        original = self.project.pages[self.page][0]
        original.kept_mask = None
        original.keep_original = False
        original.translation = '译'
        self.worker.imgtrans_proj = self.project
        with patch.object(mm, '_create_page_error_dialog') as notice, \
                patch.object(mm.cfg_module, 'enable_inpaint', True):
            self.worker._imgtrans_pipeline()
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(self.worker.inpaint_counter, 0)
        self.assertFalse(self.project.get_page_progress(self.page, RunStatus.FIN_INPAINT))
        self.assertIn('第 1 框', str(notice.call_args.args[0]))
        self.repair.inpaint.assert_not_called()

    def test_queue_only_defers_missing_legacy_ink_and_retries_after_repair(self):
        self.run_stage('ocr')
        legacy, neighbour = self.project.pages[self.page]
        legacy.kept_mask, legacy.keep_original, legacy.translation = None, False, '原译'
        self.worker.pages_to_process.append('02.png')
        self.project.pages['02.png'] = [TextBlock([10, 20, 36, 60])]
        self.project.save_mask('02.png', self.mask)
        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(mm.shared, 'HEADLESS', True), \
                patch.object(mm, '_create_page_error_dialog') as show:
            self.run_stage('inpaint')
            show.assert_not_called()
        saved = self.project.pages[self.page][0]
        self.assertTrue(saved.needs_source_repair)
        self.assertIsNone(saved.erase_mask)
        self.assertEqual(saved.translation, '原译')
        self.assertTrue(neighbour.erase_mask)
        self.assertTrue(self.project.pages['02.png'][0].erase_mask)
        self.assertEqual(self.worker.inpaint_counter, 2)
        self.project.save_mask(self.page, self.mask)
        self.run_stage('inpaint')
        repaired = self.project.pages[self.page][0]
        self.assertTrue(repaired.erase_mask)
        self.assertFalse(repaired.needs_source_repair)
        self.assertIsNone(repaired.kept_mask)

    def test_queue_missing_legacy_ink_does_not_swallow_a_write_failure(self):
        self.run_stage('ocr')
        block = self.project.pages[self.page][0]
        block.kept_mask, block.keep_original, block.translation = None, False, '译'
        self.worker.imgtrans_proj = self.project
        with patch.dict(os.environ, BT_STAGE_PAGES='pages.json'), patch.object(mm.shared, 'HEADLESS', True), \
                patch.object(mm.cfg_module, 'enable_inpaint', True), \
                patch.object(self.project, 'save_inpainted', side_effect=OSError('disk full')), \
                patch.object(mm, '_create_page_error_dialog') as show:
            self.worker._imgtrans_pipeline()
        self.assertTrue(self.worker.isStopRequested())
        self.assertEqual(self.worker.inpaint_counter, 0)
        self.assertIsInstance(show.call_args.args[0], OSError)
        self.assertIsNone(block.kept_mask)

    def test_neighbour_ink_does_not_validate_a_missing_legacy_mask(self):
        self.run_stage('ocr')
        original, neighbour = self.project.pages[self.page]
        original.kept_mask, original.keep_original, original.translation = None, False, '译'
        original.adjust_pos(70, 0)
        neighbour.erase_mask = mm.pack_mask(self.project.load_mask_by_imgname(self.page))
        self.worker.imgtrans_proj = self.project
        with patch.object(mm, '_create_page_error_dialog') as notice, patch.object(mm.cfg_module, 'enable_inpaint', True):
            self.worker._imgtrans_pipeline()
        self.assertTrue(self.worker.isStopRequested())
        self.assertIn('第 1 框', str(notice.call_args.args[0]))
        self.repair.inpaint.assert_not_called()

    def test_failed_image_write_restores_mask_before_releasing_held_ink(self):
        self.run_stage('ocr')
        block = self.project.pages[self.page][0]
        block.keep_original, block.translation = False, '译'
        before = self.project.load_mask_by_imgname(self.page)
        self.worker.imgtrans_proj = self.project
        with patch.object(mm, '_create_page_error_dialog') as notice, patch.object(mm.cfg_module, 'enable_inpaint', True), \
                patch.object(self.project, 'save_inpainted', side_effect=OSError('failed write')) as save:
            self.worker._imgtrans_pipeline()
        save.assert_called_once()
        notice.assert_called_once()
        self.assertTrue(self.worker.isStopRequested())
        self.assertIsNone(block.erase_mask)
        self.assertTrue(block.kept_mask)
        np.testing.assert_array_equal(before, self.project.load_mask_by_imgname(self.page))

    def test_held_strokes_are_not_published_when_repair_fails(self):
        self.run_stage('ocr')
        block = self.project.pages[self.page][0]
        block.keep_original, block.translation = False, '译'
        self.repair.inpaint.side_effect = RuntimeError('failed repair')
        self.worker.imgtrans_proj = self.project
        with patch.object(mm, '_create_page_error_dialog'), patch.object(mm.cfg_module, 'enable_inpaint', True):
            self.worker._imgtrans_pipeline()
        self.assertTrue(self.worker.isStopRequested())
        self.assertIsNone(block.erase_mask)
        self.assertTrue(block.kept_mask)
        self.assertFalse(self.project.load_mask_by_imgname(self.page)[:, :64].any())

    def test_dragging_kept_art_over_a_neighbour_never_removes_owned_ink(self):
        self.run_stage('ocr')
        self.run_stage('inpaint')
        kept, neighbour = self.project.pages[self.page]
        previous = neighbour.erase_mask
        self.assertTrue(previous)
        before = self.project.mask_array.copy()
        kept.adjust_pos(65, 0)
        self.run_stage('inpaint')
        np.testing.assert_array_equal(self.project.mask_array, before)
        self.assertEqual(self.project.pages[self.page][1].erase_mask, previous)
        self.assertTrue(np.all(self.project.inpainted_array[20:60, 80:118] == 128))

    def test_all_kept_page_completes_with_original_image_without_inference(self):
        self.lines = ['…！', '１２３']
        for stage in ('ocr', 'translate', 'inpaint'):
            self.run_stage(stage)
        self.translator.translate_textblk_lst.assert_not_called()
        self.repair.inpaint.assert_not_called()
        self.assertTrue(self.project.get_page_progress(self.page, RunStatus.FIN_ALL))
        self.assertFalse(self.project.mask_array.any())
        np.testing.assert_array_equal(self.project.inpainted_array, self.project.img_array)

    def test_ocr_progress_waits_for_the_new_mask(self):
        observed = []
        project = self.project

        def read_mask(count):
            observed.append((count, project.load_mask_by_imgname(self.page)[24, 20]))

        self.worker.update_ocr_progress.connect(read_mask)
        self.run_stage('ocr')
        self.assertEqual(observed, [(1, 0)])

    def test_a_failed_mask_write_cannot_publish_ocr_completion(self):
        with patch.object(self.project, 'save_mask', side_effect=OSError('busy')):
            with self.assertRaises(OSError):
                self.run_stage('ocr')
        self.assertFalse(self.project.get_page_progress(self.page, RunStatus.FIN_OCR))
        self.assertEqual(self.worker.ocr_counter, 0)

    def test_other_languages_are_unaffected(self):
        for source, target in [('English', '简体中文'), ('日本語', 'English')]:
            with patch.multiple(mm.cfg_module, translate_source=source, translate_target=target):
                self.run_stage('ocr')
            self.assertIsNone(self.project.pages[self.page][0].keep_original)
            np.testing.assert_array_equal(self.project.mask_array, self.mask)

    def test_completed_old_page_does_not_change_to_kept(self):
        self.project.update_page_progress(self.page, RunStatus.FIN_INPAINT)
        self.run_stage('ocr')
        self.assertIsNone(self.project.pages[self.page][0].keep_original)
        np.testing.assert_array_equal(self.project.mask_array, self.mask)

    def test_explicit_override_persists_through_ocr_and_retranslation(self):
        self.project.pages[self.page][0].keep_original = False
        self.run_stage('ocr')
        self.run_stage('translate')
        self.assertIs(self.project.pages[self.page][0].keep_original, False)
        self.assertEqual(self.project.pages[self.page][0].translation, '译')
        self.assertEqual(self.project.mask_array[24, 20], 255)
