import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ballontranslator.utils.io_utils import IMG_EXT, imwrite

from ballontranslator.utils.proj_imgtrans import (
    ProjImgTrans,
    ProjectLoadFailureException,
    ProjectNotSupportedException,
)
from ballontranslator.utils.textblock import TextBlock


class ProjectFileSafetyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.a = self.root / 'A'
        self.b = self.root / 'B'
        self.a.mkdir()
        self.b.mkdir()
        Image.new('RGB', (9, 5), 'red').save(self.a / '01.png')
        self.project = ProjImgTrans(str(self.a))
        self.project.pages['01.png'].append(TextBlock(translation='unsaved A'))
        self.path_a = Path(self.project.proj_path)
        self.path_b = self.b / 'imgtrans_B.json'

    def test_panel_pitch_survives_project_round_trip_and_rejects_damaged_values(self) -> None:
        invalid = (True, False, '22', None, -1, float('inf'), float('nan'), 10 ** 400)
        records = [{'translation': 'legacy'}, {'panel_column_pitch': 21.75}]
        records.extend({'translation': 'kept', 'panel_column_pitch': value} for value in invalid)
        with self.assertLogs('BallonTranslator', level='WARNING'):
            self.project.load_from_dict({'pages': {'01.png': records}})
        self.project.save()
        reopened = ProjImgTrans(str(self.a))
        old, panel, *damaged = reopened.pages['01.png']
        self.assertEqual(old.panel_column_pitch, 0.)
        self.assertEqual(panel.panel_column_pitch, 21.75)
        self.assertEqual([(b.translation, b.panel_column_pitch) for b in damaged], [('kept', 0.)] * len(invalid))
        original = self.path_a.read_bytes()
        for value in invalid:
            with self.subTest(value=value):
                panel.panel_column_pitch = value
                with self.assertRaisesRegex(ValueError, 'panel_column_pitch'):
                    reopened.save()
                self.assertEqual(self.path_a.read_bytes(), original)

    def test_overlay_columns_and_stroke_survive_reopen_and_follow_the_text(self) -> None:
        block = TextBlock(xyxy=[1, 1, 8, 4], label='text', src_is_vertical=True,
                          overlay_columns=[[6, 0, 9, 4], [1, 1, 4, 5]])
        block.stroke_width = .13
        self.project.pages['01.png'].append(block)
        self.project.save()
        old, overlay = ProjImgTrans(str(self.a)).pages['01.png']
        self.assertFalse(old.uses_stroke_mask)
        self.assertTrue(overlay.uses_stroke_mask)
        self.assertTrue(overlay.uses_overlay_layout)
        self.assertFalse(overlay.uses_panel_layout)
        self.assertEqual(overlay.source_stroke_width(), .13)
        overlay.adjust_pos(-3, -1)
        self.assertEqual(overlay.overlay_columns, [[3, -1, 6, 3], [-2, 0, 1, 4]])
        overlay._bounding_rect = [4, 5, 7, 3]
        overlay.sync_xyxy_from_bounding_rect()
        self.assertEqual(overlay.overlay_columns, [[9, 4, 12, 8], [4, 5, 7, 9]])
        self.project.pages['01.png'] = [overlay]
        self.project.save()
        moved, = ProjImgTrans(str(self.a)).pages['01.png']
        self.assertEqual(moved.overlay_columns, overlay.overlay_columns)
        self.assertTrue(moved.uses_overlay_layout)
        overlay.plain_text_panel = True
        self.assertFalse(overlay.uses_overlay_layout)
        self.assertEqual(overlay.source_stroke_width(), 0.)
        overlay.plain_text_panel = False
        for name, value in (('label', 'onomatopoeia'), ('src_is_vertical', False), ('bubble_layout', True)):
            previous = getattr(overlay, name)
            setattr(overlay, name, value)
            self.assertFalse(overlay.uses_stroke_mask)
            setattr(overlay, name, previous)

    def test_detached_marks_are_optional_and_follow_the_saved_columns(self) -> None:
        self.assertNotIn('overlay_marks', TextBlock().to_dict())
        block = TextBlock(xyxy=[1, 1, 8, 4], label='text', src_is_vertical=True,
                          overlay_columns=[[1, 1, 4, 5]], overlay_marks=[[5, 1, 7, 3], [5, 3, 7, 5]])
        self.project.pages['01.png'] = [block]
        self.project.save()
        reopened, = ProjImgTrans(str(self.a)).pages['01.png']
        self.assertEqual(reopened.overlay_marks, block.overlay_marks)
        reopened.adjust_pos(-2, 1)
        self.assertEqual(reopened.overlay_marks, [[3, 2, 5, 4], [3, 4, 5, 6]])
        reopened._bounding_rect = [4, 5, 7, 3]
        reopened.sync_xyxy_from_bounding_rect()
        self.assertEqual(reopened.overlay_marks, [[8, 5, 10, 7], [8, 7, 10, 9]])

    def test_invalid_detached_marks_cannot_replace_an_existing_project(self) -> None:
        records = [{'translation': 'kept', 'overlay_columns': cols, 'overlay_marks': marks}
                   for cols, marks in [([], [[1, 2, 3, 4]]), ([[1, 2, 3, 4]], [[1, True, 3, 4]]),
                                       ([[1, 2, 3, 4]], [[1, 1, 1, 4]]), ([[1, 2, 3, 4]], None)]]
        with self.assertLogs('BallonTranslator', level='WARNING'):
            self.project.load_from_dict({'pages': {'01.png': records}})
        self.project.save()
        original = self.path_a.read_bytes()
        for block, record in zip(self.project.pages['01.png'], records):
            self.assertEqual((block.overlay_marks, block.translation), ([], 'kept'))
            block.overlay_marks = record['overlay_marks']
            with self.assertRaisesRegex(ValueError, 'overlay_marks'):
                self.project.save()
            block.overlay_marks = []
            self.assertEqual(self.path_a.read_bytes(), original)

    def test_invalid_overlay_columns_are_ignored_on_load_and_rejected_on_save(self) -> None:
        invalid = (False, None, '[]', [1], [[0, 1, 2]], [[0, 1, 0, 4]], [[2, 1, 4, 1]],
                   [[0, True, 1, 4]], [[1.5, 2, 4, 8]], [[0, 1, 2 ** 50, 4]],
                   [[1, 1, 3, 2], [4, 1, 6, 4]])
        records = [{'overlay_columns': value, 'translation': 'kept'} for value in invalid]
        with self.assertLogs('BallonTranslator', level='WARNING'):
            self.project.load_from_dict({'pages': {'01.png': records}})
        self.project.save()
        original = self.path_a.read_bytes()
        for block, bad in zip(self.project.pages['01.png'], invalid):
            with self.subTest(bad=bad):
                self.assertEqual((block.overlay_columns, block.translation), ([], 'kept'))
                block.overlay_columns = bad
                with self.assertRaisesRegex(ValueError, 'overlay_columns'):
                    self.project.save()
                block.overlay_columns = []
                self.assertEqual(self.path_a.read_bytes(), original)

    def test_failed_folder_and_explicit_json_open_keep_unsaved_chapter(self) -> None:
        old_identity = self.project.load_identity
        old_image = self.project.img_array
        old_pages = self.project.pages
        for bad_bytes in (b'{"pages":', b'{"pages":{"01.png":{}}}'):
            self.path_b.write_bytes(bad_bytes)
            for open_project in (
                lambda: self.project.load(str(self.b)),
                lambda: self.project.load_from_json(str(self.path_b)),
            ):
                with self.subTest(bad_bytes=bad_bytes):
                    with self.assertRaises((ProjectLoadFailureException, ProjectNotSupportedException)):
                        open_project()
                    self.assertEqual(Path(self.project.proj_path), self.path_a)
                    self.assertIs(self.project.load_identity, old_identity)
                    self.assertIs(self.project.img_array, old_image)
                    self.assertIs(self.project.pages, old_pages)
                    self.project.save()
                    self.assertEqual(self.path_b.read_bytes(), bad_bytes)
                    saved = json.loads(self.path_a.read_bytes())
                    self.assertEqual(saved['pages']['01.png'][0]['translation'], 'unsaved A')

    def test_saved_page_and_portable_first_page_are_checked_before_switch(self) -> None:
        page = self.b / '01.png'
        page.write_bytes(b'broken image')
        for saved_page in ('01.png', None):
            data = {'pages': {page.name: []}, 'current_img': saved_page}
            self.path_b.write_text(json.dumps(data), encoding='utf8')
            with self.subTest(saved_page=saved_page):
                with self.assertRaisesRegex(ProjectLoadFailureException, '01.png'):
                    self.project.load(str(self.b), select_first_on_empty_current=True)
                self.assertEqual(Path(self.project.proj_path), self.path_a)
                self.assertEqual(self.project.pages['01.png'][0].translation, 'unsaved A')

        # The normal JSON entry point preserves an explicitly unselected page.
        self.project.load_from_json(str(self.path_b))
        self.assertIsNone(self.project.current_img)
        self.assertEqual(list(self.project.pages), [page.name])

    def test_new_empty_and_image_folders_do_not_inherit_previous_pages(self) -> None:
        self.project.not_found_pages['missing.png'] = [TextBlock(translation='from A')]
        self.assertTrue(self.project.load(str(self.b)))
        self.assertTrue(self.project.is_empty)
        self.assertIsNone(self.project.current_img)
        self.assertEqual(json.loads(self.path_b.read_bytes())['pages'], {})
        self.assertFalse(self.project.load(str(self.b), select_first_on_empty_current=True))
        fresh = self.root / 'images only'
        fresh.mkdir()
        Image.new('RGB', (3, 6), 'blue').save(fresh / 'new.png')
        self.assertTrue(self.project.load(str(fresh)))
        self.assertEqual(self.project.current_img, 'new.png')
        self.assertEqual(self.project.img_array.shape[:2], (6, 3))

    def test_old_backup_or_pending_file_is_not_mistaken_for_a_new_project(self) -> None:
        for suffix in ('.backup', '.tmp'):
            survivor = Path(str(self.path_b) + suffix)
            survivor.write_bytes(b'recovery data')
            with self.subTest(suffix=suffix):
                with self.assertRaisesRegex(ProjectLoadFailureException, 'imgtrans_B'):
                    self.project.load(str(self.b))
                self.assertFalse(self.path_b.exists())
                self.assertEqual(survivor.read_bytes(), b'recovery data')
                self.assertEqual(Path(self.project.proj_path), self.path_a)
            survivor.unlink()
        with self.assertRaises(ProjectLoadFailureException):
            self.project.load_from_json(str(self.path_b))
        self.assertFalse(self.path_b.exists())

    def test_page_switch_checks_mask_and_repair_before_replacing_pixels(self) -> None:
        page = '02.png'
        Image.new('RGB', (13, 8), 'blue').save(self.a / page)
        self.project.load(str(self.a))
        original = (self.project.img_array, self.project.mask_array, self.project.inpainted_array)
        for folder in ('mask', 'inpainted'):
            image = self.a / folder / page
            image.write_bytes(b'broken image')
            with self.subTest(folder=folder):
                with self.assertRaisesRegex(ProjectLoadFailureException, folder):
                    self.project.set_current_img(page)
                self.assertEqual(self.project.current_img, '01.png')
                self.assertIs(self.project.img_array, original[0])
                self.assertIs(self.project.mask_array, original[1])
                self.assertIs(self.project.inpainted_array, original[2])
            image.unlink()
        Image.new('RGB', (2, 2), 'green').save(self.a / 'inpainted' / page)
        self.project.set_current_img(page)
        self.assertEqual(self.project.inpainted_array.shape[:2], (8, 13))

    def test_all_image_formats_publish_after_encoding_in_destination_directory(self) -> None:
        folder = self.a / 'archive.jpg'
        original = np.full((12, 15, 3), [224, 83, 12], dtype=np.uint8)
        replace = os.replace
        for ext in IMG_EXT:
            with self.subTest(ext=ext), patch('os.replace', wraps=replace) as publish:
                target = folder / ('测试' + ext)
                imwrite(folder / '测试.jpg', original, ext)
                source, destination = map(Path, publish.call_args.args)
                self.assertEqual(destination, target)
                self.assertEqual(source.parent, folder)
                self.assertEqual(source.suffix, '.part')
                self.assertFalse(source.exists())
                with Image.open(target) as image:
                    self.assertEqual(image.size, (15, 12))
                    np.testing.assert_allclose(image.convert('RGB').getpixel((0, 0)), original[0, 0], atol=4)

    def test_failed_encode_or_replace_preserves_previous_image_and_original_error(self) -> None:
        image = self.a / '01.png'
        pixels = np.zeros((5, 9, 3), dtype=np.uint8)
        before = image.read_bytes()
        with patch('cv2.imencode', return_value=(False, None)), self.assertRaises(OSError):
            imwrite(image, pixels)
        self.assertEqual(image.read_bytes(), before)
        self.assertFalse(list(self.a.glob('*.part')))
        with patch('os.replace', side_effect=PermissionError('locked result')), \
                patch('os.unlink', side_effect=PermissionError('locked part')), \
                self.assertRaisesRegex(PermissionError, 'locked result'):
            imwrite(image, pixels)
        self.assertEqual(image.read_bytes(), before)
        self.assertEqual(len(list(self.a.glob('.bt-img-*.part'))), 1)

    def test_reopen_only_discards_old_preparation_not_recovery_or_user_files(self) -> None:
        for i, filename in enumerate(['project.json', 'old-result-01.png', 'notes.txt', 'project.json']):
            folder = self.a / f'.project-save-{i:08d}'
            folder.mkdir()
            (folder / filename).write_bytes(b'saved')
            if i < 3:
                os.utime(folder, (1000000000, 1000000000))
        original = self.path_a.read_bytes()
        self.path_a.write_bytes(b'{')
        with self.assertRaises(ProjectLoadFailureException):
            self.project.load(str(self.a))
        self.assertEqual(len(list(self.a.glob('.project-save-*'))), 4)
        self.path_a.write_bytes(original)
        self.project.load(str(self.a))
        self.assertFalse((self.a / '.project-save-00000000').exists())
        self.assertEqual(len(list(self.a.glob('.project-save-*'))), 3)

    def test_failed_backup_or_final_replace_preserves_official_json_and_allows_retry(self) -> None:
        old = self.path_a.read_bytes()
        backup = Path(str(self.path_a) + '.backup')
        replace = os.replace
        for blocked in (backup, self.path_a):
            def reject_one(src: str, dst: str) -> None:
                if Path(dst) == blocked:
                    raise PermissionError('locked ' + str(dst))
                replace(src, dst)

            before = set(self.a.iterdir())
            with self.subTest(blocked=blocked), patch('os.replace', side_effect=reject_one):
                with self.assertRaises(PermissionError):
                    self.project.save(keep_exist_as_backup=True)
                self.assertEqual(self.path_a.read_bytes(), old)
                self.assertLessEqual(set(self.a.iterdir()) - before, {backup})
        self.project.save(keep_exist_as_backup=True)
        self.assertEqual(backup.read_bytes(), old)
        self.assertEqual(json.loads(self.path_a.read_bytes())['pages']['01.png'][0]['translation'], 'unsaved A')
