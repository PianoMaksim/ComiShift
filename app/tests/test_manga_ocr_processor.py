import copy
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image
import torch

from ballontranslator.modules.exceptions import LLMRequestStopped
from ballontranslator.modules.ocr import ocr_manga, vertical_text as vt
from ballontranslator.modules.translators.trans_local_novel import LocalSakura
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.textblock import TextBlock


class MangaOCRProcessorTests(unittest.TestCase):
    def test_device_selection_before_loading_and_after_each_switch(self) -> None:
        with patch.object(ocr_manga.MangaOCR, 'params', copy.deepcopy(ocr_manga.MangaOCR.params)), \
                patch.object(ocr_manga, 'MangaOcr', autospec=True) as load:
            ocr = ocr_manga.MangaOCR(device='cuda')
            ocr.updateParam('device', 'cpu')
            load.assert_not_called()
            ocr.load_model()
            load.assert_called_once_with(device='cpu')
            ocr.updateParam('device', 'cuda')
            ocr.updateParam('device', 'cpu')
            ocr.updateParam('device', 'cpu')
            ocr.updateParam('device', 'cuda')
            self.assertEqual(load.return_value.to.call_args_list, [call('cuda'), call('cpu'), call('cuda')])
            ocr.unload_model()
            ocr.load_model()
            self.assertEqual(load.call_args_list, [call(device='cpu'), call(device='cuda')])

    def test_legacy_checkpoint_preprocessing_and_recognition(self) -> None:
        # Existing MangaOCR downloads describe the old ViTFeatureExtractor.
        config = {'feature_extractor_type': 'ViTFeatureExtractor', 'do_resize': True,
                  'size': 224, 'resample': 2, 'do_normalize': True,
                  'image_mean': [.5, .5, .5], 'image_std': [.5, .5, .5]}
        image = np.random.default_rng(42).integers(0, 256, (75, 39, 3), dtype=np.uint8)
        model = Mock(device='cpu')
        model.generate.return_value = torch.tensor([[1, 2, 3]])
        tokenizer = Mock()
        tokenizer.decode.return_value = 'こ ん に ち は'
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'preprocessor_config.json').write_text(json.dumps(config), encoding='utf-8')
            with patch.object(ocr_manga.AutoTokenizer, 'from_pretrained', return_value=tokenizer), \
                    patch.object(ocr_manga.VisionEncoderDecoderModel, 'from_pretrained', return_value=model):
                ocr = ocr_manga.MangaOcr(tmp)
                self.assertEqual(ocr(image), 'こんにちは')
        # Match the legacy PIL path; recent ViTImageProcessor defaults to torchvision.
        resized = np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR))
        normalized = (resized.astype(np.float64) / 255).astype(np.float32)
        expected = torch.from_numpy(((normalized - .5) / .5).transpose(2, 0, 1)[None])
        torch.testing.assert_close(model.generate.call_args.args[0], expected, rtol=0, atol=0)
        tokenizer.decode.assert_called_once()
        model.to.assert_called_once_with('cpu')


class DenseJapaneseOCRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.object(ocr_manga.MangaOCR, 'params', copy.deepcopy(ocr_manga.MangaOCR.params)))
        self.enterContext(patch.object(pcfg.module, 'ocr_font_detect', False))
        self.enterContext(patch.object(pcfg.module, 'keep_exist_textlines', False))
        self.enterContext(patch.object(pcfg, 'ocr_sublist', []))
        self.ocr = ocr_manga.MangaOCR(device='cpu')
        self.ocr.model = Mock(return_value='あ' * 10)

    @staticmethod
    def page(count=3, length=20):
        image = np.full((length * 12, count * 20, 3), 255, np.uint8)
        for x in range(5, count * 20, 20):
            for y in range(1, length * 12, 12):
                image[y:y + 9, x:x + 10] = 0
                image[y + 2:y + 5, x + 2:x + 6] = 255
        return image

    @staticmethod
    def box(image, start=0, stop=None):
        h, w = image.shape[:2]
        stop = stop or w
        block = TextBlock(xyxy=[start, 0, stop, h], label='text', det_model='koharu',
                          src_is_vertical=True, _detected_font_size=11.)
        block.set_lines_by_xywh([start, 0, stop - start, h])
        return block

    def test_ordinary_bubble_keeps_whole_crop_and_object(self):
        image = self.page(length=14)
        block = self.box(image)
        block.bubble_layout = True
        saved = image.copy()
        result = self.ocr.run_ocr(image, [block])
        self.assertIs(result[0], block)
        self.ocr.model.assert_called_once()
        np.testing.assert_array_equal(self.ocr.model.call_args.args[0], saved)
        np.testing.assert_array_equal(image, saved)

    @staticmethod
    def annotated(length=14):
        image = np.full((length * 12, 104, 3), 255, np.uint8)
        for x in range(4, 104, 26):
            for y in range(1, length * 12, 12):
                image[y:y + 10, x:x + 10] = 0
                image[y + 2:y + 6, x + 2:x + 8] = 142
                image[y:y + 9, x + 13:x + 17] = 0
                image[y + 2:y + 5, x + 13:x + 17] = 142
        return image

    def test_pale_edges_and_ruby_do_not_join_two_tiers(self):
        row = self.annotated()
        image = np.concatenate((row, np.full_like(row[:22], 255), row))
        original = image.copy()
        self.assertGreater(image[image > 110].std(), 30)
        layout = vt.locate(image, self.box(image))
        self.assertFalse(layout.outlined)
        self.assertEqual([len(r) for r in layout.rows], [4, 4])
        self.assertLess(layout.rows[0][0].end, layout.rows[1][0].start)
        for line in layout.rows:
            for col in line:
                # The body is 10 pixels wide. No second strip of ruby in the crop.
                self.assertEqual(int((col.pixels[:, :, 0] < 105).any(axis=0).sum()), 10)
        np.testing.assert_array_equal(image, original)

    def test_ruby_and_bad_horizontal_hint_near_fifteen_pixels(self):
        image = self.annotated()
        block = self.box(image)
        block.src_is_vertical = False
        block._detected_font_size *= 7
        layout = vt.locate(image, block)
        self.assertGreater(224 * layout.size / image.shape[0], 14)
        self.assertLess(224 * layout.size / image.shape[0], 16)
        self.assertEqual([c.center for c in layout.rows[0]], [87, 61, 35, 9])
        self.assertIsNone(vt.locate(self.page(length=14), self.box(self.page(length=14))))

    @staticmethod
    def night_scene():
        image = np.full((360, 110, 3), 35, np.uint8)
        image[::10] = 160
        for x in range(6, 110, 22):
            for y in range(2, 350, 15):
                image[y + 1:y + 13, x - 1:x + 12] = 253
                image[y + 2:y + 12, x:x + 11] = 10
                image[y + 4:y + 8, x + 2:x + 9] = 253
        return image

    def test_contrast_recovers_columns_from_merged_dark_background(self):
        for inverse in (True, False):
            with self.subTest(inverse=inverse):
                image = self.night_scene()
                if inverse:
                    image = 255 - image
                block = self.box(image)
                block._detected_font_size = 12
                original = image.copy()
                layout = vt.locate(image, block)
                self.assertTrue(layout.outlined)
                self.assertEqual([c.center for c in layout.rows[0]], [99, 77, 55, 33, 11])
                self.assertAlmostEqual(layout.size, 12.5)
                np.testing.assert_array_equal(original, image)

    def test_outline_over_mixed_background_uses_ink_only(self):
        image = self.page(length=20)
        image[::2][image[::2] == 255] = 163
        layout = vt.locate(image, self.box(image))
        self.assertTrue(layout.outlined)
        self.assertEqual(len(layout.rows[0]), 3)
        self.assertFalse(np.any(layout.rows[0][0].pixels == 163))

    def test_red_cores_survive_ocr_cleanup_without_recoloring_source(self):
        image = np.full((52, 30, 3), 248, np.uint8)
        image[10:25, 8:20] = [240, 68, 68]
        image[30:46, 8:20] = [25, 25, 25]
        original = image.copy()
        mask, crop = vt._outline_ink(image, np.asarray(Image.fromarray(image).convert('L')), 16)
        self.assertTrue(mask[15, 10])
        self.assertLess(int(crop[15, 10, 0]), 75)
        self.assertTrue(mask[36, 10])
        self.assertFalse(mask[0, 0])
        self.assertEqual(int(crop[0, 0, 0]), 255)
        np.testing.assert_array_equal(original, image)

    def test_tight_regular_columns_override_bad_detector_gap(self):
        # Three pixels between 15-pixel columns, versus two between glyphs.
        image = np.full((272, 90, 3), 255, np.uint8)
        for x in range(1, 90, 18):
            for y in range(1, 272, 17):
                image[y:y + 15, x:x + 15] = 0
                image[y + 2:y + 13, x + 2:x + 13] = 255
        block = self.box(image)
        block.src_is_vertical = False
        block._detected_font_size = 110
        layout = vt.locate(image, block)
        self.assertEqual(len(layout.rows[0]), 5)
        self.assertAlmostEqual(layout.pitch, 17)

    def test_one_narrow_strip_is_not_enough_to_establish_ruby(self):
        image = self.annotated()
        image[:, 29:] = 255
        ink = image[:, :, 0] < 100
        self.assertEqual(vt._ruby_columns(ink, vt._runs(ink, .016)), [])

    def test_bubble_outline_and_exterior_never_reach_recognizer(self):
        body = self.page(count=3, length=20)
        image = np.full((305, 60, 3), 255, np.uint8)
        image[:240] = body
        image[254:257] = 0
        image[258:, ::2] = 0
        block = self.box(image)
        block.bubble_layout = True
        saved = image.copy()
        clean = np.full_like(image, 255)
        clean[:240] = body
        reference = vt.locate(clean, self.box(clean))
        layout = vt.locate(image, block)
        self.assertEqual(len(layout.rows[0]), 3)
        for actual, expected in zip(layout.rows[0], reference.rows[0]):
            self.assertEqual((actual.start, actual.end), (expected.start, expected.end))
            np.testing.assert_array_equal(actual.pixels, expected.pixels)
        result, = self.ocr.run_ocr(image, [block])
        self.assertEqual(result.get_text(), 'あ' * 60)
        self.assertEqual(self.ocr.model.call_count, 6)
        np.testing.assert_array_equal(image, saved)

    def test_bubble_crop_repaints_exterior_inside_the_side_padding(self) -> None:
        clean = self.page()
        image = clean.copy()
        image[:, :4] = 24  # outside the bubble, inside the left column's padding
        block = self.box(image)
        block.bubble_layout = True
        expected = vt.locate(clean, block).rows[0][-1].pixels
        before = image.copy()
        actual = vt.locate(image, block).rows[0][-1].pixels
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(image, before)

    def test_small_notch_at_bubble_edge_keeps_touching_ink(self) -> None:
        gray = np.zeros((100, 100), np.uint8)
        gray[10:90, 10:90] = 245
        gray[40:48, 10:18] = 0
        interior = vt._paper_interior(gray, 245)
        self.assertTrue(interior[44, 14])
        self.assertFalse(interior[44, 9])

    def test_large_notch_between_lobes_excludes_exterior(self) -> None:
        gray = np.zeros((100, 100), np.uint8)
        gray[10:90, 10:90] = 245
        gray[35:65, 10:40] = 0
        interior = vt._paper_interior(gray, 245)
        self.assertFalse(interior[50, 25])
        self.assertTrue(interior[50, 45])

    def test_dark_paper_does_not_define_a_bubble_interior(self) -> None:
        gray = np.full((80, 80), 150, np.uint8)
        gray[:, :10] = 20
        self.assertIsNone(vt._paper_interior(gray, 150))

    def test_night_scene_checks_connectivity_across_box_edge(self) -> None:
        # The apparent left-hand letters join the scenery outside the box.
        image = np.full((360, 140, 3), 35, np.uint8)
        image[:, 30:] = self.night_scene()
        for y in range(2, 350, 15):
            image[y + 1:y + 13, 8:23] = 253
            image[y + 2:y + 12, 8:22] = 10
        block = self.box(image, start=8)
        block._detected_font_size = 12
        layout = vt.locate(image, block)
        self.assertEqual([c.center for c in layout.rows[0]], [129, 107, 85, 63, 41])

    def test_night_crop_needs_stronger_rim_than_column_search(self) -> None:
        gray = np.full((120, 50), 255, np.uint8)
        gray[20:36, 10:26] = 0
        gray[18:20, 10:26] = 145  # partial rim visible on three sides
        gray[60:76, 10:26] = 0
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        proposal, _ = vt._rim_components(gray, False)
        self.assertTrue(proposal[25, 15])
        ink, crop = vt._outline_ink(rgb, gray, 16, isolate=True)
        self.assertFalse(ink[25, 15])
        self.assertEqual(int(crop[25, 15, 0]), 255)
        self.assertTrue(ink[65, 15])

    def test_stroke_confirmed_polarity_beats_higher_coverage_noise(self) -> None:
        gray = np.full((240, 50), 127, np.uint8)
        strokes = np.zeros_like(gray, bool)
        strokes[::4, 5:17] = strokes[::4, 28:40] = True
        noise = strokes.copy()
        noise[1::4] = strokes[::4]
        for inverse in (False, True):
            candidates = [(strokes, 12.), (noise, 3.)]
            with self.subTest(inverse=inverse), patch.object(
                vt, '_rim_components', side_effect=candidates[::-1] if inverse else candidates,
            ):
                polarity, ink, _ = vt._scene_columns(gray, np.zeros_like(gray, bool), 12.)
                self.assertEqual(polarity, inverse)
                np.testing.assert_array_equal(ink, strokes)

    def test_detached_tail_does_not_change_pitch_or_force_retry(self):
        image = np.full((300, 60, 3), 255, np.uint8)
        image[:240] = self.page()
        image[264:265, 5:15] = 0
        image[267:270, :] = 0
        image[241:243, 33:35] = 0  # nearby punctuation
        block = self.box(image)
        block.bubble_layout = True
        layout = vt.locate(image, block)
        self.assertEqual(len(layout.rows), 1)
        self.assertEqual([c.end for c in layout.rows[0]], [238, 243, 238])
        result, = self.ocr.run_ocr(image, [block])
        self.assertEqual(result.get_text(), 'あ' * 60)
        self.assertEqual(self.ocr.model.call_count, 6)

    def test_many_small_speckles_do_not_veto_corroborated_column_widths(self):
        gray = np.full((480, 350), 40, np.uint8)
        mask = np.zeros_like(gray, bool)
        for x in (10, 130, 250):
            mask[::4, x:x + 73] = True
        with patch.object(vt, '_rim_components', return_value=(mask, 17.)):
            proposal = vt._scene_columns(gray, np.zeros_like(mask), 78.)
            self.assertEqual(len(proposal[2]), 3)
            self.assertIsNone(vt._scene_columns(gray, np.zeros_like(mask), 20.))
            mask[:, 100:] = False
            self.assertIsNone(vt._scene_columns(gray, np.zeros_like(mask), 78.))

    @staticmethod
    def outlined_page(columns: int, rows: int) -> np.ndarray:
        image = np.full((rows * 28, columns * 48, 3), 35, np.uint8)
        for x in range(12, image.shape[1], 48):
            for y in range(4, image.shape[0], 28):
                image[y - 2:y + 22, x - 2:x + 24] = 254
                image[y:y + 20, x:x + 22] = 9
                image[y + 5:y + 15, x + 4:x + 18] = 254
        return image

    @classmethod
    def speckled_column(cls) -> np.ndarray:
        image = cls.outlined_page(1, 20)
        for y in range(1, len(image) - 4, 5):
            for x in (2, 6, 39, 43):
                image[y - 1:y + 3, x - 1:x + 3] = 250
                image[y:y + 2, x:x + 2] = 5
        return image

    def test_recover_middle_column_widened_by_lights_between_glyphs(self) -> None:
        source = self.outlined_page(3, 20)
        for y in range(4, len(source), 28):
            source[y + 20:y + 24, 78:98] = 254
            source[y + 21:y + 23, 80:96] = 9
        for image in (source, 255 - source):
            original = image.copy()
            block = self.box(image)
            block._detected_font_size = 24
            layout = vt.locate(image, block)
            self.assertIsNotNone(layout)
            self.assertTrue(layout.outlined)
            right, middle, left = layout.rows[0]
            self.assertEqual([right.center, middle.center, left.center], [119, 71, 23])
            # The extra marks near the outer strokes must not reach OCR.
            np.testing.assert_array_equal(right.pixels, middle.pixels)
            np.testing.assert_array_equal(left.pixels, middle.pixels)
            self.assertEqual(int((middle.pixels[:, :, 0] < 100).sum()), 20 * (22 * 20 - 14 * 10))
            np.testing.assert_array_equal(original, image)

    def test_single_night_column_uses_repeated_glyphs_despite_fine_speckles(self) -> None:
        image = self.speckled_column()
        block = self.box(image)
        block._detected_font_size = 24
        layout = vt.locate(image, block)
        self.assertIsNotNone(layout)
        column, = layout.rows[0]
        self.assertEqual((column.center, column.start, column.end), (23, 4, 556))
        self.assertEqual(layout.pitch, 28)
        self.ocr.model.return_value = 'あ' * 5
        result, = self.ocr.run_ocr(image, [block])
        self.assertEqual(result.get_text(), 'あ' * 20)
        self.assertEqual(self.ocr.model.call_count, 4)

    def test_single_night_column_requires_more_than_a_few_marks_or_solid_windows(self) -> None:
        sparse = self.speckled_column()
        sparse[110:, 10:37] = 35
        windows = self.speckled_column()
        for y in range(4, len(windows), 28):
            windows[y + 5:y + 15, 16:30] = 9
        for image in (sparse, windows):
            block = self.box(image)
            block._detected_font_size = 24
            self.assertIsNone(vt.locate(image, block))

    def test_dense_night_uses_inner_strokes_after_wide_rims_fail_size_check(self) -> None:
        image = self.outlined_page(3, 13)
        block = self.box(image)
        block._detected_font_size = 24
        layout = vt.locate(image, block)
        self.assertIsNotNone(layout)
        self.assertGreater(224 * layout.size / len(image), 15)
        self.assertEqual([c.center for c in layout.rows[0]], [119, 71, 23])
        # Two surviving tracks may not be substituted for a whole three-column box.
        image[:, 48:96] = 35
        self.assertIsNone(vt.locate(image, block))

    def test_night_rechecks_an_oversized_hint_against_repeated_ink(self) -> None:
        for count in (1, 2):
            image = self.outlined_page(count, 13)
            block = self.box(image)
            block._detected_font_size = 29  # Too large by itself to qualify for OCR crops.
            layout = vt.locate(image, block)
            self.assertIsNotNone(layout)
            self.assertTrue(layout.outlined)
            self.assertEqual([c.center for c in layout.rows[0]], [71, 23][-count:])
            self.assertEqual(layout.pitch, 28)
            self.assertLess(224 * layout.size / len(image), 17)
            # A short column cannot certify its own need for splitting.
            short = image[:11 * 28]
            block = self.box(short)
            block._detected_font_size = 29
            self.assertIsNone(vt.locate(short, block))

    def test_borderline_night_column_needs_more_density_than_multiple_columns(self) -> None:
        for count in (1, 2):
            image = self.outlined_page(count, 13)
            block = self.box(image)
            block._detected_font_size = 29
            measured = vt.locate(image, block)
            self.assertIsNotNone(measured)
            # At 16.6 pixels per glyph an isolated column can still be
            # read intact. A neighbouring column adds pressure on the crop.
            measured.size = 27.
            with patch.object(vt, '_recover_night_scene', return_value=measured):
                self.assertIs(vt.locate(image, block), None if count == 1 else measured)

    def test_night_rescue_aborts_if_isolation_loses_one_columns_fine_strokes(self) -> None:
        image = self.outlined_page(2, 13)
        block = self.box(image)
        block._detected_font_size = 29
        recovered = vt.locate(image, block)
        self.assertIsNotNone(recovered)
        recovered.rows[0][-1].density[:] = 2
        with patch.object(vt, '_recover_night_scene', return_value=recovered):
            self.assertIsNone(vt.locate(image, block))

    def test_verified_night_ink_caps_only_an_overestimated_free_caption_after_ocr(self) -> None:
        image = self.outlined_page(2, 13)
        block = self.box(image)
        block.font_size = block._detected_font_size = 29.
        original = copy.deepcopy(block)
        layout = vt.locate(image, block)
        self.assertIsNotNone(layout)
        result, = self.ocr.run_ocr(image, [block])
        self.assertIsNot(result, block)
        self.assertEqual((result.font_size, result._detected_font_size), (layout.size, layout.size))
        self.assertEqual((block.font_size, block._detected_font_size), (29., 29.))
        self.assertEqual(result.xyxy, original.xyxy)
        np.testing.assert_array_equal(result.lines, original.lines)
        self.assertIs(vt.output_block(image, [block], layout, False), block)
        self.assertIs(vt.output_block(np.full_like(image, 255), [block], layout, True), block)
        for field, value in (('bubble_layout', True), ('bubble_shape', {}), ('plain_text_panel', True),
                             ('overlay_columns', [[58, 2, 84, 362], [10, 2, 36, 362]]),
                             ('translation', '保留'), ('_detected_font_size', layout.size * 1.03)):
            candidate = copy.deepcopy(block)
            setattr(candidate, field, value)
            with self.subTest(field=field):
                self.assertIs(vt.output_block(image, [candidate], layout, True), candidate)

    def test_night_recovery_requires_all_confirmed_overlay_columns_in_order(self) -> None:
        image = self.outlined_page(2, 13)
        block = self.box(image)
        block._detected_font_size = 24
        block.overlay_columns = [[58, 2, 84, 362], [10, 2, 36, 362]]
        self.assertEqual([c.center for c in vt.locate(image, block).rows[0]], [71, 23])
        block.overlay_columns = [[58, 2, 84, 362]]
        self.assertIsNone(vt.locate(image, block))
        block.overlay_columns = [[58, 2, 84, 362], [26, 2, 52, 362]]
        self.assertIsNone(vt.locate(image, block))

    def test_night_recovery_ignores_only_narrow_slivers_between_glyph_columns(self) -> None:
        clean = self.outlined_page(2, 13)
        block = self.box(clean)
        block._detected_font_size = 24
        reference = vt.locate(clean, block).rows[0]
        # Narrow interior fragments are noise. Half a glyph or a clipped
        # edge column can be real lettering, so preserve the whole box.
        for x, width, split in ((45, 4, True), (42, 10, True), (42, 11, False), (2, 5, False)):
            image = clean.copy()
            for y in (4, 110, 212):
                image[y - 2:y + 20, x - 2:x + width + 2] = 254
                image[y:y + 18, x:x + width] = 9
                image[y + 4:y + 14, x:x + width - 3] = 254
            for tracks in ([], [[58, 2, 84, 362], [10, 2, 36, 362]]):
                block.overlay_columns = tracks
                with self.subTest(x=x, width=width, tracks=tracks):
                    layout = vt.locate(image, block)
                    if not split:
                        self.assertIsNone(layout)
                        continue
                    self.assertIsNotNone(layout)
                    self.assertEqual([col.center for col in layout.rows[0]], [71, 23])
                    for col, original in zip(layout.rows[0], reference):
                        np.testing.assert_array_equal(col.pixels, original.pixels)
            # Removing a slim band must not silently discard a confirmed track.
            block.overlay_columns = [[58, 2, 84, 362], [38, 2, 56, 362], [10, 2, 36, 362]]
            self.assertIsNone(vt.locate(image, block))

    def test_night_recovery_handles_gray_outlines_without_inventing_missing_columns(self) -> None:
        image = self.outlined_page(2, 13)
        image[image == 254] = 187
        block = self.box(image)
        block._detected_font_size = 24
        saved = image.copy()
        layout = vt.locate(image, block)
        self.assertIsNotNone(layout)
        right, left = layout.rows[0]
        self.assertEqual((right.center, left.center), (71, 23))
        np.testing.assert_array_equal(left.pixels, right.pixels)
        self.assertEqual(int((left.pixels[:, :, 0] < 100).sum()), 13 * (22 * 20 - 14 * 10))
        np.testing.assert_array_equal(image, saved)
        image[:, :48] = 35
        self.assertIsNone(vt.locate(image, block))

    def test_night_recovery_returns_whole_crop_when_an_outer_column_is_missing(self) -> None:
        full = self.outlined_page(3, 13)
        for start in (0, 96):
            with self.subTest(start=start):
                image = full.copy()
                image[:, start:start + 48] = 35
                block = self.box(image)
                block._detected_font_size = 24
                self.assertIsNone(vt.locate(image, block))
                self.ocr.model.reset_mock()
                self.ocr.run_ocr(image, [block])
                self.ocr.model.assert_called_once()
                np.testing.assert_array_equal(self.ocr.model.call_args.args[0], image)

    def test_night_recovery_skips_bubbles_panels_horizontal_and_short_text(self) -> None:
        image = self.speckled_column()
        for key, value in (('bubble_layout', True), ('bubble_shape', {}), ('plain_text_panel', True),
                           ('src_is_vertical', False)):
            block = self.box(image)
            block._detected_font_size = 24
            setattr(block, key, value)
            with self.subTest(key=key):
                self.assertIsNone(vt.locate(image, block))
        short = self.outlined_page(3, 11)
        block = self.box(short)
        block._detected_font_size = 24
        self.assertIsNone(vt.locate(short, block))

    def test_bubble_retries_a_single_excess_character_without_deleting_text(self):
        image = self.page(count=1, length=10)
        column = vt.Column(10, 1, 118, image, np.ones(120))
        layout = vt.Columns([[column]], 11., 255., False, 12., bubble=True)
        self.ocr.model.side_effect = ['あ' * 10 + '、', 'い' * 5, 'う' * 5]
        self.assertEqual(vt.read(layout, self.ocr.model), 'い' * 5 + 'う' * 5)
        self.ocr.model.side_effect = ['あ' * 10 + '、', '', '']
        self.assertEqual(vt.read(layout, self.ocr.model), 'あ' * 10 + '、')

    def test_interior_single_character_after_a_large_space_survives(self):
        image = np.full((308, 20, 3), 255, np.uint8)
        image[:240] = self.page(count=1)
        image[263:267, 6:13] = 0
        image[290:294] = 0
        block = self.box(image)
        block.bubble_layout = True
        column = vt.locate(image, block).rows[0][0]
        self.assertEqual(column.end, 267)
        self.assertTrue(np.any(column.pixels[-8:] == 0))

    def test_near_vertical_limit_applies_in_both_directions(self):
        image = self.page()
        block = self.box(image)
        for sign in (-1, 1):
            block.angle = sign * 8
            self.assertIsNotNone(vt.locate(image, block))
            block.angle = sign * 9
            self.assertIsNone(vt.locate(image, block))

    def test_aligned_gutter_does_not_merge_vertically_offset_passages(self):
        row = self.page()
        image = np.full((row.shape[0] + 24, row.shape[1] * 2, 3), 255, np.uint8)
        image[:-24, 60:] = image[24:, :60] = row
        right, left = self.box(image, 60), self.box(image, 0, 60)
        right.xyxy[3] -= 24
        left.xyxy[1] += 24
        a, b = vt.locate(image, right), vt.locate(image, left)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertFalse(vt._same_passage(image, right, left, a, b))
        self.assertEqual(len(list(vt.regions(image, [right, left], True))), 2)

    def test_horizontal_sfx_blank_and_invalid_boxes_are_not_split(self):
        image = self.page()
        horizontal = image.transpose(1, 0, 2).copy()
        block = self.box(horizontal)
        block.src_is_vertical = False
        self.assertIsNone(vt.locate(horizontal, block))
        block = self.box(image)
        block.label = 'sfx'
        self.assertIsNone(vt.locate(image, block))
        self.assertIsNone(vt.locate(np.zeros_like(image), self.box(image)))
        self.assertIsNone(vt.locate(image, self.box(image, 23, 12)))

    def test_strokes_override_bad_direction_and_sevenfold_size(self):
        image = self.page()
        block = self.box(image)
        block.src_is_vertical = False
        block._detected_font_size *= 7
        layout = vt.locate(image, block)
        self.assertEqual([c.center for c in layout.rows[0]], [50, 30, 10])
        self.assertAlmostEqual(layout.pitch, 12)
        result, = self.ocr.run_ocr(image, [block])
        self.assertEqual(result.get_text(), 'あ' * 60)
        self.assertTrue(result.src_is_vertical)
        self.assertLess(result._detected_font_size, 13)
        self.assertFalse(block.src_is_vertical)

    def test_ink_bridge_never_silently_discards_the_edge_columns(self):
        image = self.page(count=6)
        image[45:62, 14:26] = 0
        self.assertIsNone(vt.locate(image, self.box(image)))

    def test_single_long_column_retries_an_inconsistent_count(self):
        image = self.page(count=1)
        block = self.box(image)
        block.bubble_layout = True
        self.ocr.model.side_effect = ['短', '誤', '一' * 7, '二' * 6, '三' * 7]
        result, = self.ocr.run_ocr(image, [block])
        self.assertIs(result, block)
        self.assertEqual(result.get_text(), '一' * 7 + '二' * 6 + '三' * 7)
        self.assertEqual(self.ocr.model.call_count, 5)

    def test_tiny_column_retries_with_padding(self):
        pixels = self.page(count=1, length=2)
        column = vt.Column(10, 1, 22, pixels, np.ones(24))
        layout = vt.Columns([[column]], 11., 255., False, 12.)
        self.ocr.model.side_effect = ['繰り返し', '甲乙']
        self.assertEqual(vt.read(layout, self.ocr.model), '甲乙')
        self.assertGreater(self.ocr.model.call_args.args[0].shape[0], 24)

    def test_short_sparse_column_reaches_reader_in_order(self) -> None:
        for background in ('paper', 'bubble', 'outline'):
            for x in (5, 25):
                with self.subTest(background=background, x=x):
                    image = self.page(count=4)
                    # Neither sparse glyph has enough ink to pass a threshold
                    # based on the height of the three long columns.
                    image[:, x:x + 10] = 255
                    for y in (1, 13):
                        image[y + 4, x:x + 10] = 55
                        image[y:y + 9, x + 4:x + 6] = 55
                    if background == 'outline':
                        image[::2][image[::2] == 255] = 163
                    block = self.box(image)
                    block.bubble_layout = background == 'bubble'
                    layout = vt.locate(image, block)
                    self.assertEqual([c.center for c in layout.rows[0]], [70, 50, 30, 10])
                    self.ocr.model.side_effect = lambda crop: ('ない' if np.any(
                        (crop[:, :, 0] > 0) & (crop[:, :, 0] < 100)) else 'あ')
                    result, = self.ocr.run_ocr(image, [block])
                    self.assertEqual(result.get_text().count('ない'), 1)
                    self.assertEqual(result.get_text().endswith('ない'), x == 5)

    def test_thin_outline_at_column_start_is_never_cut_off(self) -> None:
        image = self.page()
        image[:48, 25:35] = 255
        for y in range(1, 48, 12):
            for x in range(9):
                image[y + x, 25 + x:27 + x] = 35
        image[::2][image[::2] == 255] = 163
        self.ocr.run_ocr(image, [self.box(image)])
        # The first four glyphs may arrive in a column or in a whole-box retry.
        self.assertTrue(any(np.count_nonzero((c.args[0][:, :, 0] > 0) & (c.args[0][:, :, 0] < 100)) >= 4 * 9 * 2
                            or np.array_equal(c.args[0], image) for c in self.ocr.model.call_args_list))

    def test_space_below_end_of_neighbour_does_not_start_a_second_tier(self) -> None:
        image = self.page(count=2, length=23)
        image[12 * 10:, :20] = 255
        image[12 * 15:12 * 16, 20:] = 255
        layout = vt.locate(image, self.box(image))
        self.assertEqual([[c.center for c in row] for row in layout.rows], [[30, 10]])
        self.assertGreater(layout.rows[0][0].end, 22 * 12)

    def test_ordinary_projection_cannot_drop_a_measured_overlay_column(self) -> None:
        image = self.page()
        image[:, 20:40] = 255
        block = self.box(image)
        block.overlay_columns = [[x, 0, x + 10, len(image)] for x in (45, 25, 5)]
        self.ocr.run_ocr(image, [block])
        self.ocr.model.assert_called_once()
        np.testing.assert_array_equal(self.ocr.model.call_args.args[0], image)

    def test_incomplete_overlay_tracks_do_not_hide_an_extra_short_column(self) -> None:
        image = self.page()
        image[24:, :20] = 255
        block = self.box(image)
        block.overlay_columns = [[x, 0, x + 10, len(image)] for x in (45, 25)]
        layout = vt.locate(image, block)
        self.assertEqual([c.center for c in layout.rows[0]], [50, 30, 10])

    def test_halftone_columns_outside_overlay_tracks_retry_the_whole_box(self) -> None:
        image = self.page(count=5)
        image[:, :20] = image[:, 40:60] = 255
        # Staggered dots fill two apparent columns, one in a gutter and one outside.
        for y in range(2, len(image) - 2, 5):
            for left in (5, 10, 45, 50):
                x = left + 2 * (y % 2)
                image[y:y + 3, x:x + 3] = 0
        image[::2][image[::2] == 255] = 163
        block = self.box(image)
        block.overlay_columns = [[x, 0, x + 10, len(image)] for x in (85, 65, 25)]
        self.ocr.run_ocr(image, [block])
        self.ocr.model.assert_called_once()
        np.testing.assert_array_equal(self.ocr.model.call_args.args[0], image)

    def test_short_column_recovery_ignores_an_isolated_thin_scratch(self) -> None:
        image = self.page(count=4).repeat(2, axis=0).repeat(2, axis=1)
        image[:, :40] = 255
        image[7:9, 5:18] = 0
        block = self.box(image)
        block._detected_font_size = 22
        layout = vt.locate(image, block)
        self.assertEqual([c.center for c in layout.rows[0]], [140, 100, 60])

    def test_thin_outlined_edges_confirm_width_of_narrow_dense_strokes(self) -> None:
        image = np.full_like(self.page(), 255)
        for x in (5, 25, 45):
            for y in range(1, len(image), 12):
                image[y:y + 6, x + 2:x + 8] = 0
                image[y + 1, x:x + 10] = 0
        image[::2][image[::2] == 255] = 163
        layout = vt.locate(image, self.box(image))
        self.assertIsNotNone(layout)
        self.assertEqual([c.center for c in layout.rows[0]], [50, 30, 10])

    def test_unoutlined_background_does_not_extend_short_overlay_column(self) -> None:
        image = self.page()
        image[24:, :20] = 255
        image[::2][image[::2] == 255] = 165
        image[64:235, :18] = 165
        for y in range(84, 221, 12):
            image[y:y + 8, 6:14] = 30
        block = self.box(image)
        block.overlay_columns = [[45, 0, 55, 240], [25, 0, 35, 240], [5, 0, 15, 24]]
        layout = vt.locate(image, block)
        self.assertEqual([c.center for c in layout.rows[0]], [50, 30, 10])
        self.assertLessEqual(layout.rows[0][-1].end, 24)

    def test_wide_background_cannot_set_the_column_width_after_isolation(self) -> None:
        image = self.page()
        image[::2][image[::2] == 255] = 163
        noise = np.zeros(image.shape[:2], bool)
        noise[:, 5:55] = True
        with patch.object(vt, '_outline_ink', return_value=(noise, image)):
            self.assertIsNone(vt.locate(image, self.box(image)))

    def test_empty_middle_column_discards_successful_neighbours(self) -> None:
        image = self.page()
        image[:, 20:40][image[:, 20:40] == 0] = 35

        def recognize(crop):
            if crop.shape == image.shape:
                return '全文'
            return '' if (crop == 35).any() else 'あ' * 10

        self.ocr.model.side_effect = recognize
        result, = self.ocr.run_ocr(image, [self.box(image)])
        self.assertGreater(self.ocr.model.call_count, 2)
        self.assertEqual(result.get_text(), '全文')
        np.testing.assert_array_equal(self.ocr.model.call_args.args[0], image)

    def test_unreadable_fragment_falls_back_to_whole_original_box(self):
        image = self.page(count=1)
        block = self.box(image)
        self.ocr.model.side_effect = ['', '', '', '', '', '原文']
        result, = self.ocr.run_ocr(image, [block])
        self.assertIs(result, block)
        self.assertEqual(result.get_text(), '原文')
        np.testing.assert_array_equal(self.ocr.model.call_args.args[0], image)

    def test_full_page_rejoins_contiguous_fragments_only(self):
        image = self.page(count=6)
        blocks = [self.box(image, 60), self.box(image, 0, 60)]
        result, = self.ocr.run_ocr(image, blocks)
        self.assertEqual(result.xyxy, [0, 0, 120, 240])
        self.assertEqual(len(result.lines), 2)
        self.assertEqual(result.get_text(), 'あ' * 120)
        self.assertEqual(blocks[0].xyxy, [60, 0, 120, 240])
        image[:, 59:61] = 0
        self.assertEqual(len(self.ocr.run_ocr(image, blocks)), 2)

    def test_joined_panel_uses_the_whole_rows_horizontal_column_spacing(self):
        image = self.page(count=6)
        blocks = [self.box(image, 60), self.box(image, 0, 60)]
        for block in blocks:
            block.plain_text_panel = True
            block.panel_column_pitch = 19.
        result, = self.ocr.run_ocr(image, blocks)
        self.assertEqual(result.panel_column_pitch, 20.)
        self.assertEqual(blocks[0].panel_column_pitch, 19.)
        self.assertEqual(result.get_text(), 'あ' * 120)

    def test_overlay_group_is_never_merged_across_an_aligned_gutter(self) -> None:
        image = self.page(count=6)
        for index in (0, 1):
            blocks = [self.box(image, 60), self.box(image, 0, 60)]
            x = blocks[index].xyxy[0]
            blocks[index].overlay_columns = [[x + c, 0, x + c + 10, 240] for c in (45, 25, 5)]
            self.assertTrue(blocks[index].uses_overlay_layout)
            self.assertEqual(len(list(vt.regions(image, blocks, True))), 2)

    def test_preserve_selected_existing_and_bubble_boxes(self):
        image = self.page(count=6)
        for mode in ('selection', 'existing', 'bubble_layout', 'bubble_shape', 'translation', 'rich_text', 'region_mask'):
            with self.subTest(mode=mode):
                blocks = [self.box(image, 60), self.box(image, 0, 60)]
                if mode not in ('selection', 'existing'):
                    setattr(blocks[1], mode, True)
                with patch.object(pcfg.module, 'keep_exist_textlines', mode == 'existing'):
                    result = self.ocr.run_ocr(image, blocks, split_textblk=mode == 'selection')
                self.assertEqual(len(result), 2)
                for old, new in zip(blocks, result):
                    self.assertIs(old, new)

    def test_stacked_rows_read_top_first_then_right_to_left(self):
        row = self.page()
        image = np.concatenate([row, np.full_like(row[:18], 255), row])
        rows = vt.locate(image, self.box(image)).rows
        self.assertEqual([[c.center for c in line] for line in rows], [[50, 30, 10]] * 2)
        self.assertLess(rows[0][0].end, rows[1][0].start)

    def test_only_short_finished_columns_end_paragraphs_through_sakura(self):
        image = self.page(count=5)
        image[120:, :80] = 255
        source = ['始。', '続き', '末。', '（心）', '終']

        def recognize(*args):
            return ocr_manga.post_process(' '.join(source.pop(0)))

        with patch.object(vt, '_read_column', side_effect=recognize):
            block, = self.ocr.run_ocr(image, [self.box(image)])
        self.assertEqual(block.get_text(), '始。続き末。\n（心）\n終')
        answer = {'done': True, 'done_reason': 'stop', 'response': '开始。继续结束。\n（心）\n完'}
        with patch('ballontranslator.modules.translators.trans_local_novel.LOCAL_OLLAMA_URL',
                   'http://127.0.0.1:1'), patch.dict('os.environ', OLLAMA_HOST='127.0.0.1:1'), \
                patch.object(LocalSakura, '_generate', return_value=answer):
            LocalSakura('日本語', '简体中文').translate_textblk_lst([block], full_page=True)
        self.assertEqual(block.translation, answer['response'])

    def test_cancel_between_crops_restores_all_original_text(self):
        image = self.page(count=6)
        blocks = [self.box(image, 60), self.box(image, 0, 60)]
        event = Event()
        self.ocr.set_stop_event(event)
        for block in blocks:
            block.text = ['保存済']
        self.ocr.model.side_effect = lambda img: event.set() or '中断'
        with self.assertRaises(LLMRequestStopped):
            self.ocr.run_ocr(image, blocks)
        self.ocr.model.assert_called_once()
        self.assertEqual([b.text for b in blocks], [['保存済'], ['保存済']])
        self.assertEqual([b.xyxy for b in blocks], [[60, 0, 120, 240], [0, 0, 60, 240]])

    def test_stop_during_final_inference_prevents_commit(self):
        event = Event()
        self.ocr.set_stop_event(event)
        self.ocr.model.side_effect = lambda img: event.set() or '中断'
        block = self.box(self.page(length=10))
        block.text = '保存済'
        with self.assertRaises(LLMRequestStopped):
            self.ocr.run_ocr(self.page(length=10), [block])
        self.assertEqual(block.text, '保存済')


if __name__ == '__main__':
    unittest.main()
