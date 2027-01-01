"""Selection matching, lettering scale and mask ownership across detection passes."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np

import tests.test_selected_run as selected
from ballontranslator.modules.ocr import vertical_text
from ballontranslator.modules.textdetector import hand_drawn
from ballontranslator.ui import module_manager as mm
from ballontranslator.ui.selected_detection import DetectionPage
from ballontranslator.ui.selected_run import SelectionRun
from ballontranslator.utils.textblock import TextBlock


class RecoveryTests(selected.DrawnCase):
    def add_other(self, region):
        other = deepcopy(region)
        x, y, u, v = other.xyxy
        other._bounding_rect = [x, y, u - x, v - y]
        other.set_lines_by_xywh(other._bounding_rect)
        other.text, other.translation = ['日本語'], '已翻译'
        self.t.project.pages[self.t.project.current_img].append(other)
        return self.t.manager.addTextBlock(other)

    def test_overlap_cutoff_is_sixty_percent(self):
        block = TextBlock([100, 100, 200, 200], label='text')
        self.assertIsNone(hand_drawn.match_block([60, 100, 159, 200], [block]))
        self.assertIs(hand_drawn.match_block([60, 100, 160, 200], [block]), block)

    def test_tilted_word_allows_extra_width_but_not_an_unrelated_panel(self):
        block = TextBlock([100, 35, 134, 185], angle=18, label='text')
        rect = [72, 23, 162, 197]
        self.assertIs(hand_drawn.match_block(rect, [block]), block)
        self.assertIsNone(hand_drawn.match_block([0, 0, 300, 200], [block]))
        block.angle = 0
        self.assertIsNone(hand_drawn.match_block(rect, [block]))

    def test_overlapping_translated_neighbour_not_a_second_target(self):
        neighbour = TextBlock([240, 20, 295, 135], label='text', det_model='koharu',
                              _bounding_rect=[240, 20, 55, 115])
        self.detector.detect.return_value[1].append(neighbour)
        old = self.add_other(neighbour)
        before = self.case._box(old)
        item = self.case._draw(261, 15, 100, 130)
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        self.assertEqual(list(run.blocks[0].xyxy), self.source.xyxy)
        self.assertFalse(self.case.worker._drawn_page.needs_detector(run))
        self.assertEqual(self.case._box(old), before)

    def test_redraw_over_wrong_frame_repairs_under_it_without_removing_old_item(self):
        for panel in (False, True):
            with self.subTest(panel=panel):
                self.source.plain_text_panel = panel
                self.case.worker._drawn_page = None
                peer = self.add_other(self.source)
                before = self.case._box(peer)
                run, _ = self.case._dispatch([self.case._draw()])
                self.assertTrue(run.successful)
                data = run.blocks[0].region_inpaint_dict
                self.assertIsNotNone(data)
                self.assertTrue(np.all(data['inpainted'][30:45, 30:40] == 42))
                self.assertEqual(self.case._box(peer), before)

    def test_saved_pixels_and_neighbours_detached_emphasis_are_preserved(self):
        other = TextBlock([272, 20, 308, 140], label='text', det_model='koharu',
                          src_is_vertical=True, overlay_columns=[[272, 20, 308, 140]],
                          overlay_marks=[[315, 50, 320, 55]])
        self.add_other(other)
        self.mask[50:55, 315:320] = 255
        self.t.project.mask_array.fill(0)
        self.t.project.mask_array[90:93, 328:331] = 255
        self.t.project.inpainted_array[90:93, 328:331] = 83
        run, _ = self.case._dispatch([self.case._draw()])
        self.assertTrue(run.successful)
        data = run.blocks[0].region_inpaint_dict
        self.assertIsNotNone(data)
        self.assertFalse(data['mask'][30:35, 5:10].any())
        self.assertTrue(np.all(data['mask'][70:73, 18:21] == 255))
        self.assertTrue(np.all(data['inpainted'][70:73, 18:21] == 83))
        self.assertTrue(np.all(data['inpainted'][30:45, 30:40] == 42))

    def test_keeping_existing_text_lines_invalidates_page_cache(self):
        item = self.case._draw()
        for keep in (False, False, True):
            with patch.object(mm.cfg_module, 'keep_exist_textlines', keep):
                run, _ = self.case._dispatch([item])
                self.assertTrue(run.successful)
        self.assertEqual(self.detector.detect.call_count, 2)

    def test_cache_prepares_a_single_passage_unless_existing_lines_are_kept(self):
        right = TextBlock([235, 5, 340, 195], label='text', det_model='koharu',
                          src_is_vertical=True, _detected_font_size=24, plain_text_panel=True)
        left = deepcopy(right)
        left.xyxy = [127, 5, 232, 195]
        image = self.t.project.img_array
        image.fill(255)
        self.detector.detect.return_value = self.mask, [right, left]

        def columns(page, block):
            tracks = [vertical_text.Column(block.xyxy[2] - 16 - 36 * i, 5, 195, None, None)
                      for i in range(3)]
            return vertical_text.Columns([tracks], 24, 255, False, 25)
        with patch.object(vertical_text, 'locate', columns):
            for keep in (False, True):
                with patch.object(mm.cfg_module, 'keep_exist_textlines', keep):
                    cached = DetectionPage.detect(self.t.project, self.detector, (keep,))
                    self.assertEqual(len(cached.blocks), 2 if keep else 1)
                    if not keep:
                        self.assertEqual(cached.blocks[0].xyxy, [127, 5, 340, 195])
                        self.assertEqual(cached.blocks[0].panel_column_pitch, 36)
        self.assertEqual(right.xyxy, [235, 5, 340, 195])

    def test_missing_page_and_local_detections_use_saved_source_not_display_size(self):
        peer = deepcopy(self.source)
        peer.xyxy = [10, 5, 75, 165]
        peer.font_size = 32
        self.add_other(peer)
        item = self.case._draw()
        for size, panel, expected in ((21.5, False, 19), (31., False, 31.), (21.5, True, 21.5)):
            raw = deepcopy(self.source)
            raw.plain_text_panel = panel
            raw._detected_font_size = raw.font_size = size
            with self.subTest(size=size, panel=panel), patch(
                    'ballontranslator.ui.selected_detection.measure_block', return_value=raw):
                run = SelectionRun.capture(self.t.host, [item], 2)
                run.prepare_drawn([], None)
                result = run.blocks[0]
                self.assertAlmostEqual(result._detected_font_size, expected)
                self.assertAlmostEqual(result.font_size, expected)
                self.assertEqual(raw._detected_font_size, size)

    def test_local_crop_ignores_covered_neighbour_and_shares_source_size(self):
        right = deepcopy(self.source)
        right.font_size = right._detected_font_size = 21.5
        peer = TextBlock([240, 20, 295, 135], label='text', det_model='koharu',
                         src_is_vertical=True, _detected_font_size=19)
        self.add_other(peer)
        item = self.case._draw(261, 15, 100, 130)
        # The full image missed the intended dialogue. The retry finds both.
        offset = 261 - round(130 * .35)
        candidates = deepcopy([peer, right])
        for b in candidates:
            b.adjust_pos(-offset, 0)
        self.detector.detect.side_effect = [
            (self.mask, [peer]), (self.mask[:145 + round(130 * .35), offset:], candidates)]
        run, _ = self.case._dispatch([item])
        self.assertTrue(run.successful)
        self.assertEqual(self.detector.detect.call_count, 2)
        self.assertEqual(run.blocks[0].xyxy, right.xyxy)
        self.assertEqual(run.blocks[0]._detected_font_size, 19)
