"""Selection geometry and image-only recovery for right-click OCR."""

import doctest
import unittest

import cv2
import numpy as np

from ballontranslator.modules.textdetector import hand_drawn
from ballontranslator.modules.textdetector.hand_drawn import has_multiple, is_blank, match_block, measure_block
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.textblock import TextBlock


class HandDrawnTests(unittest.TestCase):
    def test_examples(self) -> None:
        self.assertEqual(doctest.testmod(hand_drawn).failed, 0)

    def test_constant_paper_in_selection_skips_ocr_only_inside_image(self) -> None:
        for tone in (0, 128, 255):
            image = np.full((20, 40, 3), tone, np.uint8)
            image[:, 20:] = 255 - tone
            self.assertTrue(is_blank(image, (-5, -3, 20, 20)))
            self.assertTrue(is_blank(image, (20, 0, 55, 30)))
            self.assertFalse(is_blank(image, (10, 10, 21, 20)))
            self.assertTrue(is_blank(image, (-10, 0, -1, 20)))
            self.assertIsNone(measure_block(image, [-5, -3, 20, 20]))

    def test_one_dot_even_in_one_colour_channel_is_not_blank(self) -> None:
        image = np.full((40, 40, 3), 255, np.uint8)
        image[19, 19, 2] = 254
        self.assertFalse(is_blank(image, [0, 0, 20, 20]))
        self.assertTrue(is_blank(image, [0, 0, 19, 19]))

    def test_faint_single_stroke_and_light_ink_are_preserved(self) -> None:
        for paper, ink in ((255, 252), (0, 255), (32, 36)):
            image = np.full((60, 80, 3), paper, np.uint8)
            cv2.line(image, (30, 22), (48, 22), (ink,) * 3, 2)
            self.assertFalse(is_blank(image, [0, 0, 80, 60]))
            self.assertIsNotNone(measure_block(image, [0, 0, 80, 60]))

    def test_text_and_bubble_extents_with_size_and_position_errors(self) -> None:
        bubble = BubbleShape.rectangle((20, 40, 200, 300))
        target = TextBlock(xyxy=[90, 75, 140, 275], bubble_shape=bubble, bubble_layout=True)
        other = TextBlock(xyxy=[245, 100, 315, 350])
        for x, y, w, h in ((90, 75, 50, 200), bubble.frame):
            for scale, dx, dy in ((1., 0, 0), (1.2, 0, 0), (.8, 0, 0),
                                  (1., .2, .2), (1., -.2, .1)):
                with self.subTest(x=x, scale=scale, dx=dx, dy=dy):
                    left = x + w * ((1 - scale) / 2 + dx)
                    top = y + h * ((1 - scale) / 2 + dy)
                    rect = [left, top, left + w * scale, top + h * scale]
                    self.assertIs(match_block(rect, [other, target]), target)
        self.assertEqual(target.xyxy, [90, 75, 140, 275])
        self.assertEqual(target.bubble_shape, bubble)

    def test_independent_text_in_one_selection_must_not_pick_a_winner(self) -> None:
        first = TextBlock(xyxy=[0, 0, 60, 100])
        second = TextBlock(xyxy=[70, 30, 90, 80])
        for pair in ([first, second], [second, first]):
            self.assertIsNone(match_block([0, 0, 100, 100], pair))
            self.assertTrue(has_multiple([0, 0, 100, 100], pair))
            self.assertFalse(has_multiple([0, 0, 72, 100], pair))
        self.assertFalse(has_multiple([0, 0, 100, 100], []))
        self.assertIs(match_block([0, 0, 72, 100], [first, second]), first)

    def test_passing_overlap_or_tiny_island_does_not_steal_selection(self) -> None:
        block = TextBlock(xyxy=[40, 40, 100, 200])
        self.assertIsNone(match_block([99, 20, 150, 200], [block]))
        self.assertIsNone(match_block([0, 0, 400, 500], [block]))
        self.assertIsNone(match_block([60, 80, 80, 100], [block]))
        self.assertIsNone(match_block([40, 40, 100, 200], []))

    def test_plain_vertical_and_horizontal_tracks_against_frame_aspect(self) -> None:
        page = np.full((130, 170, 3), 250, np.uint8)
        for x in (35, 80, 125):
            page[24:106, x:x + 11] = (15, 35, 25)
        for vertical in (True, False):
            image = page if vertical else page.transpose((1, 0, 2)).copy()
            block = measure_block(image, [0, 0, *image.shape[1::-1]])
            self.assertEqual(block.src_is_vertical, vertical)
            self.assertEqual(block.vertical, vertical)
            self.assertEqual(block.label, 'text')
            self.assertEqual(round(block._detected_font_size), 12)
            np.testing.assert_equal(block.fg_colors, [15, 35, 25])
            self.assertFalse(block.bubble_layout)

    def test_light_on_dark_panel_keeps_polarity_and_column_pitch(self) -> None:
        image = np.full((168, 100, 3), 15, np.uint8)
        for x in (15, 45, 75):
            for y in range(10, 155, 20):
                image[y:y+12, x:x+14] = 245
        block = measure_block(image, [0, 0, 100, 168])
        self.assertTrue(block.uses_panel_layout)
        self.assertEqual(block.panel_column_pitch, 30)
        np.testing.assert_equal(block.fg_colors, [245, 245, 245])
        self.assertFalse(block.uses_overlay_layout)
        self.assertEqual(block.xyxy, [0, 0, 100, 168])

    def test_closed_bubble_can_extend_layout_but_not_ocr(self) -> None:
        image = np.full((310, 300, 3), 45, np.uint8)
        cv2.ellipse(image, (160, 160), (65, 95), 0, 0, 360, (255,) * 3, -1)
        for y in range(105, 215, 21):
            image[y:y+13, 152:168] = 0
        before = image.copy()
        block = measure_block(image, [135, 95, 186, 235])
        self.assertTrue(block.bubble_layout)
        self.assertFalse(block.uses_panel_layout)
        l, t, w, h = block.bubble_shape.frame
        self.assertLess(l, 135)
        self.assertGreater(l + w, 186)
        self.assertLess(t, 95)
        self.assertGreater(t + h, 235)
        self.assertLessEqual(abs(l + w / 2 - 160), 2)
        self.assertLessEqual(abs(t + h / 2 - 160), 2)
        self.assertTrue(135 <= block.xyxy[0] < block.xyxy[2] <= 186)
        self.assertTrue(95 <= block.xyxy[1] < block.xyxy[3] <= 235)
        around_rim = measure_block(image, [94, 64, 226, 256])
        self.assertTrue(around_rim.bubble_layout)
        self.assertEqual(around_rim.xyxy, block.xyxy)
        multi = measure_block(image, [135, 95, 186, 235], allow_bubble=False)
        self.assertFalse(multi.bubble_layout)
        self.assertEqual(multi.xyxy, [135, 95, 186, 235])
        np.testing.assert_array_equal(before, image)

    def test_partial_frame_does_not_dictate_direction_or_size(self) -> None:
        image = np.full((150, 100, 3), 250, np.uint8)
        image[:40] = 12
        for y in range(56, 126, 22):
            image[y:y+14, 42:58] = 12
        block = measure_block(image, [0, 0, 100, 150])
        self.assertTrue(block.src_is_vertical)
        self.assertEqual(round(block._detected_font_size), 17)
        self.assertEqual(block.xyxy, [0, 0, 100, 150])

    def test_does_not_expand_into_a_rectangle_or_an_open_contour(self) -> None:
        image = np.full((180, 160, 3), 20, np.uint8)
        image[10:170, 25:135] = 255
        image[35:145, 78:88] = 0
        self.assertFalse(measure_block(image, [45, 25, 115, 155]).bubble_layout)
        image[:] = 20
        cv2.ellipse(image, (80, 90), (54, 79), 0, 0, 360, (255,) * 3, -1)
        image[0:20, 75:85] = 255
        image[35:145, 78:88] = 0
        self.assertFalse(measure_block(image, [45, 25, 115, 155]).bubble_layout)

    def test_outline_and_red_fill_are_sampled_separately(self) -> None:
        yy, xx = np.mgrid[:216, :104]
        image = np.stack((65 + xx // 2, 120 + yy // 4, 94 + (xx + yy) // 4), axis=2).astype(np.uint8)
        for x in (20, 64):
            for y in range(20, 200, 30):
                image[y-3:y+19, x-3:x+21] = 245
                image[y:y+16, x:x+18] = (200, 8, 8)
        block = measure_block(image, [10, 14, 94, 193])
        self.assertTrue(block.uses_overlay_layout)
        self.assertEqual(len(block.overlay_columns), 2)
        np.testing.assert_equal(block.fg_colors, [200, 8, 8])
        np.testing.assert_equal(block.bg_colors, [245, 245, 245])
        self.assertGreater(block.stroke_width, 0)
