"""Distinguish missing overlay ink from similarly coloured scenery."""

import json
import unittest

import cv2
import numpy as np

from ballontranslator.modules.textdetector import overlay
from ballontranslator.modules.inpaint.base import filter_mask_by_bboxes, stroke_mask_region
from ballontranslator.utils.io_utils import json_dump_nested_obj
from ballontranslator.utils.textblock import TextBlock


class OverlayCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        # A column of outlined T shapes with room for side notes and artwork.
        self.page = np.full((161, 117, 3), (90, 145, 145), np.uint8)
        ink = np.zeros(self.page.shape[:2], np.uint8)
        for y in (20, 54, 88, 122):
            ink[y:y + 3, 50:68] = 1
            ink[y:y + 18, 57:61] = 1
        self.support = cv2.dilate(ink, np.ones((5, 5), np.uint8)) != 0
        self.page[self.support] = 255
        self.page[ink != 0] = 0

    def repair_mask(self) -> np.ndarray:
        block = TextBlock(xyxy=[8, 10, 109, 150], label='text', src_is_vertical=True)
        x, y, r, b = block.xyxy
        region = overlay._overlay_ink_region(self.page, block, self.support[y:b, x:r])
        self.assertIsNotNone(region)
        mask = np.zeros_like(self.support)
        x, y, r, b = region.box
        mask[y:b, x:r] = region.mask != 0
        self.assertTrue(mask[20:38, 57:61].all())
        return mask

    def test_only_supported_side_note_is_erased(self) -> None:
        # The right-hand decoration looks identical but lies outside the prediction.
        for x in (24, 87):
            self.page[18:38, x - 2:x + 8] = 255
            self.page[20:36, x:x + 6] = 0
        self.support[18:38, 22:32] = True
        mask = self.repair_mask()
        self.assertTrue(mask[20:36, 24:30].all())
        self.assertFalse(mask[20:36, 87:93].any())

    def test_unconfirmed_solid_stripe_beside_a_predicted_note_is_scenery(self) -> None:
        predicted = np.zeros((40, 40), bool)
        predicted[10:22, 21:24] = True
        blank = np.zeros_like(predicted)
        stripe = blank.copy()
        stripe[10:22, 26:29] = True
        runs = np.array([[0, 20]])
        def recover(ink, fine):
            return overlay._supported_notes(predicted, np.s_[0:40, 0:40], runs, 20, blank, ink, fine)

        self.assertFalse(recover(stripe, blank).any())
        np.testing.assert_array_equal(recover(stripe, stripe), stripe)
        # Real ink inside a prediction does not require a contrasting rim.
        np.testing.assert_array_equal(recover(predicted, blank), predicted)

    def test_side_note_recovery_stops_at_the_next_column(self) -> None:
        # A valid note in a narrow gap. Matching ink at the left edge of
        # the next column is also within one note's reach.
        predicted = np.zeros((40, 60), bool)
        predicted[10:22, 22:25] = True
        body = predicted.copy()
        body[10:22, 28:31] = True
        blank = np.zeros_like(body)
        runs = np.array([[0, 20], [28, 48]])
        recovered = overlay._supported_notes(predicted, np.s_[0:40, 0:60], runs, 20, blank, body, blank)
        np.testing.assert_array_equal(recovered, predicted)

    def test_partial_prediction_recovers_a_faint_note_without_taking_matching_scenery(self) -> None:
        # Identical marks on the right. Only the upper one has a predicted
        # fragment beside the letter track. Its faint tail extends past it.
        for y in (20, 83):
            self.page[y - 2:y + 17, 71:79] = 255
            self.page[y:y + 8, 74:77] = 0
            self.page[y + 10:y + 15, 74] = 105
        self.support[20:34, 73:76] = True
        mask = self.repair_mask()
        self.assertTrue(mask[20:35, 74:77].all())
        self.assertFalse(mask[83:98, 74:77].any())

    def test_partial_side_note_needs_supported_ink_at_the_edge(self) -> None:
        # The prediction cuts through the note. The same mark on its own
        # beyond the detected text must not be taken for a missing note.
        block = TextBlock(xyxy=[43, 10, 78, 150], label='text', src_is_vertical=True)
        self.page[18:36, 72:84] = 255
        self.page[20:34, 74:82] = 0
        for supported in (False, True):
            with self.subTest(supported=supported):
                self.support[20:34, 74:78] = supported
                r = overlay._overlay_ink_region(self.page, block, self.support[10:150, 43:78])
                self.assertIsNotNone(r)
                l, t = r.box[:2]
                self.assertEqual(bool(r.mask[25 - t, 81 - l]), supported)

    def test_incomplete_mask_keeps_verified_column_and_persists_extra_ink(self) -> None:
        block = TextBlock(xyxy=[8, 10, 109, 150], label='text', src_is_vertical=True)
        initial = overlay._overlay_ink_region(self.page, block, self.support[10:150, 8:109])
        self.assertIsNotNone(initial)
        # This continuation has detector support, but no usable colour edges.
        self.support[38:54, 48:70] = self.support[72:88, 48:70] = True
        self.support[136:149, 48:70] = True
        r = overlay._overlay_ink_region(self.page, block, self.support[10:150, 8:109])
        self.assertIsNotNone(r)
        self.assertEqual((r.columns, r.fill, r.outline, r.size), (initial.columns, initial.fill, initial.outline, initial.size))
        mask = np.zeros_like(self.support, np.uint8)
        l, t, u, v = r.box
        mask[t:v, l:u] = r.mask
        self.assertTrue(mask[self.support].all())
        self.assertTrue(mask[148, 60])
        block.overlay_columns, block.overlay_marks = r.columns, r.marks
        saved = TextBlock(**json.loads(json_dump_nested_obj(block.to_dict())))
        np.testing.assert_array_equal(filter_mask_by_bboxes(mask, [saved]), mask)
        (l, t, u, v), local = stroke_mask_region(mask, saved, [])
        self.assertEqual(np.count_nonzero(local), np.count_nonzero(mask))
        np.testing.assert_array_equal(local, mask[t:v, l:u])

    def test_incomplete_mask_does_not_publish_wrong_column_count(self) -> None:
        block = TextBlock(xyxy=[8, 10, 109, 150], label='text', src_is_vertical=True)
        self.support[20:130, 82:99] = True
        self.assertIsNone(overlay._overlay_ink_region(self.page, block, self.support[10:150, 8:109]))

    def test_partial_coverage_recovers_a_substantial_gap_only(self) -> None:
        # Detector support extends below the first glyph. The shorter patch
        # misses less than 15% of the instance, the longer one between 15 and 20%.
        self.support[38:47, 48:70] = True
        self.assertFalse(self.repair_mask()[46, 60])
        self.support[47:50, 48:70] = True
        self.assertTrue(self.repair_mask()[self.support].all())

    def outlined_squares(self, *, solid_centre: bool):
        # Thin white square strokes on a heavy black outline. The black
        # counters are larger and can look like a column of solid letters.
        page = np.full_like(self.page, (90, 145, 145))
        support = np.zeros_like(self.support)
        for y in (20, 54, 88, 122):
            support[y - 4:y + 22, 42:68] = True
            page[y - 4:y + 22, 42:68] = 0
            page[y:y + 18, 46:64] = 255
            page[y + 1:y + 17, 47:63] = 0
        if solid_centre:
            # A highlight fills the first counter. White is no longer
            # consistently enclosed by the dark outline.
            page[23:35, 49:61] = 255
        block = TextBlock(xyxy=[8, 10, 109, 150], label='text', src_is_vertical=True)
        return overlay._overlay_ink_region(page, block, support[10:150, 8:109])

    def test_ambiguous_counters_do_not_publish_a_palette(self) -> None:
        self.assertIsNone(self.outlined_squares(solid_centre=True))

    def test_enclosed_white_strokes_are_not_the_outline(self) -> None:
        region = self.outlined_squares(solid_centre=False)
        self.assertIsNotNone(region)
        self.assertEqual((region.fill, region.outline), ([255] * 3, [0] * 3))

    def test_pale_background_needs_a_distinct_white_rim(self) -> None:
        block = TextBlock(xyxy=[8, 10, 109, 150], label='text', src_is_vertical=True)
        self.page[~self.support] = 220
        self.assertIsNone(overlay._overlay_ink_region(self.page, block, self.support[10:150, 8:109]))
        wider = cv2.dilate(self.support.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
        self.page[wider & ~self.support] = 255
        self.assertIsNotNone(overlay._overlay_ink_region(self.page, block, wider[10:150, 8:109]))

    def test_close_dots_are_measured_from_ink_not_the_enlarged_mask(self) -> None:
        # The first dot reaches into the column crop. Its outer edge must
        # not move the reference used to find the other two unsupported dots.
        for y in (28, 48, 68):
            cv2.circle(self.page, (72, y), 4, (255,) * 3, -1)
            cv2.circle(self.page, (72, y), 2, (0,) * 3, -1)
        self.support[26:31, 70:73] = True
        mask = self.repair_mask()
        self.assertTrue(mask[[28, 48, 68], 75].all())
        self.assertFalse(mask[38, 75])

    def test_two_outlined_dots_require_detector_evidence_for_both(self) -> None:
        for y in (28, 48):
            cv2.circle(self.page, (76, y), 4, (255,) * 3, -1)
            cv2.circle(self.page, (76, y), 2, (0,) * 3, -1)
        self.support[26:31, 74:79] = True
        self.support[48, 76] = True  # a stray prediction on the second light
        self.assertFalse(self.repair_mask()[[28, 48], 76].any())
        # A clipped prediction may touch only the rim of the second dot.
        self.support[48, 76] = False
        self.support[47:50, 73] = True
        self.assertTrue(self.repair_mask()[[28, 48], 80].all())
        self.support[46:51, 74:79] = True
        mask = self.repair_mask()
        self.assertTrue(mask[[28, 48], 80].all())
        self.assertFalse(mask[38, 76])

    def test_two_dot_exception_does_not_take_a_bad_interval_or_already_covered_pair(self) -> None:
        columns = [[0, 0, 30, 160]]
        for ys, missing in [((10, 40), False), ((10, 65), True), ((10, 40, 90), True)]:
            with self.subTest(ys=ys, missing=missing):
                dots = np.array([[32, y, 6, 6] for y in ys])
                mask = np.zeros((160, 60), bool)
                uncovered = np.full_like(mask, missing)
                marks = overlay._emphasis_marks(dots, columns, 30, 2, (0, 0), mask, uncovered)
                self.assertEqual(marks, [])
                self.assertFalse(mask.any())

    def test_two_dots_need_one_confirmed_core_and_a_gap_in_the_mask(self) -> None:
        dots = np.array([[32, y, 6, 6] for y in (10, 40)])
        mask = np.zeros((80, 50), bool)
        prediction = np.zeros_like(mask)
        for x, y, w, h in dots:
            prediction[y:y + h, x - 1] = True
        for covered in (False, True):
            with self.subTest(covered=covered):
                if covered:
                    prediction[:] = mask[:] = True
                marks = overlay._emphasis_marks(dots, [[0, 0, 30, 80]], 30, 2, (0, 0), mask, prediction)
                self.assertFalse(marks)

    def test_thin_fill_requires_an_enclosing_tone(self) -> None:
        # A wide rim may occupy more pixels than the actual glyph. Require
        # the thin colour to be enclosed, not just less frequent.
        values = np.zeros_like(self.support, np.float32)
        values[20:38, 58:60] = 1.
        error = np.zeros_like(values)
        self.assertTrue(overlay._thin_fill(values, error, self.support))
        self.assertFalse(overlay._thin_fill(1. - values, error, self.support))
        error[15:42, 55:63] = 40.
        self.assertFalse(overlay._thin_fill(values, error, self.support))

    def test_faint_stroke_is_erased_but_single_grey_speck_is_not(self) -> None:
        for y, width in ((46, 1), (80, 10)):
            self.page[y - 1:y + 2, 54:54 + width] = 255
            self.page[y, 54:54 + width] = 100
            self.support[y, 54:54 + width] = True
        mask = self.repair_mask()
        self.assertTrue(mask[80, 54:64].all())
        self.assertFalse(mask[46, 54])

    def test_white_line_between_glyphs_is_only_repaired_on_contrasting_background(self) -> None:
        self.page[43, 52:66] = 255
        self.support[43, 52:66] = True
        self.assertTrue(self.repair_mask()[43, 52:66].all())

        # Same prediction, but the white line continues across a striped background.
        self.page[43, :] = 255
        for y in (30, 64, 98, 132):
            self.page[y:y + 4, 8:41] = self.page[y:y + 4, 77:109] = 255
        self.assertFalse(self.repair_mask()[43, 52:66].any())
