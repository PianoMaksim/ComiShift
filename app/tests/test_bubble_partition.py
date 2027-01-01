"""Ownership of a shared Koharu bubble at the native segmentation resolution."""
import unittest

import cv2
import numpy as np

from ballontranslator.utils.bubble_shape import partition_bubble


class BubblePartitionTests(unittest.TestCase):
    def paper(self, bottom: list[tuple[int, int]]) -> np.ndarray:
        polygon = [(2, 5), (43, 5), (52, 19), (65, 5), (115, 5), (115, 74), *bottom, (2, 74)]
        return cv2.fillPoly(np.zeros((80, 120), np.uint8), [np.int32(polygon)], 1)

    def divide(self, mask: np.ndarray, boxes: list[tuple[int, int, int, int]],
               scale: tuple[int, int] = (1, 1)) -> tuple[list[np.ndarray], list]:
        texts, anchors = [], []
        for x1, y1, x2, y2 in boxes:
            ink = np.zeros_like(mask)
            ink[y1:y2, x1:x2] = 1
            texts.append(ink)
            anchors.append(((x1 + x2) / 2, (y1 + y2) / 2))
        cuts = []
        cells = partition_bubble(mask, tuple(np.array(mask.shape[::-1]) * scale), np.array(anchors) * scale,
                                 texts, cuts=cuts)
        np.testing.assert_array_equal(np.sum(cells, axis=0), mask)
        for cell, ink, lines in zip(cells, texts, cuts):
            self.assertTrue(cell[ink != 0].all())
            yy, xx = np.nonzero(cell)
            coords = (np.column_stack((xx, yy)) + .5) * scale
            for start, end in lines:
                dx, dy = end - start
                x, y = (coords - start).T
                self.assertTrue(np.all(dx * y - dy * x >= -1e-3))
        return cells, cuts

    def test_one_notch_uses_flat_edge_instead_of_cutting_through_the_second_text(self) -> None:
        mask = self.paper([(79, 74), (73, 70), (67, 74)])
        cells, cuts = self.divide(mask, [(14, 25, 28, 64), (56, 35, 74, 67)])
        self.assertEqual(len(cuts[0]), 1)
        start, end = sorted(cuts[0][0], key=lambda point: point[1])
        np.testing.assert_allclose(start, (52.5, 19.5))
        self.assertAlmostEqual(end[1], 74.5)
        self.assertTrue(cells[1][65, 60])  # The diagonal to the small lower recess cuts through this text.

    def test_clean_but_tight_neck_yields_to_a_roomier_cut(self) -> None:
        mask = self.paper([(79, 74), (73, 70), (67, 74)])
        # The old diagonal clears the right-hand text at its lower end by just a few pixels.
        _, cuts = self.divide(mask, [(6, 24, 19, 68), (75, 35, 91, 68)])
        start, end = sorted(cuts[0][0], key=lambda p: p[1])
        np.testing.assert_allclose(start, (52.5, 19.5))
        self.assertGreater(end[1], 72)
        self.assertLess(end[0], 60)

    def test_roomy_two_notch_join_is_still_preferred(self) -> None:
        mask = self.paper([(62, 74), (52, 59), (42, 74)])
        for scale in ((1, 1), (2, 3)):
            _, cuts = self.divide(mask, [(14, 25, 28, 64), (68, 35, 84, 68)], scale)
            start, end = sorted(cuts[0][0], key=lambda p: p[1])
            np.testing.assert_allclose([start, end], np.array([[52.5, 19.5], [52.5, 59.5]]) * scale)

    def test_no_notch_assigns_paper_by_stroke_distance_in_page_pixels(self) -> None:
        paper = np.ones((30, 80), np.uint8)
        first = np.zeros_like(paper)
        first[15, 2:63] = 1
        second = np.zeros_like(paper)
        second[7:9, 62:64] = 1
        cuts = []
        cells = partition_bubble(paper, (80, 90), np.array([[32, 46.5], [63, 24]]),
                                 [first, second], cuts=cuts)
        self.assertEqual(cuts, [[], []])
        self.assertTrue(cells[0][14, 62])  # Right end of the long text, far from its box centre.
        self.assertTrue(cells[1][8, 61])
        # At this point a native-grid metric prefers the long lower stroke
        # (6 vs sqrt(37)); a native row is three page pixels tall.
        self.assertTrue(cells[1][9, 56])
        np.testing.assert_array_equal(cells[0] ^ cells[1], paper != 0)

    def test_three_letters_get_recursive_nonoverlapping_cells_and_inherited_cuts(self) -> None:
        polygon = [(2, 5), (34, 5), (40, 19), (46, 5), (68, 5), (75, 19), (82, 5), (115, 5),
                   (115, 74), (82, 74), (75, 59), (68, 74), (47, 74), (40, 59), (34, 74), (2, 74)]
        paper = cv2.fillPoly(np.zeros((80, 120), np.uint8), [np.int32(polygon)], 1)
        _, cuts = self.divide(paper, [(8, 25, 19, 64), (48, 34, 60, 68), (90, 35, 104, 68)])
        self.assertEqual(sorted(map(len, cuts)), [1, 2, 2])
