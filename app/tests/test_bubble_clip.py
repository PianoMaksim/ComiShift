"""Shared bubble dividers constrain the saved, oriented cubic path after text coverage."""
import unittest

import cv2
import numpy as np
from shapely.geometry import Point, Polygon, box

from ballontranslator.utils.bubble_shape import trace_bubble, _sample_bubble_nodes


def scene_shape(shape, angle: float) -> Polygon:
    x, y, w, h = shape.frame
    pts = _sample_bubble_nodes(np.asarray(shape.nodes))[:, :-1].reshape(-1, 2)
    rad = np.deg2rad(angle)
    rotate = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])
    return Polygon((pts - .5) * [w, h] @ rotate + [x + w/2, y + h/2])


class BubbleClipTests(unittest.TestCase):
    def test_diagonal_exact_cut_after_expansion_before_signed_rotation(self) -> None:
        y, x = np.mgrid[:75, :95]
        mask = ((x-41)/36)**2 + ((y-35)/29)**2 < 1
        src = np.zeros(mask.shape, np.uint8)
        src[26:48, 55:72] = 1
        # X/3 + Y/5 = 100 on a non-square grid; retain the upper-left side.
        cell = mask & (x+y < 100)
        cut = [(np.array([300., 0.]), np.array([0., 500.]))]
        for angle in (0., 31., -24.):
            traced = trace_bubble(cell, (285, 375), angle, src, cuts=cut)
            self.assertIsNotNone(traced)
            polygon = scene_shape(traced, angle)
            self.assertTrue(polygon.is_valid)
            coords = np.asarray(polygon.exterior.coords)
            self.assertLess(np.max(coords[:, 0]/3 + coords[:, 1]/5), 100.002)
            self.assertTrue(polygon.contains(Point(120., 160.)))
            self.assertTrue(any(n[:2] != n[4:] for n in traced.nodes))

    def test_diagonal_grid_seam_has_no_staircase_and_keeps_own_text(self) -> None:
        y, x = np.mgrid[:88, :90]
        bubble = ((x-43)/39)**2 + ((y-41)/37)**2 < 1
        mine = bubble & (x + y <= 88)
        neighbor = bubble & ~mine
        text = np.zeros(mine.shape, np.uint8)
        text[29:38, 38:62] = 1  # deliberately requests expansion across the seam
        shape = trace_bubble(mine, (90, 88), 27., text, neighbor_mask=neighbor)
        body = scene_shape(shape, 27.)
        self.assertTrue(body.is_valid)
        self.assertLess(len(shape.nodes), 12)
        self.assertTrue(body.contains(Point(45, 32)))
        for r, c in zip(*np.nonzero(neighbor)):
            self.assertLess(body.intersection(box(c, r, c+1, r+1)).area, .002)

    def test_curved_notch_uses_neighbor_footprint_and_keeps_lobes_on_both_sides(self) -> None:
        y, x = np.mgrid[:80, :105]
        neighbor = (x >= 68) & ((x-94)**2 + (y-39)**2 < 23**2)
        mask = np.zeros(x.shape, bool)
        mask[3:77, 3:100] = True
        mask &= ~neighbor
        text = np.zeros(x.shape, np.uint8)
        text[30:50, 60:84] = 1
        original = scene_shape(trace_bubble(mask, (105, 80), 0., text), 0.)
        self.assertGreater(original.intersection(box(79, 33, 84, 47)).area, 20)
        shape = trace_bubble(mask, (105, 80), -18., text, neighbor_mask=neighbor)
        clipped = scene_shape(shape, -18.)
        self.assertTrue(clipped.is_valid)
        row, col = np.nonzero(neighbor)
        for y0, x0 in zip(row, col):
            self.assertLess(clipped.intersection(box(x0, y0, x0+1, y0+1)).area, .002)
        for point in ((86, 12), (86, 66), (65, 38)):
            self.assertTrue(clipped.contains(Point(point)), point)

    def test_clear_divider_and_remote_neighbor_leave_original_editable_ellipse_unchanged(self) -> None:
        mask = np.zeros((80, 100), np.uint8)
        cv2.ellipse(mask, (31, 40), (18, 26), 0, 0, 360, 1, -1)
        neighbor = np.zeros_like(mask)
        neighbor[:, 60:] = 1
        expected = trace_bubble(mask, (200, 160), 22.)
        actual = trace_bubble(mask, (200, 160), 22., neighbor_mask=neighbor,
                              cuts=[(np.array([115., 0]), np.array([115., 180]))])
        self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
