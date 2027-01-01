"""Check the layout paths delivered by Koharu from synthetic network predictions."""
import unittest

import cv2
import numpy as np
import torch
from qtpy.QtCore import QPointF, QRectF

from ballontranslator.modules.textdetector.detector_koharu import KoharuDetector
from ballontranslator.utils.bubble_shape import bubble_path


class JoinedLayoutTests(unittest.TestCase):
    def detect(self, text_boxes: list[tuple[int, int, int, int]], bubbles: list[tuple[np.ndarray, float]],
               image: np.ndarray | None = None) -> tuple:
        h, w = bubbles[0][0].shape
        count = len(text_boxes) + len(bubbles)
        logits = torch.full((1, count, 5), -9.)
        masks = torch.full((1, count, h, w), -4.)
        boxes = torch.zeros(1, count, 4)
        for i, (left, top, right, bottom) in enumerate(text_boxes):
            logits[0, i, 0] = 5.
            masks[0, i, top:bottom, left:right] = 4.
            boxes[0, i] = torch.tensor([(left+right)/(2*w), (top+bottom)/(2*h),
                                        (right-left)/w, (bottom-top)/h])
        for i, (bubble, score) in enumerate(bubbles, len(text_boxes)):
            logits[0, i, 2] = torch.logit(torch.tensor(score))
            masks[0, i][bubble.astype(bool)] = 4.
        detector = KoharuDetector(device='cpu')
        detector.num_select = count
        return detector._postprocess(dict(pred_logits=logits, pred_masks=masks, pred_boxes=boxes), (h, w), image)

    def test_nested_weak_predictions_leave_both_dialogues_in_their_original_frames(self) -> None:
        outer = np.zeros((32, 32), bool)
        outer[4:28, 2:30] = True
        inner = outer.copy()
        inner[:, 16:] = False
        boxes = [(6, 9, 10, 21), (20, 9, 24, 21)]
        plain_mask, plain_blocks, plain_ink = self.detect(boxes, [(outer, .1), (inner, .1)])
        # Two weak candidates, even with a complete independent outline around the first text.
        mask, blocks, ink = self.detect(boxes, [(outer, .35), (inner, .42)])
        self.assertEqual(len(blocks), 2)
        np.testing.assert_array_equal(mask, plain_mask)
        for b, prev, actual, expected in zip(blocks, plain_blocks, ink, plain_ink):
            self.assertIsNone(b.bubble_shape)
            self.assertFalse(b.bubble_layout)
            self.assertEqual((b.xyxy, b.lines, b.label), (prev.xyxy, prev.lines, prev.label))
            np.testing.assert_array_equal(actual, expected)
        # If the *inner* outline clears the normal threshold, only its own text gets a path.
        _, strong, _ = self.detect(boxes, [(outer, .35), (inner, .8)])
        self.assertEqual([b.bubble_layout for b in sorted(strong, key=lambda b: b.xyxy[0])], [True, False])

    def test_printed_divider_keeps_the_left_layout_out_of_the_neighbors_paper(self) -> None:
        paper = np.zeros((80, 120), np.uint8)
        paper[3:77, 3:117] = 1
        image = np.full((*paper.shape, 3), 248, np.uint8)
        image[:, 58:61] = 8
        # A noisy left text mask reaches into the right paper beyond the dark printed border.
        # Fitting it may expand the layout, but the neighbor begins at x=61.
        _, blocks, _ = self.detect([(15, 20, 65, 35), (79, 30, 96, 53)], [(paper, .95)], image)
        left, right = self.scene_paths(blocks)
        self.assertTrue(left.contains(QPointF(40, 27)))
        self.assertTrue(right.contains(QPointF(88, 41)))
        self.assertLessEqual(left.boundingRect().right(), 61.01)

    def test_single_notch_divider_keeps_the_two_finished_layout_paths_apart(self) -> None:
        outline = [(3, 5), (42, 5), (52, 20), (64, 5), (116, 5), (116, 74), (3, 74)]
        paper = cv2.fillPoly(np.zeros((80, 120), np.uint8), [np.array(outline, np.int32)], 1)
        _, blocks, _ = self.detect([(38, 16, 48, 26), (83, 26, 95, 43)], [(paper, .95)])
        left, right = self.scene_paths(blocks)
        self.assertTrue(left.contains(QPointF(43, 21)))
        self.assertTrue(right.contains(QPointF(89, 35)))
        self.assertTrue(left.intersected(right).isEmpty())

    def scene_paths(self, blocks: list) -> list:
        self.assertEqual(len(blocks), 2)
        paths = []
        for block in sorted(blocks, key=lambda b: b.xyxy[0]):
            self.assertTrue(block.bubble_layout)
            self.assertEqual(block.angle, 0.)  # These synthetic letters are axis-aligned.
            shape = block.bubble_shape
            paths.append(bubble_path(shape.nodes, QRectF(*shape.frame)))
        return paths
