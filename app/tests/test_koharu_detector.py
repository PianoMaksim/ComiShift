import doctest
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from qtpy.QtCore import QRectF
from qtpy.QtGui import QTransform

from ballontranslator.modules import TEXTDETECTORS
from ballontranslator.modules.base import merge_config_module_params
from ballontranslator.modules.exceptions import ModuleRunError
from ballontranslator.modules.textdetector import detector_koharu
from ballontranslator.modules.textdetector.detector_koharu import KoharuDetector
from ballontranslator.modules.textdetector.panel_finder import text_panels
from ballontranslator.utils.io_utils import json_dump_nested_obj
from ballontranslator.utils.bubble_shape import BubbleShape, _text_mask_path, bubble_path
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.utils.text_effects import primary_stroke


def prediction() -> dict:
    logits = torch.full((1, 300, 5), -20.0)
    # Include a fifth background slot and a below-threshold text candidate.
    for index, (label, score) in enumerate([(0, .8), (1, .9), (2, .99), (3, .99), (4, .99), (0, .2)]):
        logits[0, index, label] = torch.logit(torch.tensor(score))
    boxes = torch.tensor([[[.25, .5, .2, .5], [.75, .5, .2, .5]]])
    boxes = torch.cat([boxes, torch.full((1, 298, 4), .5)], dim=1)
    masks = torch.full((1, 300, 8, 8), -2.0)
    masks[0, 0, 2:6, 1:3] = 2
    masks[0, 1, 2:6, 5:7] = 2
    masks[0, 2:6] = 2
    return {'pred_logits': logits, 'pred_boxes': boxes, 'pred_masks': masks}


def text_strips(vertical: bool = False, angle: float = 0) -> np.ndarray:
    """Three short lines whose overall bounds suggest the opposite writing mode."""
    y, x = np.mgrid[:160, :160].astype(np.float64) + 0.5 - 80
    radians = np.deg2rad(angle)
    inline = x * np.cos(radians) + y * np.sin(radians)
    block = -x * np.sin(radians) + y * np.cos(radians)
    if vertical:
        inline, block = block, inline
    return (np.abs(inline) < 30) & (np.min(np.abs(block[..., None] - [-40, 0, 40]), axis=-1) < 2)


def expected_cleanup(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Reference disk morphology without the production distance transforms."""
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = (x*x + y*y <= radius*radius).astype(np.uint8)
    return cv2.morphologyEx(cv2.dilate(mask, disk), cv2.MORPH_CLOSE, disk)


def _outlined_columns(widths: tuple[int, ...], alternating: bool = False) -> tuple[np.ndarray, TextBlock]:
    """Repeated dark strokes on a gradient, with optional reversals of ink and outline."""
    height, width = 216, 44 * len(widths) + 16
    yy, xx = np.mgrid[:height, :width]
    image = np.stack((65 + xx // 2, 120 + yy // 4, 94 + (xx + yy) // 4), axis=2).astype(np.uint8)
    for j, span in enumerate(widths):
        left = 30 + j * 44 - span // 2
        for i, top in enumerate(range(20, 200, 30)):
            fill, edge = (245, 8) if alternating and i % 2 else (8, 245)
            image[top - 3:top + 19, left - 3:left + span + 3] = edge
            image[top:top + 16, left:left + span] = fill
    return image, TextBlock(xyxy=[10, 14, width - 10, 193], label='text', src_is_vertical=True)


class KoharuTests(unittest.TestCase):
    def setUp(self) -> None:
        self.log = patch.object(KoharuDetector.logger, 'info')
        self.log.start()
        self.addCleanup(self.log.stop)
        self.detector = KoharuDetector(device='cpu', **{'detect size': 768})
        self.output = prediction()
        self.detector.model = Mock(return_value=self.output)
        self.addCleanup(self.detector.unload_model)
        self.img = np.zeros((40, 80, 3), np.uint8)
        self.img[..., 0] = 255

    def expected_mask(self, index: int) -> np.ndarray:
        instance = self.output['pred_masks'][:, index:index+1]
        return (F.interpolate(instance, (40, 80), mode='bilinear', align_corners=False)[0, 0].numpy() > 0).astype(np.uint8) * 255

    def test_rgb_preprocessing_and_filtered_segmentation(self) -> None:
        mask, blocks = self.detector.detect(self.img)
        pixels = self.detector.model.call_args.args[0]
        self.assertEqual(tuple(pixels.shape), (1, 3, 768, 768))
        torch.testing.assert_close(pixels[0, :, 20, 20], torch.tensor([(1-.485)/.229, -.456/.224, -.406/.225]))
        self.assertFalse(pixels.requires_grad)
        self.assertEqual({b.label for b in blocks}, {'text', 'onomatopoeia'})
        self.assertEqual(len(blocks), 2)
        np.testing.assert_array_equal(mask, expected_cleanup(self.expected_mask(0) | self.expected_mask(1)))
        self.assertTrue(all(b.det_model == 'koharu' and b.font_size > 0 for b in blocks))
        for block in blocks:
            restored = TextBlock(**json.loads(json_dump_nested_obj(block.to_dict())))
            self.assertEqual(restored.label, block.label)
            self.assertEqual(restored.lines, block.lines)
            self.assertEqual(restored.xyxy, block.xyxy)

    def test_bubble_association_chooses_smallest_containing_mask(self) -> None:
        self.detector.num_select = 4
        masks = np.zeros((4, 80, 120), np.uint8)
        masks[0, 30:45, 20:35] = 1
        masks[1, 60:68, 100:110] = 1
        masks[2, 10:60, 10:55] = 1
        masks[3, 5:75, 5:90] = 1
        logits = torch.full((1, 4, 5), -20.)
        logits[0, [0, 1, 2, 3], [0, 0, 2, 2]] = 20
        self.detector.model.return_value = {
            'pred_logits': logits,
            'pred_boxes': torch.tensor([[[.23, .47, .13, .19], [.875, .8, .09, .1],
                                          [.27, .44, .38, .63], [.4, .5, .72, .88]]]),
            'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
        }
        mask, blocks = self.detector.detect(np.zeros((80, 120, 3), np.uint8))
        np.testing.assert_array_equal(mask, expected_cleanup(np.maximum(masks[0], masks[1]) * 255))
        bubble_block = next(b for b in blocks if b.xyxy[0] < 50)
        self.assertIsNotNone(bubble_block.bubble_shape)
        self.assertTrue(bubble_block.bubble_layout)
        self.assertLess(bubble_block.bubble_shape.frame[2], 55)
        self.assertIsNone(next(b for b in blocks if b.xyxy[0] > 50).bubble_shape)
        self.assertFalse(next(b for b in blocks if b.xyxy[0] > 50).bubble_layout)
        self.assertEqual(bubble_block._detected_font_size, -1)

    def test_joined_bubble_allocates_separate_flow_shapes(self) -> None:
        self.detector.num_select = 3
        masks = np.zeros((3, 100, 180), np.uint8)
        masks[0, 40:60, 35:55] = 1
        masks[1, 40:60, 125:145] = 1
        cv2.ellipse(masks[2], (45, 50), (40, 45), 0, 0, 360, 1, -1)
        cv2.ellipse(masks[2], (135, 50), (40, 45), 0, 0, 360, 1, -1)
        masks[2, 45:55, 70:110] = 1
        logits = torch.full((1, 3, 5), -20.)
        logits[0, [0, 1, 2], [0, 0, 2]] = 20
        self.detector.model.return_value = {
            'pred_logits': logits,
            'pred_boxes': torch.tensor([[[.25, .5, .12, .2], [.75, .5, .12, .2], [.5, .5, .98, .96]]]),
            'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
        }
        mask, blocks = self.detector.detect(np.zeros((100, 180, 3), np.uint8))
        self.assertEqual(len(blocks), 2)
        frames = sorted(block.bubble_shape.frame for block in blocks)
        self.assertTrue(all(block.bubble_layout for block in blocks))
        self.assertLessEqual(frames[0][0] + frames[0][2], frames[1][0] + 1)
        np.testing.assert_array_equal(mask, expected_cleanup(np.maximum(masks[0], masks[1]) * 255))

    def joined_lobes_prediction(self, text: np.ndarray, box: list) -> dict:
        """One text instance and one bubble that is two ovals joined at a neck near x=82."""
        self.detector.num_select = 2
        masks = np.zeros((2, 100, 180), np.uint8)
        masks[0] = text
        cv2.ellipse(masks[1], (45, 50), (42, 45), 0, 0, 360, 1, -1)
        cv2.ellipse(masks[1], (120, 50), (42, 45), 0, 0, 360, 1, -1)
        logits = torch.full((1, 2, 5), -20.)
        logits[0, 0, 0] = logits[0, 1, 2] = 20
        x1, y1, x2, y2 = box
        return {
            'pred_logits': logits,
            'pred_boxes': torch.tensor([[[(x1 + x2) / 360, (y1 + y2) / 200, (x2 - x1) / 180, (y2 - y1) / 100],
                                          [.5, .5, .98, .96]]]),
            'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
        }

    def test_text_in_one_of_two_joined_bubbles_is_laid_out_in_that_bubble(self) -> None:
        text = np.zeros((100, 180), np.uint8)
        text[35:65, 30:37] = text[35:65, 42:49] = 1
        self.detector.model.return_value = self.joined_lobes_prediction(text, [28, 33, 51, 67])
        _, blocks = self.detector.detect(np.zeros((100, 180, 3), np.uint8))
        self.assertEqual(len(blocks), 1)
        x, _, width, _ = blocks[0].bubble_shape.frame
        # The left oval only, not the middle of both.
        self.assertLess(x + width, 90)
        self.assertGreater(x + width, 70)

    def test_text_with_columns_in_both_joined_bubbles_becomes_two_blocks(self) -> None:
        text = np.zeros((100, 180), np.uint8)
        text[38:62, 38:45] = text[38:62, 118:125] = 1
        self.detector.model.return_value = self.joined_lobes_prediction(text, [36, 36, 127, 64])
        mask, blocks = self.detector.detect(np.zeros((100, 180, 3), np.uint8))
        self.assertEqual(len(blocks), 2)
        left, right = sorted(blocks, key=lambda block: block.xyxy[0])
        self.assertLess(left.xyxy[2], 50)
        self.assertGreater(right.xyxy[0], 110)
        self.assertLess(left.bubble_shape.frame[0] + left.bubble_shape.frame[2], 90)
        self.assertGreater(right.bubble_shape.frame[0], 75)
        np.testing.assert_array_equal(mask, expected_cleanup(text * 255))

    def test_lines_running_across_the_neck_stay_one_block(self) -> None:
        text = np.zeros((100, 180), np.uint8)
        text[40:45, 40:130] = text[53:58, 40:130] = 1
        self.detector.model.return_value = self.joined_lobes_prediction(text, [38, 38, 132, 60])
        _, blocks = self.detector.detect(np.zeros((100, 180, 3), np.uint8))
        self.assertEqual(len(blocks), 1)
        self.assertGreater(blocks[0].bubble_shape.frame[2], 140)

    def test_overlapping_detections_of_the_same_lines_become_one_block(self) -> None:
        # The whole group, one of its columns again, and the group as a weaker sound effect.
        self.detector.num_select = 4
        masks = np.zeros((4, 100, 180), np.uint8)
        masks[0, 30:70, 75:82] = masks[0, 30:70, 95:102] = 1
        masks[1, 30:70, 95:102] = 1
        masks[2] = masks[0]
        cv2.ellipse(masks[3], (90, 50), (60, 45), 0, 0, 360, 1, -1)
        logits = torch.full((1, 4, 5), -20.)
        logits[0, 0, 0] = logits[0, 1, 0] = logits[0, 3, 2] = 20
        logits[0, 2, 1] = 0.
        group, column = [88.5 / 180, .5, 29 / 180, .42], [98.5 / 180, .5, 9 / 180, .42]
        self.detector.model.return_value = {
            'pred_logits': logits,
            'pred_boxes': torch.tensor([[group, column, group, [.5, .5, .7, .92]]]),
            'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
        }
        _, blocks = self.detector.detect(np.zeros((100, 180, 3), np.uint8))
        self.assertEqual([(block.label, block.xyxy) for block in blocks], [('text', [74, 29, 103, 71])])

    def sound_effect_prediction(self, text: float, sound: float) -> dict:
        """A free box and a box inside a bubble, both scored as text and sound effect."""
        masks = np.zeros((3, 80, 120), np.uint8)
        masks[0, 10:30, 10:20] = 1
        masks[1, 50:70, 30:40] = 1
        cv2.ellipse(masks[2], (35, 60), (20, 18), 0, 0, 360, 1, -1)
        logits = torch.full((1, 3, 5), -20.)
        logits[0, :2, 0] = torch.logit(torch.tensor(text))
        logits[0, :2, 1] = torch.logit(torch.tensor(sound))
        logits[0, 2, 2] = 20
        return {
            'pred_logits': logits,
            'pred_boxes': torch.tensor([[[15 / 120, 20 / 80, 10 / 120, 20 / 80],
                                          [35 / 120, 60 / 80, 10 / 120, 20 / 80],
                                          [35 / 120, 60 / 80, 40 / 120, 36 / 80]]]),
            'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
        }

    def test_free_text_scored_as_a_sound_effect_is_left_alone_when_effects_are_off(self) -> None:
        detector = KoharuDetector(device='cpu', **{'detect size': 768,
                                                    'label': {'text': True, 'onomatopoeia': False}})
        detector.num_select = 5
        detector.model = Mock(return_value=self.sound_effect_prediction(.4, .6))
        self.addCleanup(detector.unload_model)
        mask, blocks = detector.detect(np.zeros((80, 120, 3), np.uint8))
        # The free box is neither translated nor erased; bubble text stays speech.
        self.assertEqual([(b.label, b.bubble_layout) for b in blocks], [('text', True)])
        self.assertFalse(mask[10:30, 10:20].any())

    def test_free_text_scored_as_a_sound_effect_becomes_one_when_effects_are_on(self) -> None:
        self.detector.num_select = 5
        # Sound effect scores at the threshold keep only the text candidates.
        self.detector.model.return_value = self.sound_effect_prediction(.35, .3)
        _, blocks = self.detector.detect(np.zeros((80, 120, 3), np.uint8))
        self.assertEqual(sorted((b.label, b.bubble_layout) for b in blocks),
                         [('onomatopoeia', False), ('text', True)])

    def test_disconnected_bubble_uses_the_component_containing_its_text(self) -> None:
        self.detector.num_select = 2
        masks = np.zeros((2, 100, 200), np.uint8)
        masks[0, 20:40, 15:30] = 1
        masks[1, 10:60, 5:45] = 1
        masks[1, 5:95, 70:190] = 1
        logits = torch.full((1, 2, 5), -20.)
        logits[0, 0, 0] = logits[0, 1, 2] = 20
        self.detector.model.return_value = {
            'pred_logits': logits,
            'pred_boxes': torch.tensor([[[.1125, .3, .075, .2], [.5, .5, .98, .98]]]),
            'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
        }
        _, blocks = self.detector.detect(np.zeros((100, 200, 3), np.uint8))
        self.assertEqual(len(blocks), 1)
        x, y, width, height = blocks[0].bubble_shape.frame
        self.assertLess(x, 20)
        self.assertLess(x + width, 50)
        self.assertLess(y, 25)
        self.assertGreater(y + height, 40)

    def test_single_and_shared_bubbles_cover_only_their_box_clipped_text(self) -> None:
        for shared in (False, True):
            with self.subTest(shared=shared):
                text_boxes = ([[.275, .5, .35, .9], [.725, .5, .35, .9]] if shared
                              else [[.5, .5, .55, .92]])
                count = len(text_boxes)
                self.detector.num_select = count + 1
                masks = np.zeros((count + 1, 120, 200), np.uint8)
                if shared:
                    masks[0, 40:80, 45:65] = masks[1, 40:80, 135:155] = 1
                    masks[0, 8, 55] = 1
                else:
                    masks[0, 35:85, 75:125] = 1
                    masks[0, 8, 100] = 1
                expected_text = masks[:count].copy()
                masks[:count, :3] = masks[:count, -3:] = 1
                masks[:count, :, :5] = masks[:count, :, -5:] = 1
                cv2.ellipse(masks[-1], (100, 60), (90, 45), 0, 0, 360, 1, -1)
                logits = torch.full((1, count + 1, 5), -20.)
                logits[0, :count, 0] = logits[0, count, 2] = 20
                self.detector.model.return_value = {
                    'pred_logits': logits,
                    'pred_boxes': torch.tensor([text_boxes + [[.5, .5, .9, .75]]]),
                    'pred_masks': torch.from_numpy(np.where(masks[None], 2., -2.)).float(),
                }
                mask, blocks = self.detector.detect(np.zeros((120, 200, 3), np.uint8))
                np.testing.assert_array_equal(mask, expected_cleanup(masks[:count].max(axis=0) * 255))
                self.assertEqual(len(blocks), count)
                for block in blocks:
                    self.assertTrue(block.bubble_layout)
                    shape = block.bubble_shape
                    path = bubble_path(shape.nodes, QRectF(*shape.frame))
                    center = QRectF(*shape.frame).center()
                    transform = QTransform().translate(center.x(), center.y()).rotate(block.angle)
                    transform.translate(-center.x(), -center.y())
                    index = int(shared and block.xyxy[0] > 100)
                    required = _text_mask_path(expected_text[index]).translated(.5, .5)
                    page_path = transform.map(path)
                    self.assertTrue(required.subtracted(page_path).isEmpty())
                    x1, y1, x2, y2 = block.xyxy
                    self.assertFalse(page_path.contains(QRectF(x1, y1, x2 - x1, y2 - y1)))
                    if shared:
                        other = _text_mask_path(expected_text[1 - index]).translated(.5, .5)
                        self.assertFalse(page_path.intersects(other))

    def test_box_clipping_uses_native_coordinates_before_bubble_association(self) -> None:
        # The 8x8 masks project onto an 80x40 page, with fractional native x bounds.
        self.output['pred_masks'][0, 2] = -2
        self.output['pred_masks'][0, 2, 1:7, :4] = 2
        _, baseline = self.detector.detect(self.img)
        original = next(b for b in baseline if b.label == 'text').bubble_shape
        self.assertIsNotNone(original)
        self.output['pred_masks'][0, 0] = 2
        saved_masks = self.output['pred_masks'].clone()
        mask, blocks = self.detector.detect(self.img)
        block = next(b for b in blocks if b.label == 'text')
        self.assertEqual(block.bubble_shape, original)
        self.assertTrue(block.bubble_layout)
        self.assertTrue(np.all(mask == 255))
        torch.testing.assert_close(self.output['pred_masks'], saved_masks)
        # An instance with foreground only outside its box has no layout constraint.
        self.output['pred_masks'][0, 0] = -2
        self.output['pred_masks'][0, 0, 0] = 2
        _, blocks = self.detector.detect(self.img)
        block = next(b for b in blocks if b.label == 'text')
        self.assertIsNone(block.bubble_shape)
        self.assertFalse(block.bubble_layout)

    def _overlay_repair(self, lines: list[str], size: int, ruby: str = '', *,
                        light: bool = False) -> tuple[TextBlock, np.ndarray, np.ndarray]:
        from PIL import Image, ImageDraw, ImageFont
        from ballontranslator.modules.inpaint.base import filter_mask_by_bboxes

        # Project a coarse detector prediction over actual antialiased strokes.
        # The extra dark shape sits in the box but is not outlined lettering.
        path = str(Path(__file__).resolve().parents[1] / 'fonts/NotoSansCJKsc-Regular.otf')
        font = ImageFont.truetype(path, size)
        pitch = round(1.08 * size)
        width, height = (2 * len(lines) + 2) * size, max(map(len, lines)) * pitch + 60
        yy, xx = np.indices((height, width))
        paper = np.stack((83 + xx % 46, 137 + yy % 53, 108 + (xx + yy) % 90), axis=2).astype(np.uint8)
        img = Image.fromarray(paper)
        draw = ImageDraw.Draw(img)
        fill, edge = ('white', 'black') if light else ('black', 'white')
        for i, line in enumerate(lines):
            x = width - (i + 1) * 2 * size
            for j, ch in enumerate(line):
                anchor = (x, 26 + pitch * j)
                if ch == '。':
                    anchor = (x + size // 2, anchor[1] - size // 2)
                draw.text(anchor, ch, fill=fill, font=font,
                          stroke_width=round(size * .12), stroke_fill=edge)
        s = round(.45 * size)
        side = ImageFont.truetype(path, s)
        for j, ch in enumerate(ruby):
            draw.text((width - size + 3, 26 + s * j), ch, fill=fill,
                      font=side, stroke_width=2, stroke_fill=edge)
        page = np.array(img)
        contrast = np.abs(page.astype(np.int16) - paper).max(2)
        ink = contrast > 20
        x, y, w, h = cv2.boundingRect(ink.astype(np.uint8))
        rect = [x - 2, y - 2, x + w + 2, y + h + 2]
        raw = cv2.resize(cv2.resize(ink.astype(np.float32), (width // 4, height // 4),
                                    interpolation=cv2.INTER_AREA), (width, height)) > .25
        gap = np.s_[height // 2:height // 2 + 7, 3 * size + size // 2:3 * size + size // 2 + 4]
        page[gap] = 255 if light else 0
        raw[gap] = True
        x, y, u, v = rect
        block = TextBlock(xyxy=rect, label='text', src_is_vertical=True)
        with patch.object(self.detector, '_postprocess',
                          return_value=(raw.astype(np.uint8) * 255, [block], [raw[y:v, x:u]])):
            mask, _ = self.detector.detect(page)
        self.assertTrue(block.uses_overlay_layout)
        self.assertEqual(len(block.overlay_columns), len(lines))
        self.assertFalse(mask[gap].any())
        restored = TextBlock(**json.loads(json_dump_nested_obj(block.to_dict())))
        selected = filter_mask_by_bboxes(mask, [restored])
        np.testing.assert_array_equal(selected, mask)
        return block, selected, contrast > 90

    def test_short_overlay_column_keeps_its_own_track_and_ink(self) -> None:
        for light in (True, False):
            with self.subTest(light=light):
                lines = ['長い夜の間ずっと待っていた', '鍵を開けてはいけ', 'ない。']
                block, mask, ink = self._overlay_repair(lines, 30, light=light)
                self.assertLess(block.overlay_columns[-1][3], 140)
                self.assertTrue(mask[ink].all())

    def test_outlined_ruby_is_repaired_without_an_extra_text_column(self) -> None:
        for light in (True, False):
            with self.subTest(light=light):
                block, mask, ink = self._overlay_repair(['伝説の勇者は', '旅に出た日だ'], 32, 'でんせつ',
                                                        light=light)
                self.assertTrue(block.overlay_marks)
                self.assertTrue(mask[ink].all())

    def test_sparse_edge_of_ruby_does_not_create_an_extra_column(self) -> None:
        from ballontranslator.modules.textdetector.overlay import _remaining_tracks

        ink = np.zeros((80, 96), bool)
        ink[5:30, 24:34] = True  # Ruby next to the first column.
        ink[5:8, 37:40] = True   # A few outlined pixels at its outer edge.
        ink[5:21, 76:90] = True  # A separate short column.
        runs, notes = _remaining_tracks(np.array([[7, 22], [41, 57]]), 17, ink, ink)
        self.assertEqual(runs.tolist(), [[7, 22], [41, 57], [76, 90]])
        np.testing.assert_array_equal(notes[:, :41], ink[:, :41])

    def test_thin_outlined_strokes_survive_the_final_mask(self) -> None:
        _, mask, ink = self._overlay_repair(['雪の山には誰もいない', '遠くの山々は白い雪だ'], 20)
        self.assertTrue(mask[ink].all())

    def test_small_overlay_includes_the_outer_rim(self) -> None:
        _, mask, ink = self._overlay_repair(['家で待つ', '家で待つ'], 15)
        self.assertTrue(mask[ink].all())

    def test_outlined_ink_stays_separate_from_scenery_and_bubbles(self) -> None:
        yy, xx = np.mgrid[:280, :260]
        paper = np.stack((80 + xx // 4, 100 + yy // 4, 85 + (xx + yy) // 5), axis=2).astype(np.uint8)
        for fill, outline in [([10, 10, 10], [248, 248, 248]),
                              ([204, 21, 30], [255, 255, 255]),
                              ([250, 250, 250], [9, 9, 9])]:
            image = paper.copy()
            core = np.zeros(image.shape[:2], np.uint8)
            for x, bottom in ((44, 241), (90, 142)):
                for y in range(18, bottom, 30):
                    cv2.rectangle(core, (x, y), (x + 19, y + 19), 1, 3)
            outer = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
            image[outer] = outline
            image[core > 0] = fill
            image[190:220, 78:130] = fill  # same colour in the unoccupied area
            image[55:212, 195:214] = fill
            raw = core * 255
            raw[55:212, 195:214] = 255
            box = [35, 19, 120, 247]
            overlay = TextBlock(xyxy=box.copy(), label='text', src_is_vertical=True)
            bubble = TextBlock(xyxy=[180, 40, 225, 229], label='text', src_is_vertical=True,
                               bubble_layout=True, bubble_shape=BubbleShape.rectangle((180, 40, 45, 189)))
            masks = [raw[19:247, 35:120] != 0, raw[40:229, 180:225] != 0]
            with patch.object(self.detector, '_postprocess', return_value=(raw, [overlay, bubble], masks)):
                mask, _ = self.detector.detect(image)
            self.assertTrue(overlay.uses_overlay_layout)
            self.assertEqual(overlay.xyxy, box)
            self.assertEqual(list(overlay.fg_colors), fill)
            self.assertEqual(list(overlay.bg_colors), outline)
            self.assertGreater(overlay.stroke_width, 0.)
            self.assertLessEqual(overlay._detected_font_size, 30)
            right, left = overlay.overlay_columns
            self.assertGreater(right[0], left[2])
            self.assertLess(right[3], 170)
            self.assertGreater(left[3], box[3])
            self.assertLess(left[1], box[1])
            self.assertTrue(mask[outer].all())
            self.assertFalse(mask[190:220, 78:130].any())
            self.assertFalse(bubble.uses_stroke_mask)
            np.testing.assert_array_equal(mask[:, 168:], self.detector._refine_mask(raw)[:, 168:])
            recovered = detector_koharu._overlay_ink_region(image, overlay, None)
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered.columns, overlay.overlay_columns)

    def test_emphasis_dots_survive_detection_and_mask_filtering_without_moving_text(self) -> None:
        from ballontranslator.modules.inpaint.base import filter_mask_by_bboxes, stroke_mask_region

        image, block = _outlined_columns((24,))
        image = np.pad(image, ((0, 0), (0, 25), (0, 0)), mode='edge')
        reference = detector_koharu._overlay_ink_region(image, block, None)
        self.assertIsNotNone(reference)
        dots = np.zeros(image.shape[:2], np.uint8)
        for y in (28, 58, 88, 118):
            cv2.circle(dots, (55, y), 6, 1, -1)
            cv2.circle(dots, (55, y), 3, 2, -1)
        image[dots == 1] = 245
        image[dots == 2] = 8
        cv2.circle(image, (55, 176), 6, (245,) * 3, -1)  # isolated light
        raw = np.zeros_like(dots)
        x, y, u, v = block.xyxy
        raw[y:v, x:u] = 255
        with patch.object(self.detector, '_postprocess', return_value=(raw, [block], [raw[y:v, x:u] > 0])):
            mask, _ = self.detector.detect(image)
        self.assertEqual(block.overlay_columns, reference.columns)
        self.assertEqual(len(block.overlay_marks), 4)
        self.assertTrue(mask[dots > 0].all())
        self.assertFalse(mask[176, 55])
        self.assertFalse(mask[43, 55])
        restored = TextBlock(**json.loads(json_dump_nested_obj(block.to_dict())))
        np.testing.assert_array_equal(filter_mask_by_bboxes(mask, [restored]), mask)
        # The adjacent block can occupy part of a mark even outside its box.
        other = TextBlock(xyxy=[66, 10, 80, 44], src_is_vertical=True, label='text',
                          overlay_columns=[[65, 10, 81, 44]], overlay_marks=[[52, 23, 61, 34]])
        (l, t, _, _), kept = stroke_mask_region(mask, restored, [other])
        self.assertFalse(kept[28 - t, 55 - l])
        self.assertTrue(kept[58 - t, 55 - l])
        self.assertFalse(filter_mask_by_bboxes(np.zeros_like(mask), [restored]).any())

    def test_emphasis_requires_repeated_matching_outlined_dots(self) -> None:
        background, block = _outlined_columns((24,))
        for name, ys in [('isolated', (28, 58)), ('uneven', (28, 52, 87, 111)),
                         ('no rim', (28, 58, 88)), ('other colour', (28, 58, 88)),
                         ('lights', (28, 58, 88)), ('bars', (28, 58, 88))]:
            with self.subTest(name=name):
                scene = np.pad(background, ((0, 0), (0, 25), (0, 0)), mode='edge')
                for y in ys:
                    if name == 'bars':
                        scene[y - 9:y + 10, 51:60] = 245
                        scene[y - 6:y + 7, 54:57] = 8
                        continue
                    if name != 'no rim':
                        cv2.circle(scene, (55, y), 6, (245,) * 3, -1)
                    if name != 'lights':
                        colour = (200, 10, 20) if name == 'other colour' else (8,) * 3
                        cv2.circle(scene, (55, y), 3, colour, -1)
                region = detector_koharu._overlay_ink_region(scene, block, None)
                self.assertIsNotNone(region)
                self.assertEqual(region.marks, [])
                l, t, _, _ = region.box
                self.assertTrue(all(not region.mask[y - t, 55 - l] for y in ys))

    def test_bubble_constraint_excludes_otherwise_valid_overlay(self) -> None:
        image, block = _outlined_columns((16,))
        self.assertIsNotNone(detector_koharu._overlay_ink_region(image, block, None))
        block.bubble_shape = BubbleShape.rectangle((0, 0, 60, 216))
        for enabled in (True, False):
            with self.subTest(layout=enabled):
                block.bubble_layout = enabled
                self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))

    def test_unoutlined_patch_between_letters_is_not_part_of_the_mask(self) -> None:
        image, block = _outlined_columns((16,))
        image[41:45, 23:37] = 8
        region = detector_koharu._overlay_ink_region(image, block, None)
        self.assertIsNotNone(region)
        x, y, _, _ = region.box
        self.assertEqual(region.mask[43 - y, 30 - x], 0)
        self.assertNotEqual(region.mask[30 - y, 30 - x], 0)

    def test_overlay_requires_a_continuous_outline_with_an_outer_edge(self) -> None:
        image, block = _outlined_columns((16,))
        self.assertIsNotNone(detector_koharu._overlay_ink_region(image, block, None))
        # A few bright lines near every stroke are not a continuous outline.
        broken = image.copy()
        broken[(image[:, :, 0] == 245) & (np.arange(image.shape[1]) % 2 == 0)] = [90, 110, 144]
        self.assertIsNone(detector_koharu._overlay_ink_region(broken, block, None))
        # Turn the entire background into the same colour as the outline.
        image[image[:, :, 0] != 8] = 245
        self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))

    def test_partial_rims_cannot_establish_an_extra_column(self) -> None:
        image, block = _outlined_columns((16, 16))
        # The dark patches on the right have highlights only above and below.
        image[:, 63:66] = image[:, 82:85] = [90, 110, 144]
        region = detector_koharu._overlay_ink_region(image, block, None)
        self.assertIsNotNone(region)
        self.assertEqual(len(region.columns), 1)
        x, y, _, _ = region.box
        self.assertNotEqual(region.mask[30 - y, 30 - x], 0)
        self.assertEqual(region.mask[30 - y, 74 - x], 0)

    def test_gaps_reveal_plain_paper_when_both_sides_show_artwork(self) -> None:
        image = np.full((216, 60, 3), [90, 110, 144], np.uint8)
        # Only the gaps between hollow characters span the white strip.
        image[:, 19:41] = 245
        for top in range(20, 200, 30):
            image[top - 2:top + 18, 20:40] = 20
            image[top:top + 16, 22:38] = 245
        block = TextBlock(xyxy=[19, 17, 41, 190], label='text', src_is_vertical=True)
        self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))

    def test_overlay_does_not_guess_between_equally_plausible_ink_colours(self) -> None:
        image, block = _outlined_columns((16,), alternating=True)
        self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))

    def test_overlay_rejects_a_column_much_wider_than_its_neighbours(self) -> None:
        image, block = _outlined_columns((16, 16, 16))
        self.assertIsNotNone(detector_koharu._overlay_ink_region(image, block, None))
        image, block = _outlined_columns((16, 16, 27))
        self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))

    def test_hollow_black_characters_on_plain_paper_are_not_white_overlays(self) -> None:
        for reverse in (False, True):
            for background in (245, 255):
                image = np.full((216, 60, 3), background, dtype=np.uint8)
                for top in range(20, 200, 30):
                    # A row of hollow enclosures appears to have a perfect
                    # narrow rim if only the holes are taken as the ink.
                    image[top - 2:top + 18, 20:40] = 20
                    image[top:top + 16, 22:38] = background
                if reverse:
                    image = 255 - image
                block = TextBlock(xyxy=[19, 17, 41, 190], label='text', src_is_vertical=True)
                with self.subTest(reverse=reverse, background=background):
                    self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))
                    tight = image[17:190, 19:41].copy()
                    block.xyxy = [0, 0, 22, 173]
                    self.assertIsNone(detector_koharu._overlay_ink_region(tight, block, None))

    def test_screened_background_keeps_dark_or_light_ink_and_a_measurable_rim(self) -> None:
        image, block = _outlined_columns((16,))
        yy, xx = np.indices(image.shape[:2])
        sky = (image[:, :, 1] != 245) & (image[:, :, 0] != 8)
        image[sky] = 0
        image[sky & ((yy + xx) % 5 < 2)] = 245
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                result = detector_koharu._overlay_ink_region(255 - image if reverse else image, block, None)
                self.assertIsNotNone(result)
                self.assertEqual(result.fill, [247 if reverse else 8] * 3)
                self.assertEqual(result.outline, [10 if reverse else 245] * 3)
                self.assertEqual(len(result.columns), 1)

    def test_plain_paper_and_unoutlined_art_are_not_overlays(self) -> None:
        for level in (80, 245):
            image = np.full((200, 70, 3), level, np.uint8)
            image[10:175:9, 20:45] = 7
            block = TextBlock(xyxy=[0, 0, 70, 200], label='text', src_is_vertical=True)
            self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))
            block.label = 'onomatopoeia'
            self.assertIsNone(detector_koharu._overlay_ink_region(image, block, None))

    def test_clipped_letter_touching_an_outer_rule_never_pulls_in_the_frame(self) -> None:
        # Both stems cross the top of the box. Only the left one joins the frame.
        image = np.full((100, 140, 3), 220, np.uint8)
        image[17:35, 38:43] = image[17:35, 96:101] = 5
        image[17, 8:85] = 5
        core = (image[20:80, 10:130, 0] == 5).astype(np.uint8)
        (x, y, _, _), grown, _ = detector_koharu._panel_edges(
            image, [10, 20, 130, 80], core, 14., 100., False)
        self.assertTrue(grown[20 - y:35 - y, 38 - x:43 - x].all())
        self.assertTrue(grown[17 - y:35 - y, 96 - x:101 - x].all())
        self.assertFalse(grown[17 - y, 10 - x:85 - x].any())

    def test_speed_lines_between_thick_white_outlines_do_not_form_a_panel(self) -> None:
        image = np.full((240, 120, 3), 236, np.uint8)
        for y in range(-40, 260, 16):
            cv2.line(image, (0, y), (120, y + 27), (48,) * 3, 2)
        ink = np.zeros(image.shape[:2], np.uint8)
        for x in (22, 62):
            for y in range(18, 220, 24):
                cv2.rectangle(ink, (x, y), (x + 20, y + 16), 1)
                cv2.line(ink, (x + 4, y + 8), (x + 16, y + 8), 1, 2)
        outlined = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) != 0
        image[outlined] = 255
        for fill in ((0, 0, 0), (200, 30, 40)):
            with self.subTest(fill=fill):
                image[ink != 0] = fill
                block = TextBlock(xyxy=[15, 11, 90, 234], label='text', src_is_vertical=True)
                raw = outlined.astype(np.uint8) * 255
                result = (raw, [block], [outlined[11:234, 15:90]])
                with patch.object(self.detector, '_postprocess', return_value=result):
                    mask, _ = self.detector.detect(image)
                self.assertFalse(block.plain_text_panel)
                self.assertTrue(mask[outlined].all())

    def test_speed_lines_the_same_colour_as_text_are_not_panel_strokes(self) -> None:
        # A black outline on black paper is invisible to the rim contrast check.
        image = np.zeros((240, 120, 3), np.uint8)
        for y in range(-40, 260, 16):
            cv2.line(image, (0, y), (120, y + 27), (255,) * 3, 2)
        ink = np.zeros(image.shape[:2], np.uint8)
        for x in (30, 70):
            for y in range(18, 220, 35):
                cv2.rectangle(ink, (x, y), (x + 18, y + 16), 1)
        outlined = cv2.dilate(ink, np.ones((11, 11), np.uint8)) != 0
        image[outlined] = 0
        image[ink != 0] = 255
        block = TextBlock(xyxy=[10, 11, 109, 234], label='text', src_is_vertical=True)
        for page in (image, 255 - image):
            self.assertIsNone(detector_koharu._panel_ink_region(page, block, outlined[11:234, 10:109]))

    def test_panel_allows_thirteen_percent_of_final_mask_beyond_six_pixels(self) -> None:
        image = np.full((160, 100, 3), 255, np.uint8)
        image[8::12] = 0
        block = TextBlock(xyxy=[0, 0, 100, 160], label='text', src_is_vertical=True)
        # All strokes span 100 pixels. Support to x=80 inclusive covers
        # 87 pixels with the six-pixel allowance, leaving exactly 13%.
        prediction = image[:, :, 0] == 0
        prediction[:, 81:] = False
        self.assertIsNotNone(detector_koharu._panel_ink_region(image, block, prediction))
        prediction[:, 80] = False
        self.assertIsNone(detector_koharu._panel_ink_region(image, block, prediction))

    def test_white_narration_keeps_panel_layout_with_or_without_black_frame(self) -> None:
        for framed in (False, True):
            with self.subTest(framed=framed):
                image = np.full((240, 160, 3), 255, np.uint8)
                for x in range(16, 148, 22):
                    for y in range(14, 220, 16):
                        image[y:y + 11, x:x + 10] = 0
                letters = image[:, :, 0] == 0
                if framed:
                    cv2.rectangle(image, (4, 4), (155, 235), (0,) * 3)
                prediction = image[:, :, 0] == 0
                block = TextBlock(xyxy=[0, 0, 160, 240], label='text', src_is_vertical=True)
                result = (prediction.astype(np.uint8) * 255, [block], [prediction])
                with patch.object(self.detector, '_postprocess', return_value=result):
                    mask, _ = self.detector.detect(image)
                self.assertTrue(block.uses_panel_layout)
                self.assertTrue(mask[letters].all())
                self.assertFalse(mask[prediction & ~letters].any())

    def test_panel_continues_clipped_letters_but_not_detached_ink_or_a_frame(self) -> None:
        gray = np.full((260, 172), 215, np.uint8)
        for x in (14, 49, 84, 119, 154):
            for y in range(14, 239, 20):
                gray[y:y + 12, x:x + 12] = 5
        letters = gray == 5
        gray[12, 47:55] = 5  # detached speck in the search strip
        gray[252, :] = 5  # rule
        gray[10, :] = 5
        box = [16, 16, 164, 244]
        for plane in (gray, 255 - gray):
            image = np.repeat(plane[:, :, None], 3, axis=2)
            panel = TextBlock(xyxy=box.copy(), label='text', src_is_vertical=True)
            raw = np.zeros_like(gray)
            local = letters[16:244, 16:164]
            raw[16:244, 16:164] = local * 255
            with patch.object(self.detector, '_postprocess', return_value=(raw, [panel], [local])):
                result, _ = self.detector.detect(image)
            self.assertTrue(panel.uses_panel_layout)
            self.assertEqual(panel.xyxy, box)
            self.assertAlmostEqual(panel.panel_column_pitch, 35., delta=.6)
            self.assertTrue(result[letters].all())
            self.assertFalse(result[(gray == 5) & ~letters].any())
            self.assertFalse(result[:, 32:39].any())

    def test_restore_bubble_mask_inside_the_panel_cleanup_margin(self) -> None:
        image = np.full((700, 180, 3), 230, np.uint8)
        image[24:182:8, 72:82] = 5
        image[25:183:8, 72:82] = 5
        image[38:170, 102:105] = 5
        mask = (image[:, :, 0] == 5).astype(np.uint8) * 255
        expected = self.detector._refine_mask(mask * (np.arange(180) >= 100))
        panel = TextBlock(xyxy=[50, 20, 100, 190], label='text', src_is_vertical=True)
        bubble = TextBlock(xyxy=[101, 26, 130, 184], label='text', bubble_layout=True,
                           bubble_shape=BubbleShape.rectangle((101, 26, 29, 158)))
        self.assertTrue(expected[:, 102:105].any())
        for blocks in ([panel, bubble], [bubble, panel]):
            masks = [mask[y:v, x:u] > 0 for x, y, u, v in (b.xyxy for b in blocks)]
            with patch.object(self.detector, '_postprocess', return_value=(mask, blocks, masks)):
                result, _ = self.detector.detect(image)
            self.assertTrue(panel.plain_text_panel)
            np.testing.assert_array_equal(result[:, 94:], expected[:, 94:])

    def test_panel_strokes_bypass_dilation_without_changing_nearby_bubbles(self) -> None:
        image = np.full((300, 250, 3), 230, np.uint8)
        image[20:80] = [205, 210, 220]  # artwork visible through a pale backing
        for x in (25, 48, 71, 94):
            for y in range(25, 264, 16):
                image[y:y + 11, x:x + 10] = 15
                image[y + 2:y + 7, x + 2:x + 8] = 219
                image[y + 11, x:x + 10] = 104
        image[20:265, 160:170] = 0
        original = image.copy()
        mask = (image[:, :, 0] < 100).astype(np.uint8) * 255
        mask[14:23, 19:111] = 255  # coarse masks can extend outside the box
        mask[25:36, 25:35] = 0  # a missing prediction must not leave the first glyph
        boxes = [[62, 18, 115, 278], [15, 18, 66, 278], [150, 15, 186, 275]]
        blocks = [TextBlock(xyxy=box, label='text', src_is_vertical=True) for box in boxes]
        blocks[-1].bubble_layout = True
        masks = [mask[y:v, x:u] > 0 for x, y, u, v in boxes]
        with patch.object(self.detector, '_postprocess', return_value=(mask, blocks, masks)):
            result, _ = self.detector.detect(image)
        self.assertEqual([b.plain_text_panel for b in blocks], [True, True, False])
        self.assertTrue(np.all(result[:, :115][original[:, :115, 0] <= 104]))
        self.assertFalse(result[:, 39:46].any())
        self.assertFalse(result[:, 61:69].any())
        self.assertFalse(result[:20, :115].any())
        np.testing.assert_array_equal(result[:, 135:], self.detector._refine_mask(mask)[:, 135:])
        np.testing.assert_array_equal(image, original)

    def test_labels_filter_both_blocks_and_masks(self) -> None:
        for index, label in enumerate(('text', 'onomatopoeia')):
            self.detector.updateParam('label', {name: name == label for name in ('text', 'onomatopoeia')})
            mask, blocks = self.detector.detect(self.img)
            self.assertEqual([b.label for b in blocks], [label])
            np.testing.assert_array_equal(mask, expected_cleanup(self.expected_mask(index)))
        self.detector.updateParam('label', {'text': False, 'onomatopoeia': False})
        self.detector.model.reset_mock()
        mask, blocks = self.detector.detect(self.img)
        self.assertEqual(blocks, [])
        self.assertFalse(mask.any())
        self.detector.model.assert_not_called()

    def test_thresholds_empty_predictions_and_topk_background(self) -> None:
        self.detector.updateParam('text threshold', 1)
        mask, blocks = self.detector.detect(self.img)
        self.assertEqual([b.label for b in blocks], ['onomatopoeia'])
        np.testing.assert_array_equal(mask, expected_cleanup(self.expected_mask(1)))
        self.detector.updateParam('onomatopoeia threshold', 1)
        mask, blocks = self.detector.detect(self.img)
        self.assertEqual(blocks, [])
        self.assertEqual(mask.shape, self.img.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertFalse(mask.any())
        # Ranking happens across all five logits, before label filtering.
        self.detector.num_select = 1
        self.detector.updateParam('text threshold', 0)
        mask, blocks = self.detector.detect(self.img)
        self.assertEqual(blocks, [])

    def test_font_multiplier_applies_once_without_changing_masks(self) -> None:
        original_mask, original = self.detector.detect(self.img)
        self.detector.updateParam('font size multiplier', 1.5)
        mask, blocks = self.detector.detect(self.img)
        np.testing.assert_array_equal(mask, original_mask)
        for before, after in zip(original, blocks):
            self.assertEqual(after.font_size, before.font_size * 1.5)
            self.assertEqual(after._detected_font_size, -1)

    def test_cleanup_matches_disk_morphology_at_edges_and_overlaps(self) -> None:
        for shape, radius in [((40, 80), 1), ((100, 256), 2), ((100, 768), 5),
                              ((100, 1024), 6), ((200, 2048), 12)]:
            with self.subTest(shape=shape):
                raw = np.zeros(shape, np.uint8)
                raw[:12, :12] = 255
                raw[-12:, -12:] = 255
                raw[20:40, 30:50] = 255
                raw[25:35, 35:45] = 0
                raw[20:40, 52:70] = 255
                instance = torch.from_numpy(np.where(raw > 0, 2., -2.).astype(np.float32))
                self.output['pred_masks'] = instance[None, None].expand(1, 300, *shape)
                self.detector.updateParam('label', {'text': True, 'onomatopoeia': False})
                mask, blocks = self.detector.detect(np.zeros((*shape, 3), np.uint8))
                np.testing.assert_array_equal(mask, expected_cleanup(raw, radius))
                self.assertEqual([b.label for b in blocks], ['text'])
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(mask[0, 0], 255)
                self.assertEqual(mask[-1, -1], 255)

    def test_cleanup_preserves_empty_instance_masks(self) -> None:
        self.output['pred_masks'].fill_(-2.)
        mask, blocks = self.detector.detect(self.img)
        self.assertEqual(len(blocks), 2)
        self.assertFalse(mask.any())
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, self.img.shape[:2])

    def test_boxes_clip_to_page_and_degenerate_boxes_are_ignored(self) -> None:
        self.output['pred_boxes'][0, 0] = torch.tensor([0, 0, .5, .5])
        self.output['pred_boxes'][0, 1] = torch.tensor([2, 2, .1, .1])
        mask, blocks = self.detector.detect(self.img)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].xyxy, [0, 0, 20, 10])
        np.testing.assert_array_equal(mask, expected_cleanup(self.expected_mask(0)))

    def test_mask_lines_determine_direction_rotation_and_ocr_geometry(self) -> None:
        self.detector.num_select = 1
        for vertical, angle in ((False, 0), (True, 0), (False, -22),
                                (True, -8.5), (False, 12.5), (True, 12.5), (False, 2)):
            with self.subTest(vertical=vertical, angle=angle):
                foreground = text_strips(vertical, angle)
                box_size = [.75, .5] if vertical else [.5, .75]
                self.detector.model.return_value = {
                    'pred_logits': torch.tensor([[[20., -20., -20., -20., -20.]]]),
                    'pred_boxes': torch.tensor([[[.5, .5, *box_size]]]),
                    'pred_masks': torch.from_numpy(np.where(foreground, 2., -2.)[None, None]).float(),
                }
                image = np.repeat(np.where(foreground, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
                mask, (block,) = self.detector.detect(image)
                np.testing.assert_array_equal(mask, expected_cleanup(foreground.astype(np.uint8) * 255))
                self.assertEqual(block.src_is_vertical, vertical)
                self.assertEqual(block.vertical, vertical)
                expected_angle = 0 if abs(angle) < 3 else angle
                self.assertAlmostEqual(block.angle, expected_angle, delta=.75)
                line = block.lines_array()[0]
                edge = line[1] - line[0]
                self.assertAlmostEqual(np.rad2deg(np.arctan2(edge[1], edge[0])), block.angle, delta=1)
                crop = block.get_transformed_region(image, 0, 48)
                self.assertEqual(crop.shape[0], 48)
                self.assertGreater(crop.shape[1], 0)
                self.assertTrue(np.any(crop < 128))
                restored = TextBlock(**json.loads(json_dump_nested_obj(block.to_dict())))
                self.assertEqual((restored.angle, restored.src_is_vertical, restored.vertical),
                                 (block.angle, vertical, vertical))

    def test_each_instance_uses_its_own_mask_before_cleanup(self) -> None:
        self.detector.num_select = 2
        self.detector.model.return_value = {
            'pred_logits': torch.tensor([[[20., -20., -20., -20., -20.],
                                          [-20., 20., -20., -20., -20.]]]),
            'pred_boxes': torch.tensor([[[.5, .5, .9, .9], [.5, .5, .9, .9]]]),
            'pred_masks': torch.from_numpy(np.where(np.stack([text_strips(), text_strips(True)]),
                                                    2., -2.)[None]).float(),
        }
        image = np.full((160, 160, 3), 255, np.uint8)
        _, blocks = self.detector.detect(image)
        self.assertEqual({block.label: block.src_is_vertical for block in blocks},
                         {'text': False, 'onomatopoeia': True})

    def test_ambiguous_or_empty_masks_fall_back_to_box_shape(self) -> None:
        mask = np.zeros((80, 80), bool)
        for populated in (False, True):
            if populated:
                mask[30:50, 30:50] = True
            for box, vertical in (([10, 0, 50, 80], True), ([0, 10, 80, 50], False),
                                  ([0, 0, 80, 80], False)):
                with self.subTest(populated=populated, box=box):
                    self.assertEqual(detector_koharu._mask_angle(mask, np.array(box)), (0., vertical))
        # A nearly square mask uses the box inside the 2% tie margin, but not beyond it.
        for width, vertical in ((49, False), (48, True)):
            mask = np.zeros((160, 160), bool)
            mask[30:80, 30:30 + width] = True
            self.assertEqual(detector_koharu._mask_angle(mask, np.array([10, 20, 150, 100])),
                             (0., vertical))

    def test_direction_samples_only_the_box_margin_and_clips_page_edges(self) -> None:
        foreground = np.zeros((160, 160), bool)
        foreground[1:4, :35] = foreground[25:28, :35] = foreground[49:52, :35] = True
        box = np.array([-1.25, -1.5, 36.25, 54.5])
        expected = detector_koharu._mask_angle(foreground, box)
        self.assertEqual(expected, (0., False))
        foreground[:, 45:150] = True
        self.assertEqual(detector_koharu._mask_angle(foreground, box), expected)

    def test_rgba_and_inference_failures_use_shared_entrypoint(self) -> None:
        mask, blocks = self.detector.detect(np.dstack((self.img, np.full((40, 80), 255, np.uint8))))
        self.assertEqual(len(blocks), 2)
        self.detector.model.side_effect = RuntimeError('inference failed')
        with self.assertRaisesRegex(ModuleRunError, 'inference failed'):
            self.detector.detect(self.img)

    def test_invalid_edits_keep_previous_value_and_loaded_model(self) -> None:
        model = self.detector.model
        for key, value in [('text threshold', float('nan')), ('text threshold', 1.1),
                           ('onomatopoeia threshold', -.1), ('detect size', 1024),
                           ('font size multiplier', 0), ('device', 'bad'),
                           ('label', {'text': 'false'}), ('model path', None)]:
            with self.subTest(key=key, value=value):
                previous = self.detector.get_param_value(key)
                with patch.object(self.detector.logger, 'warning') as warning:
                    self.detector.updateParam(key, value)
                warning.assert_called_once()
                self.assertEqual(self.detector.get_param_value(key), previous)
                self.assertIs(self.detector.model, model)

    def test_saved_settings_discard_only_invalid_portions(self) -> None:
        with patch.object(KoharuDetector.logger, 'warning') as warning:
            detector = KoharuDetector(**{
                'text threshold': {'value': .6}, 'onomatopoeia threshold': float('inf'),
                'mask dilate size': 7, 'removed setting': 12,
                'mask postprocessing': {'value': 'ctd'},
                'label': {'value': {'text': False, 'onomatopoeia': 'false', 'bubble': True}},
            })
        self.assertTrue(warning.called)
        self.assertEqual(detector.get_param_value('text threshold'), .6)
        self.assertEqual(detector.get_param_value('onomatopoeia threshold'), .3)
        self.assertNotIn('mask dilate size', detector.params)
        self.assertNotIn('mask postprocessing', detector.params)
        self.assertEqual(detector.get_param_value('label'), {'text': False, 'onomatopoeia': True})
        self.assertFalse(detector.all_model_loaded())
        self.assertEqual(KoharuDetector().get_param_value('text threshold'), .25)

    def test_reloads_are_lazy_and_only_for_model_or_device_changes(self) -> None:
        model = self.detector.model
        with patch.object(self.detector, 'load_model') as load:
            self.detector.updateParam('device', 'cpu')
            self.detector.updateParam('detect size', 1152)
            self.detector.updateParam('text threshold', '.4')
            self.assertIs(self.detector.model, model)
            self.detector.updateParam('device', 'mps')
            self.assertIsNone(self.detector.model)
            self.detector.model = model
            self.detector.updateParam('model path', 'other/model.safetensors')
            self.assertIsNone(self.detector.model)
            load.assert_not_called()

    def test_loading_is_local_strict_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.safetensors'
            path.touch()
            config_path = path.with_name('config.json')
            config = {'architecture': 'RFDETRSeg2XLarge', 'resolution': 1920, 'num_select': 160,
                      'classes': {'0': 'text', '1': 'onomatopoeia', '2': 'bubble', '3': 'panel'}}
            config_path.write_text(json.dumps(config), encoding='utf-8')
            model = Mock()
            model.to.return_value = model
            model.eval.return_value = model
            factory = Mock(return_value=SimpleNamespace(model=SimpleNamespace(model=model)))
            weights = Mock(return_value={})
            self.detector.updateParam('model path', str(path))
            with patch.dict(sys.modules, {'rfdetr': SimpleNamespace(RFDETRSeg2XLarge=factory),
                                          'safetensors.torch': SimpleNamespace(load_file=weights)}):
                self.detector.load_model()
                self.detector.load_model()
                factory.assert_called_once_with(pretrain_weights=None, resolution=1920,
                    positional_encoding_size=160, num_classes=4, num_select=160, device='cpu')
                weights.assert_called_once_with(str(path))
                model.load_state_dict.assert_called_once_with({}, strict=True)
                self.assertTrue(self.detector.unload_model())
                model.load_state_dict.side_effect = RuntimeError('incompatible weights')
                with self.assertRaisesRegex(RuntimeError, 'incompatible weights'):
                    self.detector.load_model()
                self.assertFalse(self.detector.all_model_loaded())
                config['resolution'] = 1000
                config_path.write_text(json.dumps(config), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'multiple of 24'):
                    self.detector.load_model()

    def test_missing_files_fail_with_setup_message(self) -> None:
        self.detector.updateParam('model path', '/missing/koharu/model.safetensors')
        with self.assertRaisesRegex(FileNotFoundError, 'config.json together'):
            self.detector.load_model()


class KoharuMetadataTests(unittest.TestCase):
    def test_metadata_is_lazy(self) -> None:
        result = subprocess.run([sys.executable, '-c', '''
import sys
from pathlib import Path
from ballontranslator.modules import TEXTDETECTORS
from ballontranslator.modules.lazy_registry import validate_lazy_module_specs
spec = TEXTDETECTORS.get_spec('koharu')
assert spec is not None and not validate_lazy_module_specs([spec])
assert spec.params['label']['value'] == {'text': True, 'onomatopoeia': True}
assert spec.params['detect size']['value'] == 1152
assert 'mask postprocessing' not in spec.params
assert 'mask dilate size' not in spec.params
assert 'transformers>=5.1,<6' in spec.dependencies
download, = spec.download_file_list
assert download['files'] == ['model.safetensors', 'config.json']
assert (Path(download['save_dir']) / download['files'][0]).as_posix() == spec.params['model path']['value']
assert len(download['sha256_pre_calculated']) == 2
assert all(len(digest) == 64 for digest in download['sha256_pre_calculated'])
assert not any(name in sys.modules for name in ('torch', 'transformers', 'rfdetr',
    'ballontranslator.modules.textdetector.detector_koharu'))
'''], capture_output=True, text=True, env=os.environ.copy())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_older_config_discards_removed_settings_without_changing_ctd(self) -> None:
        saved = {'ctd': {'mask dilate size': 4}, 'koharu': {
            'mask postprocessing': {'value': 'ctd'}, 'mask dilate size': {'value': 7},
            'text threshold': {'value': .7},
        }}
        with patch('ballontranslator.modules.base.LOGGER.warning') as warning:
            merge_config_module_params(saved, ['ctd', 'koharu'], TEXTDETECTORS.get)
        warning.assert_any_call('Found invalid koharu config: mask postprocessing')
        warning.assert_any_call('Found invalid koharu config: mask dilate size')
        self.assertEqual(saved['ctd']['mask dilate size'], 4)
        self.assertEqual(saved['koharu']['text threshold']['value'], .7)
        self.assertEqual(saved['koharu']['detect size']['value'], 1152)
        self.assertNotIn('mask postprocessing', saved['koharu'])
        self.assertNotIn('mask dilate size', saved['koharu'])

    def test_doctest(self) -> None:
        self.assertEqual(doctest.testmod(detector_koharu).failed, 0)


class SourceStyleTests(unittest.TestCase):
    """Source lettering colour, halo and size recorded for typesetting."""

    def test_bubble_dialogue_keeps_dark_ink_without_halo_and_measures_columns(self) -> None:
        page = np.full((120, 120, 3), 255, np.uint8)
        page[20:100, 30:42] = page[20:100, 60:72] = 0
        size, ink, halo = detector_koharu._source_style(page, (24, 14, 78, 106), True, True)
        self.assertAlmostEqual(size, 12 / .92)
        self.assertEqual((ink, halo), ([0, 0, 0], None))

    def test_light_lettering_on_a_dark_band_stays_light(self) -> None:
        page = np.zeros((80, 200, 3), np.uint8)
        page[30:44, 20:180] = 255
        size, ink, halo = detector_koharu._source_style(page, (10, 20, 190, 54), False, False)
        self.assertAlmostEqual(size, 14 / .92)
        self.assertEqual((ink, halo), ([255, 255, 255], None))

    def test_text_on_a_plate_over_artwork_keeps_the_plate_as_its_halo(self) -> None:
        page = np.random.default_rng(0).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        page[20:100, 30:70] = 255
        page[30:90, 44:56] = 0
        _, ink, halo = detector_koharu._source_style(page, (30, 20, 70, 100), True, False)
        self.assertEqual((ink, halo), ([0, 0, 0], [255, 255, 255]))
        # Inside a bubble the same plate is the bubble itself.
        self.assertIsNone(detector_koharu._source_style(page, (30, 20, 70, 100), True, True)[2])

    def test_flat_boxes_keep_the_defaults(self) -> None:
        page = np.full((40, 40, 3), 128, np.uint8)
        self.assertEqual(detector_koharu._source_style(page, (5, 5, 35, 35), True, True), (-1., None, None))
        block = TextBlock(xyxy=[5, 5, 35, 35], src_is_vertical=True, label='text')
        block.font_size = 7
        detector_koharu._apply_source_style(page, [block], 1.)
        self.assertEqual((block.font_size, block._detected_font_size, block.fg_colors), (7, -1, [0, 0, 0]))

    def test_page_dialogue_shares_one_size_and_only_a_halo_gets_a_stroke(self) -> None:
        page = np.full((120, 300, 3), 255, np.uint8)
        page[20:100, 30:42] = page[20:100, 130:143] = page[20:100, 230:254] = 0
        dialogue = [TextBlock(xyxy=[24, 14, 48, 106], src_is_vertical=True, label='text'),
                    TextBlock(xyxy=[124, 14, 149, 106], src_is_vertical=True, label='text')]
        effect = TextBlock(xyxy=[224, 14, 260, 106], src_is_vertical=True, label='onomatopoeia')
        detector_koharu._apply_source_style(page, dialogue + [effect], 2.)
        self.assertEqual(dialogue[0]._detected_font_size, dialogue[1]._detected_font_size)
        self.assertAlmostEqual(dialogue[0]._detected_font_size, 12.5 / .92 * 2)
        self.assertAlmostEqual(effect.font_size, 24 / .92 * 2)
        # The OCR stage turns a stroke on only where the colours differ.
        for block in dialogue + [effect]:
            block.recalulate_stroke_width()
        self.assertEqual(primary_stroke(dialogue[0].fontformat.text_effects).width, 0.)
        halo_page = np.random.default_rng(1).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        halo_page[20:100, 30:70] = 255
        halo_page[30:90, 44:56] = 0
        caption = TextBlock(xyxy=[30, 20, 70, 100], src_is_vertical=True, label='text')
        detector_koharu._apply_source_style(halo_page, [caption], 1.)
        caption.recalulate_stroke_width()
        self.assertEqual(caption.bg_colors, [255, 255, 255])
        self.assertGreater(primary_stroke(caption.fontformat.text_effects).width, 0.)

    def test_unmeasured_dialogue_takes_the_page_size_and_effects_stay_open(self) -> None:
        page = np.full((120, 300, 3), 255, np.uint8)
        page[20:100, 30:42] = 0
        # A flat grey box has no lettering contrast to measure.
        page[10:110, 120:290] = 200
        measured = TextBlock(xyxy=[24, 14, 48, 106], src_is_vertical=True, label='text')
        faint = TextBlock(xyxy=[130, 20, 170, 100], src_is_vertical=True, label='text')
        effect = TextBlock(xyxy=[230, 20, 280, 100], src_is_vertical=True, label='onomatopoeia')
        detector_koharu._apply_source_style(page, [measured, faint, effect], 1.)
        self.assertAlmostEqual(faint._detected_font_size, 12 / .92)
        self.assertEqual(faint.font_size, faint._detected_font_size)
        self.assertEqual(effect._detected_font_size, -1)

    def test_bubble_dialogue_and_free_text_are_evened_separately(self) -> None:
        page = np.full((140, 400, 3), 255, np.uint8)
        widths = (37, 37, 28, 24)
        blocks = []
        for index, width in enumerate(widths):
            x = 20 + index * 95
            page[20:120, x:x + width] = 0
            frame = (x - 10, 10, width + 20, 120)
            bubble = index >= 2
            blocks.append(TextBlock(
                xyxy=[x - 6, 14, x + width + 6, 126], src_is_vertical=True, label='text',
                bubble_shape=BubbleShape.rectangle(frame) if bubble else None, bubble_layout=bubble))
        detector_koharu._apply_source_style(page, blocks, 1.)
        free, dialogue = blocks[:2], blocks[2:]
        self.assertAlmostEqual(free[0]._detected_font_size, 37 / .92)
        # Narration no longer drags the dialogue median up to its own size.
        self.assertAlmostEqual(dialogue[0]._detected_font_size, 26 / .92)
        self.assertEqual(dialogue[0]._detected_font_size, dialogue[1]._detected_font_size)

    def test_faint_halos_on_changing_scenery_stay_out_of_panel_layout(self) -> None:
        yy, xx = np.mgrid[:240, :140]
        letters = np.zeros((240, 140), np.uint8)
        for x in (18, 55, 92):
            for y in range(15, 220, 25):
                letters[y:y + 17, x:x + 16] = 1
                letters[y + 3:y + 14, x + 3:x + 13] = 0
        rim = cv2.dilate(letters, np.ones((7, 7), np.uint8)).astype(np.float32)
        glow = cv2.GaussianBlur(rim, (0, 0), 2.)
        block = TextBlock(xyxy=[0, 0, 140, 240], src_is_vertical=True, label='text')
        for phase, strength in enumerate((12, 14, 16, 18, 20, 22)):
            field = 193 + 12 * np.sin(.032 * xx + phase) + 8 * np.cos(.071 * yy)
            image = np.where(letters, 15, field + strength * glow).astype(np.uint8)
            page = np.repeat(image[:, :, None], 3, axis=2)
            self.assertIsNone(detector_koharu._panel_strokes(page, block, letters), phase)
        # Equally bright colours can also vary away from the letters.
        colours = np.where((xx < 70)[:, :, None], [150, 210, 190], [236, 166, 190])
        page = np.where(letters[:, :, None], 15, colours).astype(np.uint8)
        self.assertIsNone(detector_koharu._panel_strokes(page, block, letters))

    def test_column_spacing_ignores_ruby_and_single_column_has_no_pitch(self) -> None:
        core = np.zeros((84, 120), np.uint8)
        core[5:80:3, 8:22] = 1
        core[5:80:3, 24:29] = 1
        self.assertEqual(detector_koharu._panel_column_pitch(core, 14.), 0.)
        core[5:80:3, 37:51] = core[5:80:3, 66:80] = 1
        self.assertEqual(detector_koharu._panel_column_pitch(core, 14.), 29.)

    def test_detached_ink_requires_a_nearby_stroke_and_a_supported_track(self) -> None:
        image = np.full((220, 110, 3), 220, np.uint8)
        for x in (10, 56):
            for y in (10, 36, 62, 88, 114, 140, 166):
                image[y:y + 14, x:x + 16] = 10
        image[88:102, 16:26] = 220
        image[88:102, 56:72] = 220
        support = image[:, :, 0] == 10
        # Narrow the local prediction, leaving the detached dot outside
        # the reach of the column estimator in this part of the line.
        support[48:143, 16:26] = False
        image[50:140, 16:26] = 220
        image[92:94, 21:23] = image[92:94, 31:33] = image[214:216, 21:23] = 10
        block = TextBlock(xyxy=[0, 0, 110, 220], label='text', src_is_vertical=True)
        strokes = detector_koharu._panel_strokes(image, block, support)
        self.assertIsNotNone(strokes)
        self.assertTrue(strokes[92:94, 21:23].all())
        self.assertFalse(strokes[92:94, 31:33].any())
        self.assertFalse(strokes[214:216, 21:23].any())

    def test_uneven_paper_is_rejected_even_when_ink_support_is_exact(self) -> None:
        # The two tones alternate equally close to and far from the ink.
        gray = np.tile(np.array([165, 235], np.uint8), (80, 24))
        gray[8:73:8, 14:26] = 5
        gray[9:74:8, 14:26] = 5
        block = TextBlock(xyxy=[0, 0, 48, 80], src_is_vertical=True, label='text')
        page = np.repeat(gray[:, :, None], 3, axis=2)
        self.assertIsNone(detector_koharu._panel_strokes(page, block, gray == 5))

    def test_panel_keeps_frame_even_when_prediction_includes_the_frame(self) -> None:
        gray = np.full((240, 160), 215, np.uint8)
        for x in range(16, 148, 22):
            for y in range(14, 220, 16):
                gray[y:y + 11, x:x + 10] = 5
        letters = gray == 5
        cv2.rectangle(gray, (4, 4), (155, 235), 5)
        frame = (gray == 5) & ~letters
        block = TextBlock(xyxy=[0, 0, 160, 240], src_is_vertical=True, label='text')
        page = np.repeat(gray[:, :, None], 3, axis=2)
        strokes = detector_koharu._panel_strokes(page, block, letters | frame)
        self.assertIsNotNone(strokes)
        self.assertTrue(strokes[letters].all())
        self.assertFalse(strokes[frame].any())

    def test_panel_paper_is_never_returned_as_a_stroke_colour(self) -> None:
        page = np.random.default_rng(31).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        page[20:100, 30:70] = 218
        page[30:90, 44:56] = 7
        args = (page, (30, 20, 70, 100), True, False, page[20:100, 30:70, 0] == 7)
        self.assertEqual(detector_koharu._source_style(*args)[2], [218] * 3)
        _, ink, halo = detector_koharu._source_style(*args, plain_panel=True)
        self.assertEqual(ink, [7] * 3)
        self.assertIsNone(halo)

    def test_panel_decision_depends_on_paper_not_length_or_ocr_split(self) -> None:
        gray = np.full((70, 40), 198, np.uint8)
        gray[9:60:12, 13:23] = 10
        gray[10:61:12, 13:23] = 10
        mask = gray < 100
        block = TextBlock(xyxy=[0, 0, 40, 70], src_is_vertical=True, label='text')

        def segment(page: np.ndarray) -> np.ndarray | None:
            return detector_koharu._panel_strokes(np.repeat(page[:, :, None], 3, axis=2), block, mask)

        for page in (gray, 255 - gray):
            strokes = segment(page)
            self.assertIsNotNone(strokes)
            self.assertTrue(strokes[mask].all())
        outlined = gray.copy()
        outlined[cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
        outlined[mask] = 10
        self.assertIsNone(segment(outlined))
        noisy = gray.copy()
        noisy[:, :10] = 18
        self.assertIsNone(segment(noisy))
        block.label = 'onomatopoeia'
        self.assertIsNone(segment(gray))
        block.label = 'text'
        block.bubble_layout = True
        self.assertIsNone(segment(gray))

    def test_touching_text_is_not_mistaken_for_a_rule_or_the_outer_ring(self) -> None:
        gray = np.full((240, 150), 10, np.uint8)
        gray[10:230, 10:140] = 198
        for x in range(18, 134, 20):
            for y in range(18, 220, 16):
                gray[y:y + 11, x:x + 10] = 10
        gray[24:57, 23] = 10
        mask = gray[10:230, 10:140] == 10
        for plane, expected in ((gray, 10), (255 - gray, 245)):
            image = np.repeat(plane[:, :, None], 3, axis=2)
            block = TextBlock(xyxy=[10, 10, 140, 230], src_is_vertical=True, label='text')
            strokes = detector_koharu._panel_strokes(image, block, mask)
            self.assertTrue(strokes[mask].all())
            block.plain_text_panel = True
            detector_koharu._apply_source_style(image, [block], 1.5, [mask])
            self.assertEqual(list(block.fg_colors), [expected] * 3)
            self.assertAlmostEqual(block._detected_font_size, 10 / .92)

    def test_panel_flag_defaults_off_and_is_validated_on_loading_and_saving(self) -> None:
        self.assertFalse(TextBlock().uses_panel_layout)
        self.assertFalse(TextBlock(plain_text_panel='false').plain_text_panel)
        block = TextBlock(label='text', src_is_vertical=True, plain_text_panel=True)
        self.assertTrue(TextBlock(**block.to_dict(deep_copy=True)).uses_panel_layout)
        block.bubble_shape = BubbleShape.rectangle((0, 0, 100, 100))
        self.assertFalse(block.uses_panel_layout)
        block.plain_text_panel = 1
        with self.assertRaises(ValueError):
            block.to_dict()

    def test_text_mask_keeps_background_lines_from_merging_tight_columns(self) -> None:
        page = np.full((200, 120, 3), 255, np.uint8)
        # Speed lines cross the box, bridging two columns eight pixels apart.
        page[20:180:10, 5:90] = 0
        page[20:180, 30:42] = page[20:180, 50:62] = 0
        box = (10, 14, 82, 186)
        text_mask = np.zeros((172, 72), bool)
        text_mask[6:166, 20:32] = text_mask[6:166, 40:52] = True
        merged, _, _ = detector_koharu._source_style(page, box, True, False)
        size, _, _ = detector_koharu._source_style(page, box, True, False, text_mask)
        self.assertGreater(merged, 60)
        self.assertGreaterEqual(size, 12 / .92)
        self.assertLess(size, 17 / .92)


class PanelOrderTests(unittest.TestCase):
    def page(self, *panels: tuple) -> np.ndarray:
        image = np.full((400, 400, 3), 255, np.uint8)
        for x1, y1, x2, y2 in panels:
            image[y1:y2, x1:x2] = 60
        return image

    def test_side_by_side_panels_are_read_in_text_direction_after_the_row_above(self) -> None:
        image = self.page((10, 10, 390, 120), (210, 140, 390, 390), (10, 140, 190, 390))
        boxes = [(20, 150, 60, 200), (220, 300, 260, 350), (300, 20, 340, 60), (230, 150, 270, 200)]
        self.assertEqual(text_panels(image, boxes, True), [[2], [1, 3], [0]])
        self.assertEqual(text_panels(image, boxes, False), [[2], [0], [1, 3]])

    def test_unclear_panels_keep_page_wide_order(self) -> None:
        overlapping = self.page((10, 10, 300, 300), (100, 100, 390, 390))
        two = self.page((10, 10, 190, 390), (210, 10, 390, 390))
        for image, boxes in ((overlapping, [(20, 20, 60, 60), (320, 320, 360, 360)]),
                             (two, [(20, 20, 60, 60), (180, 20, 220, 60)]),
                             (two, [(20, 20, 60, 60), (30, 300, 70, 340)]),
                             (np.full((400, 400, 3), 255, np.uint8), [(20, 20, 60, 60), (220, 20, 260, 60)])):
            with self.subTest(boxes=boxes):
                self.assertIsNone(text_panels(image, boxes, True))


if __name__ == '__main__':
    unittest.main()
