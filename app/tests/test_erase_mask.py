"""Ownership and storage of actual completed repairs, independent of display frames."""
import base64
import json
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import tests.test_canvas_save_state as fixture
from ballontranslator.modules.inpaint import base
from ballontranslator.ui import module_manager as mm
from ballontranslator.utils import merger
from ballontranslator.utils.bubble_shape import BubbleShape
from ballontranslator.utils.erase_mask import has_unclaimed_ink, pack_mask, page_masks, union_masks, unpack_mask
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


def expanded(record, shape=(40, 80)):
    canvas = np.zeros(shape, np.uint8)
    if record:
        _, x, y, width, height, _ = record
        canvas[y:y + height, x:x + width] = unpack_mask(record)
    return canvas


class ErasureTests(unittest.TestCase):
    def test_empty_frame_needs_visible_unowned_ink_inside_page_and_outside_protection(self):
        frame = TextBlock([-2, -1, 6, 7], erase_mask=[])
        mask = np.zeros((8, 8), np.uint8)
        mask[1, 1:5] = mask[1, 6] = 255
        protected = np.zeros_like(mask, bool)
        protected[1, 4] = True
        owners = [TextBlock(erase_mask=pack_mask([[1, 1]], 1, 1)),
                  TextBlock(kept_mask=pack_mask([[1]], 3, 1)), frame]
        self.assertFalse(has_unclaimed_ink(frame, mask, owners, protected))
        mask[1, 5] = 255
        self.assertTrue(has_unclaimed_ink(frame, mask, owners, protected))
        frame.xyxy = [-8, 0, -1, 7]
        self.assertFalse(has_unclaimed_ink(frame, mask, owners, protected))

    def test_non_byte_aligned_sparse_mask_survives_json_and_frame_edits(self):
        ink = np.zeros((13, 20), np.uint8)
        ink[2, 5], ink[8, 15] = 1, 127
        record = pack_mask(ink, 8, 20)
        self.assertEqual(record[:5], [1, 13, 22, 11, 7])
        block = TextBlock([10, 20, 30, 40], erase_mask=record)
        block.adjust_pos(77, 12)
        block.angle = 44
        block._bounding_rect = [25, 30, 90, 60]
        self.assertEqual(block.to_dict()['erase_mask'], record)
        np.testing.assert_array_equal(expanded(record)[20:33, 8:28], ink != 0)
        self.assertNotIn('erase_mask', TextBlock().to_dict())
        self.assertEqual(TextBlock(erase_mask=[]).to_dict()['erase_mask'], [])

    def test_save_reopen_and_export_private_metadata(self):
        with TemporaryDirectory() as folder:
            Image.new('RGB', (80, 40), 'white').save(Path(folder) / 'image.png')
            project = ProjImgTrans(folder)
            record = pack_mask(np.eye(11, dtype=np.uint8), 4, 5)
            block = TextBlock([4, 5, 20, 22], _bounding_rect=[4, 5, 16, 17], text=['雨'], translation='雨', erase_mask=record)
            project.pages['image.png'] = [block, TextBlock([21, 5, 37, 22], erase_mask=[])]
            project.save()
            loaded = ProjImgTrans(folder)
            self.assertEqual([b.erase_mask for b in loaded.pages['image.png']], [record, []])
            loaded.pages['image.png'] = [loaded.pages['image.png'][0]]
            with patch('ballontranslator.utils.proj_imgtrans.write_jpg_metadata') as write:
                loaded.dump_doc()
            meta = json.loads(write.call_args.kwargs['metadata'])
            self.assertNotIn('erase_mask', meta)
            self.assertEqual(loaded.pages['image.png'][0].erase_mask, record)

    def test_broken_records_warn_on_load_reject_on_save(self):
        payload = pack_mask(np.ones((1, 1), np.uint8))[-1]
        oversized = base64.b64encode(zlib.compress(b'X' * 8192)).decode()
        for bad in ('', {}, [1], [1, -1, 0, 1, 1, payload], [1, 0, 0, 1, 1, '...'],
                    [1, 1, 1, True, 1, payload], [2, 0, 0, 1, 1, payload],
                    [1, 0, 0, 1, 1, oversized], [1, 0, 0, 1, 1, payload + payload],
                    [1, 10, 20, 50000, 50000, payload]):
            with self.subTest(data=bad), patch.object(mm.LOGGER, 'warning') as warn:
                block = TextBlock(text=['雨'], erase_mask=bad)
                warn.assert_called_once()
                self.assertEqual(block.erase_mask, [])
                self.assertEqual(block.get_text(), '雨')
                block.erase_mask = bad
                with self.assertRaises(ValueError):
                    block.to_dict()

    def test_connected_stroke_majority_and_nearest_detached_dot(self):
        left = TextBlock([5, 10, 24, 25])
        right = TextBlock([32, 9, 55, 24])
        mask = np.zeros((40, 80), np.uint8)
        mask[13:16, 7:35] = 255
        mask[4:7, 29:31] = 255
        mask[23:28, 46:50] = 100
        mask[0:2, 0:2] = 180
        a, b = page_masks(mask, [left, right])
        first, second = expanded(a), expanded(b)
        self.assertTrue(first[13:16, 7:35].all())
        self.assertTrue(first[0:2, 0:2].all())
        self.assertTrue(second[4:7, 29:31].all())
        self.assertTrue(second[23:28, 46:50].all())
        np.testing.assert_array_equal(first + second, mask > 0)
        self.assertEqual(page_masks(mask, [right, left]), [b, a])

    def test_separate_lettering_joined_by_dilated_mask_keeps_both_owners(self):
        a = TextBlock([6, 0, 45, 24], lines=[[[16, 2], [35, 2], [35, 17], [16, 17]]])
        b = TextBlock([8, 11, 36, 40], lines=[[[10, 21], [32, 21], [32, 38], [10, 38]]])
        mask = np.zeros((40, 80), np.uint8)
        mask[2:19, 14:37] = mask[19:39, 9:34] = 255
        mask[0, 29] = 255
        first, second = page_masks(mask, [a, b])
        left, right = expanded(first), expanded(second)
        np.testing.assert_array_equal(left + right, mask > 0)
        self.assertTrue(left[0, 29])
        self.assertTrue(left[2:17, 16:35].all())
        self.assertTrue(right[21:38, 10:32].all())
        self.assertTrue(left[18, 20] and right[19, 20])
        self.assertEqual(page_masks(mask, [b, a]), [second, first])

    def test_overlapping_original_lines_leave_joined_ink_with_one_owner(self):
        a = TextBlock([8, 8, 32, 42], lines=[[[10, 10], [30, 10], [30, 40], [10, 40]]])
        b = TextBlock([26, 8, 54, 42], lines=[[[27, 10], [52, 10], [52, 40], [27, 40]]])
        mask = np.zeros((60, 80), np.uint8)
        mask[10:40, 10:52] = 255
        self.assertEqual(page_masks(mask, [a, b]), [[], pack_mask(mask)])

    def test_touching_corner_and_tied_area_are_deterministic(self):
        a, b = TextBlock([0, 0, 10, 10]), TextBlock([10, 0, 20, 10])
        mask = np.zeros((40, 80), np.uint8)
        mask[4, 9] = mask[5, 10] = 255
        self.assertEqual(page_masks(mask, [a, b]), [pack_mask(mask), []])
        self.assertEqual(page_masks(mask * 0, [a, b]), [[], []])

    def test_repeated_repairs_and_region_merge_union_original_coordinates(self):
        a = pack_mask(np.eye(3, dtype=np.uint8), 2, 5)
        b = pack_mask(np.ones((4, 1), np.uint8), 41, 3)
        shapes = [TextBlock([2, 5, 5, 8], erase_mask=a).to_dict(),
                  TextBlock([41, 3, 42, 7], erase_mask=b).to_dict()]
        with patch.object(merger, 'can_merge_shapes', return_value=True):
            merged, count = merger.perform_merge(shapes, 'vertical', {})
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(expanded(merged[0]['erase_mask']), expanded(a) | expanded(b))
        self.assertEqual(union_masks((a, b, a, [], None)), merged[0]['erase_mask'])
        self.assertIsNone(union_masks([None, None]))
        self.assertEqual(union_masks([None, []]), [])


class ReplacementErasureTests(unittest.TestCase):
    """Exercise actual box and brush edits, then repair from the original image."""
    @classmethod
    def setUpClass(cls):
        fixture.CanvasSaveStateTests.setUpClass()

    def setUp(self):
        self.enterContext(patch.object(fixture.SceneTextManager, 'app_clipborad', Mock()))
        self.enterContext(patch.multiple(base.pcfg.module, filter_mask_by_bboxes=True, check_need_inpaint=False))
        t = self.t = fixture.CanvasSaveStateTests()
        self.addCleanup(t.doCleanups)
        t.setUp()
        self.addCleanup(t.tearDown)
        self.p = t.project
        self.p.mask_array.fill(0)
        self.p.mask_array[34:56, 40:70] = 255
        self.p.img_array[self.p.mask_array != 0] = 0
        self.p.save_inpainted = Mock()
        self.source = pack_mask(self.p.mask_array)
        engine = base.InpainterBase()
        engine.all_model_loaded = lambda: True
        engine.memory_safe_inpaint = lambda image, *args: np.full_like(image, 255)
        self.host = SimpleNamespace(inpainter=engine, imgtrans_proj=self.p, isStopRequested=lambda: False)

    def repair(self, expected):
        self.t._save_page()
        blocks = self.p.pages[self.p.current_img]
        self.p.save_inpainted.reset_mock()
        self.assertTrue(mm.ImgtransThread._repair_page(
            self.host, self.p.current_img, self.p.img_array, self.p.mask_array, blocks, None))
        self.assertEqual([b.erase_mask for b in blocks], expected)
        self.assertTrue((self.p.save_inpainted.call_args.args[1] == 255).all())

    def delete_original(self):
        self.t.canvas.clearSelection()
        self.t.item.setSelected(True)
        self.t.manager.onDeleteBlkItems(0)

    def test_copy_delete_paste_before_first_repair(self):
        self.t.manager.onCopyBlkItems()
        self.delete_original()
        self.t.manager.onPasteBlkItems(fixture.QPointF(150, 60))
        self.assertEqual(self.t.manager.textblk_item_list[-1].blk.erase_mask, [])
        self.repair([self.source])

    def test_paste_before_deleting_repaired_original(self):
        self.repair([self.source])
        self.t.manager.onCopyBlkItems()
        self.t.manager.onPasteBlkItems(fixture.QPointF(150, 60))
        self.assertEqual(self.t.manager.textblk_item_list[-1].blk.erase_mask, [])
        self.delete_original()
        self.repair([self.source])

    def test_repair_with_both_frames_then_delete_repaired_original(self):
        self.repair([self.source])
        self.t.canvas.clearSelection()
        self.t.manager.onEndCreateTextBlock(fixture.QRectF(0, 0, 306, 126))
        self.t.manager.textblk_item_list[-1].setPlainText('什么')
        self.repair([self.source, []])
        self.delete_original()
        self.repair([self.source])

    def test_pasted_frame_and_brush_in_missed_balloon(self):
        self.repair([self.source])
        self.t.manager.onCopyBlkItems()
        self.t.manager.onPasteBlkItems(fixture.QPointF(250, 140))
        self.p.img_array[153:176, 360:380] = 0
        brush = np.full((23, 20), 255, np.uint8)
        self.t.canvas.push_draw_command(fixture.InpaintUndoCommand(
            self.t.canvas, np.full((23, 20, 3), 255, np.uint8), brush, [360, 153, 380, 176]))
        self.repair([self.source, pack_mask(brush, 360, 153)])


class PageErasureTests(unittest.TestCase):
    def setUp(self):
        self.a = TextBlock([9, 10, 24, 26])
        self.b = TextBlock([26, 10, 42, 26])
        self.blocks = [self.a, self.b]
        self.image = np.zeros((40, 80, 3), np.uint8)
        self.mask = np.zeros(self.image.shape[:2], np.uint8)
        self.mask[12:18, 8:21] = self.mask[12:18, 26:40] = 255
        self.engine = base.InpainterBase()
        self.engine.all_model_loaded = lambda: True
        self.engine.memory_safe_inpaint = lambda image, *args, **kwargs: np.full_like(image, 85)
        self.project = SimpleNamespace(pages={'test': self.blocks}, load_identity=object(), save_inpainted=Mock())
        self.host = SimpleNamespace(inpainter=self.engine, imgtrans_proj=self.project,
                                    isStopRequested=lambda: False)
        self.enterContext(patch.multiple(base.pcfg.module, filter_mask_by_bboxes=False, check_need_inpaint=False))

    def paint(self, protected=None):
        return mm.ImgtransThread._repair_page(self.host, 'test', self.image, self.mask, self.blocks, protected)

    def test_stationary_page_repeats_exact_model_calls_and_pixels(self):
        calls = []
        def paint(image, mask):
            calls.append((image.tobytes(), mask.tobytes()))
            return np.full_like(image, 50 + len(calls))
        self.engine.memory_safe_inpaint = paint
        self.assertTrue(self.paint())
        original = self.project.save_inpainted.call_args.args[1].copy()
        records = [b.erase_mask for b in self.blocks]
        first, calls = calls, []
        self.assertTrue(self.paint())
        self.assertTrue(first)
        self.assertEqual(calls, first)
        self.assertEqual(records, [b.erase_mask for b in self.blocks])
        np.testing.assert_array_equal(original, self.project.save_inpainted.call_args.args[1])

    def test_moved_bubble_reuses_original_model_windows_and_order(self):
        self.a.bubble_shape = BubbleShape.rectangle((8.85, 10.1, 14.7, 15.5))
        calls = []

        def paint(image, mask, *args):
            calls.append((image.shape, image.tobytes(), mask.tobytes()))
            return np.full_like(image, 64 + len(calls))

        self.engine.memory_safe_inpaint = paint
        self.assertTrue(self.paint())
        output = self.project.save_inpainted.call_args.args[1].copy()
        first, calls = calls, []
        self.a.xyxy = [54, 10, 69, 26]
        self.a._bounding_rect = [54, 10, 15, 16]
        self.a.angle = 30
        self.assertTrue(self.paint())
        self.assertEqual(calls, first)
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1], output)
        self.assertEqual(self.a.xyxy, [54, 10, 69, 26])
        self.assertEqual(self.a._bounding_rect, [54, 10, 15, 16])
        self.assertEqual(self.a.angle, 30)

    def test_retry_replaces_the_whole_split_result_and_leaves_unmasked_paste(self):
        self.blocks.pop()
        self.mask[:, 25:] = 0
        self.a.erase_mask = pack_mask(self.mask)
        self.a.xyxy = [15, 10, 30, 26]
        self.a._bounding_rect = [15, 10, 15, 16]
        self.image.fill(203)
        self.mask[14:16, 17:19] = 0
        protected = np.zeros_like(self.mask, bool)
        protected[16:18, 18:21] = True
        self.mask[protected] = 0
        calls = []

        def model(image, mask, *args):
            # Model copies a conspicuous false stroke when it sees half a word.
            calls.append((image.copy(), mask.copy()))
            return np.full_like(image, 7 if not args else 191)

        self.engine.memory_safe_inpaint = model
        with patch.object(base.pcfg.module, 'filter_mask_by_bboxes', True):
            self.assertTrue(self.paint(protected))
        self.assertEqual(len(calls), 2)
        self.assertGreater(np.count_nonzero(calls[0][1]), 0)
        self.assertLess(np.count_nonzero(calls[0][1]), np.count_nonzero(calls[1][1]))
        self.assertTrue((calls[1][0] == 203).all())
        expected = self.image.copy()
        expected[self.mask != 0] = 191
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1], expected)
        self.assertEqual(int(expanded(self.a.erase_mask).sum()), 6 * 13 - int(protected.sum()))

    def test_two_partial_retries_correct_their_shared_pixels_only_once(self):
        self.mask.fill(0)
        self.mask[12:18, 8:39] = 255
        self.a.erase_mask = pack_mask(self.mask[:, :24])
        self.b.erase_mask = pack_mask(self.mask[:, 20:], 20, 0)
        records = [b.erase_mask for b in self.blocks]
        for block, x in zip(self.blocks, (17, 21)):
            block.xyxy = [x, 10, x + 8, 26]
            block._bounding_rect = [x, 10, 8, 16]
        retries = []

        def model(image, mask, *args):
            if not args:
                return np.full_like(image, 3)
            retries.append(mask.copy())
            return np.full_like(image, 70 + len(retries))

        self.engine.memory_safe_inpaint = model
        with patch.object(base.pcfg.module, 'filter_mask_by_bboxes', True):
            self.assertTrue(self.paint())
        expected = self.image.copy()
        expected[12:18, 8:24] = 71
        expected[12:18, 24:39] = 72
        self.assertEqual(len(retries), 2)
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1], expected)
        self.assertEqual([b.erase_mask for b in self.blocks], records)

    def test_rotation_reuses_upright_bubble_panel_and_overlay_crops(self):
        self.mask[:, 25:] = 0
        calls = []

        def model(image, mask, *args):
            calls.append((image.shape, mask.tobytes()))
            return np.full_like(image, 61)

        self.engine.memory_safe_inpaint = model
        for layout in ('bubble', 'panel', 'overlay'):
            for angle in (8, 33):
                with self.subTest(layout=layout, angle=angle):
                    item = TextBlock([8, 10, 24, 26], _bounding_rect=[8, 10, 16, 16],
                                     src_is_vertical=True, label='text')
                    item.set_lines_by_xywh([8, 10, 16, 16])
                    if layout == 'bubble':
                        item.bubble_shape = BubbleShape.rectangle((8, 10, 16, 16))
                    elif layout == 'panel':
                        item.plain_text_panel = True
                    else:
                        item.overlay_columns = [[8, 10, 21, 26]]
                    self.blocks[:] = [item]
                    calls.clear()
                    self.assertTrue(self.paint())
                    first = list(calls)
                    self.assertTrue(first)
                    record = item.erase_mask
                    item.angle = angle
                    item.sync_xyxy_from_bounding_rect()
                    before = item.to_dict(deep_copy=True)
                    calls.clear()
                    self.assertTrue(self.paint())
                    self.assertEqual(calls, first)
                    self.assertEqual(item.erase_mask, record)
                    self.assertEqual(item.to_dict(), before)

    def test_moved_overlay_can_already_have_source_columns(self):
        self.mask[:, 25:] = 0
        self.blocks.pop()
        self.a.label, self.a.src_is_vertical = 'text', True
        self.a.set_lines_by_xywh([9, 10, 15, 16])
        self.a.overlay_columns = [[8, 10, 21, 26]]
        self.assertTrue(self.paint())
        self.a.xyxy = [14, 10, 29, 26]
        self.a._bounding_rect = [14, 10, 15, 16]
        with patch.object(mm, 'repair_recorded_strokes', wraps=base.repair_recorded_strokes) as retry:
            self.assertTrue(self.paint())
        retry.assert_not_called()
        self.assertEqual(self.a.overlay_columns, [[8, 10, 21, 26]])
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1][:, :, 0] > 0, self.mask > 0)

    def test_genuine_detector_angle_survives_user_rotation_and_move(self):
        for bubble in (False, True):
            item = TextBlock([95, 73, 205, 253], src_is_vertical=True, det_model='koharu',
                             angle=-5.5, vec=[17, 179])
            item.set_lines_by_xywh([95, 73, 110, 180], angle=5.5)
            if bubble:
                item.bubble_shape = BubbleShape.rectangle((72, 63, 165, 210))
                item._bounding_rect = [72, 63, 165, 210]
            else:
                item._bounding_rect = item.bounding_rect()
            item.sync_xyxy_from_bounding_rect()
            original = (list(item.xyxy), list(item._bounding_rect), item.angle)
            roi = np.s_[81:246, 97:202]
            with self.subTest(bubble=bubble):
                self.assertIs(mm._repair_source(item, roi, (400, 400)), item)
                item._bounding_rect[0] += 40
                item.angle = 33
                item.sync_xyxy_from_bounding_rect()
                source = mm._repair_source(item, roi, (400, 400))
                self.assertIsNotNone(source)
                self.assertEqual((source.xyxy, source._bounding_rect, source.angle), original)
                self.assertEqual(item.angle, 33)

    def test_page_edge_bubble_keeps_clipped_window_when_translated(self):
        block = TextBlock([63, 4, 82, 32], _bounding_rect=[63, 4, 19, 28],
                          bubble_shape=BubbleShape.rectangle((63, 4, 19, 28)))
        block.set_lines_by_xywh([65, 8, 11, 21])
        roi = np.s_[8:29, 65:76]
        expected = base.repair_window(block, block.xyxy, 80, 40, 1.7)
        block._bounding_rect[0] -= 6
        block.sync_xyxy_from_bounding_rect()
        source = mm._repair_source(block, roi, (40, 80))
        self.assertIsNotNone(source)
        self.assertEqual(base.repair_window(source, source.xyxy, 80, 40, 1.7), expected)
        self.assertEqual(block.xyxy, [57, 4, 76, 32])

    def test_full_coverage_after_move_still_preserves_original_model_context(self):
        self.a.bubble_shape = BubbleShape.rectangle((3, 4, 32, 24))
        self.a.xyxy = [6, 4, 38, 28]
        self.a._bounding_rect = [6, 4, 32, 24]
        crop = mm._repair_source(self.a, np.s_[12:18, 8:21], self.mask.shape)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.xyxy, [3, 4, 35, 28])
        self.assertEqual(self.a.xyxy, [6, 4, 38, 28])

    def test_integer_line_rounding_does_not_change_the_unmoved_angle(self):
        block = TextBlock([9, 8, 28, 37], angle=3.5, det_model='koharu',
                          src_is_vertical=True, vec=[-1, 25],
                          lines=[[[13, 9], [23, 9], [22, 34], [12, 34]]])
        self.assertEqual(mm._detected_angle(block), 3.5)

    def test_original_slant_is_not_a_manual_rotation(self):
        # A narrow tilted line can have an exactly horizontal short edge.
        block = TextBlock([8, 10, 31, 180], angle=3,
                          lines=[[[18, 10], [28, 10], [19, 179], [9, 179]]])
        roi = np.s_[11:176, 10:28]
        self.assertIs(mm._repair_source(block, roi, (200, 60)), block)
        block.angle = 33
        self.assertIsNone(mm._repair_source(block, roi, (200, 60)))
        self.assertEqual(block.angle, 33)

    def test_partially_moved_bubble_uses_original_window_without_straightening_other_text(self):
        self.a.bubble_shape = BubbleShape.rectangle((9, 10, 15, 16))
        self.assertTrue(self.paint())
        roi = np.s_[12:18, 8:21]
        self.a.xyxy = [14, 10, 29, 26]
        self.a._bounding_rect = [14, 10, 15, 16]
        with patch.object(self.engine, 'inpaint', wraps=self.engine.inpaint) as run:
            self.assertTrue(self.paint())
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[2][0].xyxy, [9, 10, 24, 26])
        self.assertEqual(self.a.xyxy, [14, 10, 29, 26])
        self.a.angle = 5
        self.assertIs(mm._repair_source(self.a, roi, self.mask.shape), self.a)

    def test_repair_sees_whole_glyph_but_never_overwrites_local_paste(self):
        self.blocks.pop()
        self.mask[:, 25:] = 0
        self.a.lines = [[[9, 10], [24, 10], [24, 26], [9, 26]]]
        # InpainterBase consumes its working mask after each crop. Snapshot
        # the model input at call time, before it becomes an empty view.
        inputs = []

        def paint(image, mask):
            inputs.append(mask.copy())
            return np.full_like(image, 77)

        self.engine.memory_safe_inpaint = paint
        self.assertTrue(self.paint())
        self.assertTrue(inputs[0].any())
        original_record = self.a.erase_mask.copy()
        self.a.adjust_pos(45, 0)
        self.mask[12:15, 12:16] = 0
        self.image[12:15, 12:16] = 143
        expected_mask = self.mask.copy()
        output = self.image.copy()
        output[expected_mask > 0] = 77
        for operation in (1, 2):
            self.assertTrue(self.paint())
            self.assertEqual(len(inputs), operation + 1)
            np.testing.assert_array_equal(inputs[operation], inputs[0])
            np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1], output)
            np.testing.assert_array_equal(self.mask, expected_mask)
            self.assertEqual(self.a.erase_mask, original_record)

    def test_moved_caption_uses_source_columns_without_mutating_the_frame(self):
        self.blocks.pop()
        self.a.label, self.a.src_is_vertical = 'text', True
        self.a.lines = [[[9, 10], [24, 10], [24, 26], [9, 26]]]
        self.a.overlay_columns = [[8, 10, 21, 26]]
        self.a.overlay_marks = [[22, 12, 23, 14]]
        self.mask[:, 25:] = 0
        self.mask[12:14, 22] = 255
        self.assertTrue(self.paint())
        original = self.project.save_inpainted.call_args.args[1].copy()
        self.a.adjust_pos(45, 0)
        with patch.object(mm, 'repair_recorded_strokes', wraps=base.repair_recorded_strokes) as fallback:
            self.assertTrue(self.paint())
        fallback.assert_not_called()
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1], original)
        self.assertEqual(self.a.overlay_columns, [[53, 10, 66, 26]])
        self.assertEqual(self.a.overlay_marks, [[67, 12, 68, 14]])

    def test_unreliable_geometry_uses_only_the_record_as_context(self):
        self.blocks.pop()
        self.mask[:, 25:] = 0
        self.a.erase_mask = pack_mask(self.mask)
        self.a.bubble_shape = BubbleShape.rectangle((9, 10, 15, 16))
        self.a.adjust_pos(45, 0)  # both the path and the frame moved
        self.mask[12:14, 12:17] = 0
        self.mask[12:14, 58:61] = 255
        self.engine.memory_safe_inpaint = Mock(side_effect=lambda image, mask, *args: np.full_like(image, 77))
        self.assertTrue(self.paint())
        self.assertEqual(self.engine.memory_safe_inpaint.call_count, 1)
        self.assertEqual(np.count_nonzero(self.engine.memory_safe_inpaint.call_args.args[1]), 6 * 13)
        expected = self.mask.copy()
        expected[:, 25:] = 0
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1][:, :, 0] > 0, expected > 0)

    def test_repair_moved_source_only_not_destination_or_restored_strokes(self):
        self.assertTrue(self.paint())
        self.a.adjust_pos(45, 0)
        self.a.angle = 38
        self.a._bounding_rect = [54, 10, 15, 16]
        self.mask[12:18, 57:64] = 255
        self.mask[12:15, 9:14] = 0
        expected = self.mask.copy()
        expected[:, 50:] = 0
        first = expanded(self.a.erase_mask)
        second = self.b.erase_mask
        with patch.object(base.pcfg.module, 'filter_mask_by_bboxes', True):
            self.b._bounding_rect = [26, 10, 16, 16]
            for count in range(2):
                self.assertTrue(self.paint())
                actual = self.project.save_inpainted.call_args.args[1]
                np.testing.assert_array_equal(actual[:, :, 0] != 0, expected != 0)
                self.assertEqual(self.a.xyxy, [54, 10, 69, 26])
                self.assertEqual(self.a.angle, 38)
                np.testing.assert_array_equal(expanded(self.a.erase_mask), first)
                self.assertEqual(self.b.erase_mask, second)

    def test_shared_previous_owners_remain_shared_after_repair(self):
        self.a.erase_mask = self.b.erase_mask = pack_mask(self.mask)
        self.a.adjust_pos(50, 0)
        self.b.adjust_pos(30, 0)
        self.engine.memory_safe_inpaint = lambda image, mask, *args: image + 1
        self.assertTrue(self.paint())
        # A shared stroke is repaired once. Each box still protects it.
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1][:, :, 0], self.mask != 0)
        self.assertEqual([b.erase_mask for b in self.blocks], [pack_mask(self.mask)] * 2)

    def test_restore_at_source_does_not_authorize_a_copy_or_moved_neighbour(self):
        self.paint()
        a, b = self.a.erase_mask, self.b.erase_mask
        self.a.adjust_pos(17, 0)
        self.blocks.append(TextBlock([56, 10, 65, 18], erase_mask=[]))
        self.mask[12:16, 58:63] = 255
        self.assertTrue(self.paint())
        copied = pack_mask(np.ones((4, 5), np.uint8), 58, 12)
        self.assertEqual([block.erase_mask for block in self.blocks], [a, b, copied])
        np.testing.assert_array_equal(sum(expanded(block.erase_mask) for block in self.blocks), self.mask != 0)
        actual = self.project.save_inpainted.call_args.args[1]
        np.testing.assert_array_equal(actual[:, :, 0] > 0, self.mask != 0)

    def test_copy_covering_neighbours_claims_only_unowned_unprotected_strokes(self):
        self.assertTrue(self.paint())
        a, b = self.a.erase_mask, self.b.erase_mask
        self.blocks += [TextBlock([0, 6, 54, 28], erase_mask=[]), TextBlock([56, 6, 72, 28])]
        self.mask[13:15, 11:15] = 0  # Local restoration within the first recorded glyph.
        self.mask[12:18, 46:52] = 255
        protected = np.zeros_like(self.mask, bool)
        protected[:, 50:52] = True
        self.assertTrue(self.paint(protected))
        free = pack_mask(np.ones((6, 4), np.uint8), 46, 12)
        self.assertEqual([block.erase_mask for block in self.blocks], [a, b, free, []])
        actual = self.project.save_inpainted.call_args.args[1]
        np.testing.assert_array_equal(actual[:, :, 0] > 0, (self.mask != 0) & ~protected)

    def test_page_with_records_outside_image_rejects_before_writing(self):
        self.a.erase_mask = pack_mask(np.eye(8, dtype=np.uint8), 79, 12)
        with self.assertRaises(ValueError):
            self.paint()
        self.project.save_inpainted.assert_not_called()

    def test_moved_overlay_uses_original_columns_and_tiled_model(self):
        self.a.label, self.a.src_is_vertical = 'text', True
        self.a.overlay_columns = [[8, 2, 12, 36]]
        self.blocks.pop()
        self.mask.fill(0)
        self.mask[2:36, 8:12] = 255
        self.a.erase_mask = pack_mask(self.mask)
        self.a.adjust_pos(48, 0)
        self.engine.name = 'lama_large_512px'
        self.engine.inpaint_size = 16
        self.engine.memory_safe_inpaint = Mock(side_effect=lambda image, *args: np.full_like(image, 64))
        with patch.multiple(base.pcfg.module, filter_mask_by_bboxes=True, check_need_inpaint=True), \
                patch.object(base, '_uniform_balloon_fill') as fill:
            self.assertTrue(self.paint())
        fill.assert_not_called()
        self.assertGreater(self.engine.memory_safe_inpaint.call_count, 1)
        for call in self.engine.memory_safe_inpaint.call_args_list:
            self.assertEqual(call.args[0].shape[0], 16)
        actual = self.project.save_inpainted.call_args.args[1]
        np.testing.assert_array_equal(actual[:, :, 0] == 64, self.mask != 0)
        self.assertEqual(self.a.erase_mask, pack_mask(self.mask))

    def test_panel_and_overlay_replay_honour_current_protection(self):
        self.a.erase_mask = pack_mask(self.mask)
        self.a.label, self.a.src_is_vertical = 'text', True
        self.a.overlay_columns = [[8, 12, 21, 18]]
        self.a.adjust_pos(46, 0)
        self.b.keep_original = True
        protected = np.zeros_like(self.mask, dtype=bool)
        protected[:, 18:] = True
        self.assertTrue(self.paint(protected))
        actual = self.project.save_inpainted.call_args.args[1]
        expected = (self.mask != 0) & ~protected
        np.testing.assert_array_equal(actual[:, :, 0] > 0, expected)
        np.testing.assert_array_equal(expanded(self.a.erase_mask), expected)
        self.assertIsNone(self.b.erase_mask)

    def test_page_fills_use_final_mask_and_keep_original(self):
        self.b.keep_original = True
        self.b.erase_mask = pack_mask(self.mask)
        protected = np.zeros_like(self.mask, dtype=bool)
        protected[:, 20:] = True
        def fill(image, mask):
            local = mask.copy()
            local[:np.nonzero(mask)[0].min() + 2] = 0
            return local, np.array([123] * 3)
        with patch.object(base.pcfg.module, 'check_need_inpaint', True), \
                patch.object(base, '_uniform_balloon_fill', side_effect=fill):
            self.paint(protected)
        saved = self.project.save_inpainted.call_args.args[1]
        np.testing.assert_array_equal(expanded(self.a.erase_mask), saved[:, :, 0] > 0)
        self.assertTrue(self.a.erase_mask)
        self.assertLess(expanded(self.a.erase_mask).sum(), np.count_nonzero(self.mask[:, :20]))
        self.assertIsNone(self.b.erase_mask)
        self.assertFalse(saved[protected].any())

    def test_fully_restored_frame_does_not_adopt_unrelated_new_ink(self):
        self.blocks.pop()
        self.mask[:, 25:] = 0
        self.assertTrue(self.paint())
        self.assertTrue(self.a.erase_mask)
        self.mask.fill(0)
        self.mask[21:24, 10:14] = 255
        self.assertTrue(self.paint())
        self.assertEqual(self.a.erase_mask, [])
        np.testing.assert_array_equal(self.project.save_inpainted.call_args.args[1], self.image)

    def test_enlarged_repair_window_does_not_own_neighbour(self):
        self.paint()
        self.assertEqual(self.a.erase_mask[:5], [1, 8, 12, 13, 6])
        self.assertEqual(self.b.erase_mask[:5], [1, 26, 12, 14, 6])
        np.testing.assert_array_equal(expanded(self.a.erase_mask) + expanded(self.b.erase_mask), self.mask > 0)
        self.mask.fill(0)
        self.paint()
        self.assertEqual([b.erase_mask for b in self.blocks], [[], []])

    def test_full_image_mode_clips_to_filtered_pixels(self):
        self.engine.inpaint_by_block = False
        filtered = self.mask.copy()
        filtered[12:15, :] = 0
        with patch.object(base.pcfg.module, 'filter_mask_by_bboxes', True), \
                patch.object(base, 'filter_mask_by_bboxes', return_value=filtered):
            self.paint()
        np.testing.assert_array_equal(expanded(self.a.erase_mask) + expanded(self.b.erase_mask), filtered > 0)

    def test_failed_write_cancel_or_superseded_page_does_not_publish(self):
        initial = self.a.erase_mask = pack_mask(np.eye(3, dtype=np.uint8))
        def fail(*args):
            self.assertEqual(self.a.erase_mask, initial)
            raise PermissionError('locked')
        self.project.save_inpainted.side_effect = fail
        with self.assertRaises(PermissionError):
            self.paint()
        self.assertEqual(self.a.erase_mask, initial)
        self.host.isStopRequested = lambda: True
        self.paint()
        self.project.save_inpainted.assert_called_once()
        self.host.isStopRequested = lambda: False
        self.project.save_inpainted.side_effect = lambda *_: self.blocks.reverse()
        self.assertFalse(self.paint())
        self.assertEqual(self.a.erase_mask, initial)
        self.assertIsNone(self.b.erase_mask)
        self.project.save_inpainted.side_effect = lambda *_: self.project.pages.update(test=[])
        self.assertFalse(self.paint())
        self.assertEqual(self.a.erase_mask, initial)
        self.assertIsNone(self.b.erase_mask)

    def assert_repair_aborted(self, mask):
        translator = mm.TranslateThread()
        translator.translator = None
        thread = mm.ImgtransThread(SimpleNamespace(), SimpleNamespace(), translator,
                                   SimpleNamespace(inpainter=self.engine))
        project = self.project
        project.pages['second'] = [TextBlock([35, 3, 42, 12])]
        project.read_img = Mock(return_value=self.image)
        project.load_mask_by_imgname = Mock(return_value=mask)
        project.update_page_progress = Mock()
        thread.imgtrans_proj = project
        thread.process_idx_to_page_idx = {}
        completed = []
        thread.update_inpaint_progress.connect(completed.append)
        with patch.multiple(mm.cfg_module, enable_detect=False, enable_ocr=False,
                            enable_translate=False, enable_inpaint=True), \
                patch.object(mm, '_create_page_error_dialog') as report:
            thread._imgtrans_pipeline()
        self.assertTrue(thread.isStopRequested())
        project.read_img.assert_called_once_with('test')
        project.update_page_progress.assert_not_called()
        self.assertEqual(thread.inpaint_counter, 0)
        self.assertEqual(completed, [])
        return report

    def test_superseded_page_does_not_claim_completion_or_export_the_next(self):
        def replace_list(image, mask):
            self.project.pages['test'] = self.blocks.copy()
            return image

        self.engine.memory_safe_inpaint = replace_list
        self.assert_repair_aborted(self.mask)
        self.project.save_inpainted.assert_not_called()

    def test_model_or_write_error_aborts_the_page_and_stops_before_the_next(self):
        for target, method, error in (
            (self.engine, 'memory_safe_inpaint', RuntimeError('model failed')),
            (self.project, 'save_inpainted', PermissionError('file locked')),
        ):
            with self.subTest(method=method), patch.object(target, method, side_effect=error):
                report = self.assert_repair_aborted(self.mask)
                report.assert_called_once()
                self.assertIs(report.call_args.args[0], error)
                self.assertIsNone(self.a.erase_mask)
                self.assertIsNone(self.b.erase_mask)

    def test_missing_page_mask_does_not_complete_or_drop_record(self):
        initial = self.a.erase_mask = pack_mask(self.mask)
        self.assert_repair_aborted(None).assert_called_once()
        self.project.save_inpainted.assert_not_called()
        self.assertEqual(self.a.erase_mask, initial)

    def test_moving_a_title_away_from_a_kept_margin_keeps_all_title_strokes(self):
        translator = mm.TranslateThread()
        translator.translator = None
        thread = mm.ImgtransThread(SimpleNamespace(), SimpleNamespace(), translator,
                                   SimpleNamespace(inpainter=self.engine))
        self.b.keep_original = True
        self.mask[12:16, 20:28] = 255
        self.mask[:, 26:] = 0
        self.a.erase_mask = pack_mask(self.mask)
        expected = self.mask.copy()
        self.a.adjust_pos(45, 0)
        self.a._bounding_rect = [54, 10, 15, 16]
        self.project.read_img = Mock(return_value=self.image)
        self.project.load_mask_by_imgname = Mock(return_value=self.mask)
        self.project.update_page_progress = Mock()
        self.project.save_mask = Mock()
        self.project.directory = 'example'
        thread.imgtrans_proj = self.project
        thread.process_idx_to_page_idx = {}
        with patch.multiple(mm.cfg_module, enable_detect=False, enable_ocr=False,
                            enable_translate=False, enable_inpaint=True):
            thread._imgtrans_pipeline()
        self.assertFalse(thread.isStopRequested())
        actual = self.project.save_inpainted.call_args.args[1]
        np.testing.assert_array_equal(actual[:, :, 0] > 0, expected != 0)
        self.assertEqual(self.a.erase_mask, pack_mask(expected))
        self.assertEqual(thread.inpaint_counter, 1)
