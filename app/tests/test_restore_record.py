"""Exercise the page through actual edit, delete and drawing history commands."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from qtpy.QtCore import QRectF

import tests.test_canvas_save_state as fixture
from ballontranslator.ui.drawing_commands import CommandSequence, InpaintUndoCommand, RunBlkTransCommand
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.erase_mask import pack_mask
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class RestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture.CanvasSaveStateTests.setUpClass()

    def setUp(self):
        self.t = t = fixture.CanvasSaveStateTests()
        self.addCleanup(t.doCleanups)
        t.setUp()
        self.addCleanup(t.tearDown)
        self.enterContext(patch.object(pcfg, 'intermediate_imgsave_ext', '.png'))
        self.p, self.c, self.item = t.project, t.canvas, t.item
        self.notice = t.manager._format_notice = Mock()
        self.ink = np.zeros((200, 400), bool)
        self.ink[30:46, 32:42] = True
        self.ink[43:47, 16:19] = True  # a detached accent, with a gap
        self.mark(self.item, self.ink)

    def mark(self, item, ink):
        item.blk.erase_mask = pack_mask(ink)
        self.p.mask_array[ink] = 127
        self.p.inpainted_array[ink] = 42

    def other(self, ink, rect=(300, 40, 90, 100)):
        x, y, w, h = rect
        block = TextBlock([x, y, x+w, y+h], _bounding_rect=list(rect),
                          text=['neighbour'], translation='next')
        item = self.t.manager.addTextBlock(block)
        self.mark(item, ink)
        return item

    def delete(self, *items, mode=1):
        self.c.clearSelection()
        for item in items or [self.item]:
            item.setSelected(True)
        self.t.manager.onDeleteBlkItems(mode)
        self.t.app.processEvents()

    def brush(self, value, rect=(36, 40, 49, 52), level=213):
        x, y, r, b = rect
        self.c.push_draw_command(InpaintUndoCommand(
            self.c, np.full((b-y, r-x, 3), value, np.uint8),
            np.full((b-y, r-x), level, np.uint8), rect))

    def expect(self, image, mask, count):
        np.testing.assert_array_equal(self.p.inpainted_array, image)
        np.testing.assert_array_equal(self.p.mask_array, mask)
        self.assertEqual(len(self.t.manager.textblk_item_list), count)

    def save_and_read(self):
        self.p.save_inpainted('01.png', self.p.inpainted_array)
        self.p.save_mask('01.png', self.p.mask_array)
        self.t._save_page()
        loaded = ProjImgTrans(self.t.directory.name)
        loaded.set_current_img('01.png')
        np.testing.assert_array_equal(loaded.inpainted_array, self.p.inpainted_array)
        np.testing.assert_array_equal(loaded.mask_array, self.p.mask_array)
        return loaded.pages['01.png']

    def test_moved_resized_rotated_keeps_unrelated_pixels_and_exact_mask(self):
        self.item.setRect(QRectF(315, 122, 70, 60), update_blk_rect=True)
        self.item.setRotation(45)
        self.p.mask_array[125:175, 330:360] = 90
        self.p.inpainted_array[125:175, 330:360] = 9
        self.p.mask_array[41, 22] = 50
        self.p.inpainted_array[41, 22] = 15
        image, mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        record = self.item.blk.erase_mask
        self.delete()
        target, alpha = image.copy(), mask.copy()
        target[self.ink] = 255
        alpha[self.ink] = 0
        self.expect(target, alpha, 0)
        self.assertEqual(self.save_and_read(), [])
        self.c.undo()
        self.expect(image, mask, 1)
        self.assertEqual(self.save_and_read()[0].erase_mask, record)
        self.c.redo()
        self.expect(target, alpha, 0)

    def test_shared_with_two_owners_keeps_entire_background_and_reports_survivors(self):
        self.other(self.ink)
        self.other(self.ink)
        image, mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        self.delete()
        self.expect(image, mask, 2)
        self.notice.assert_called()
        self.assertIn('第 1、2 框', self.notice.call_args.args[0])
        self.assertIn('共用', self.notice.call_args.args[0])
        self.c.undo()
        self.expect(image, mask, 3)
        self.c.redo()
        self.expect(image, mask, 2)
        self.assertEqual(len(self.save_and_read()), 2)

    def test_partial_shared_area_and_multiple_selection(self):
        right = np.zeros_like(self.ink)
        right[25:48, 39:65] = True
        other = self.other(right)
        before, old_mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        self.delete()
        image, mask = before.copy(), old_mask.copy()
        image[self.ink & ~right] = 255
        mask[self.ink & ~right] = 0
        self.expect(image, mask, 1)
        self.notice.assert_called()
        self.assertIn('第 1 框', self.notice.call_args.args[0])
        self.c.undo()
        self.expect(before, old_mask, 2)
        self.delete(other, self.item)
        self.expect(self.p.img_array, np.zeros_like(mask), 0)
        self.c.undo()
        self.expect(before, old_mask, 2)
        self.assertEqual(other.blk.erase_mask, pack_mask(right))

    def test_local_restore_stays_outside_later_delete(self):
        self.p.inpainted_array[30:33, 32:35] = 99
        self.p.mask_array[30:33, 32:35] = 0
        self.delete()
        expected = self.p.img_array.copy()
        expected[30:33, 32:35] = 99
        self.expect(expected, np.zeros_like(self.p.mask_array), 0)
        self.c.undo()
        self.assertEqual(self.item.blk.erase_mask, pack_mask(self.ink))

    def test_surviving_translation_covers_restored_text_but_does_not_own_it(self):
        other = self.other(np.zeros_like(self.ink), (0, 0, 100, 100))
        self.delete()
        self.expect(self.p.img_array, np.zeros_like(self.p.mask_array), 1)
        self.assertIs(self.t.manager.textblk_item_list[0], other)
        self.notice.assert_called()
        self.assertIn('第 1 框的译文', self.notice.call_args.args[0])

    def test_undo_restores_the_stacking_order_of_overlapping_translations(self):
        second = self.other(np.zeros_like(self.ink), (0, 0, 145, 96))
        third = self.other(np.zeros_like(self.ink), (4, 2, 160, 100))
        third.stackBefore(second)
        items = [self.item, second, third]

        def order():
            return [i for i in self.c.items() if i in items]

        previous = order()
        self.assertEqual(previous, [second, third, self.item])
        self.delete(self.item, third)
        self.assertEqual(order(), [second])
        self.c.undo()
        self.assertEqual(order(), previous)
        self.c.redo()
        self.c.undo()
        self.assertEqual(order(), previous)

    def test_empty_hand_selection_restores_unowned_region_only(self):
        self.p.inpainted_array[22:26, 30:34] = 8
        self.p.mask_array[22:26, 30:34] = 65
        self.t.manager.onEndCreateTextBlock(QRectF(10, 10, 80, 70))
        empty = self.t.manager.textblk_item_list[-1]
        self.delete(empty)
        self.assertTrue((self.p.inpainted_array[22:26, 30:34] == 255).all())
        self.assertTrue((self.p.inpainted_array[self.ink] == 42).all())
        self.assertTrue((self.p.mask_array[self.ink] == 127).all())
        self.c.undo()
        self.assertTrue((self.p.mask_array[22:26, 30:34] == 65).all())

    def test_copy_or_keep_original_cannot_claim_fallback_area(self):
        image, mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        for record, keep in (([], False), (None, True)):
            self.item.blk.erase_mask = record
            self.item.blk.keep_original = keep
            self.delete()
            self.expect(image, mask, 0)
            self.c.undo()
        self.item.blk.keep_original = None
        self.delete()
        self.expect(self.p.img_array, np.zeros_like(mask), 0)
        self.c.undo()
        self.expect(image, mask, 1)

    def test_invalid_or_missing_data_aborts_before_removing_any_frame(self):
        other = self.other(self.ink)
        for bad in ([1], pack_mask(np.ones((4, 4)), 399, 55)):
            other.blk.erase_mask = bad
            self.delete(self.item, other)
            self.assertEqual(len(self.t.manager.textblk_item_list), 2)
            self.assertEqual(self.c.text_undo_stack.count(), 0)
            self.notice.assert_called()
            self.assertIn('保留原框', self.notice.call_args.args[0])
        other.blk.erase_mask = pack_mask(self.ink)
        self.p.mask_array.fill(0)
        self.delete(other)
        self.assertEqual(len(self.t.manager.textblk_item_list), 2)
        self.p.mask_array = None
        self.delete(other)
        self.assertEqual(len(self.t.manager.textblk_item_list), 2)
        self.assertEqual(self.c.text_undo_stack.count(), 0)

    def test_brush_undo_behind_restoration_updates_only_the_underlying_image(self):
        before, mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        self.brush(80)
        self.delete()
        self.c.draw_undo_stack.undo()
        self.expect(self.p.img_array, np.zeros_like(mask), 0)
        self.save_and_read()
        self.c.undo()
        self.expect(before, mask, 1)
        self.c.redo()
        self.c.draw_undo_stack.redo()
        self.assertTrue((self.p.inpainted_array[self.ink] == 255).all())
        self.assertTrue((self.p.mask_array[self.ink] == 0).all())
        self.assertEqual(self.p.mask_array[50, 45], 213)
        self.c.undo()
        before[40:52, 36:49] = 80
        mask[40:52, 36:49] = 213
        self.expect(before, mask, 1)
        self.assertEqual(self.save_and_read()[0].erase_mask, pack_mask(self.ink))

    def test_undo_brush_below_a_restored_frame(self):
        before, mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        self.brush(80, (30, 50, 45, 62))
        self.delete()
        self.c.draw_undo_stack.undo()
        self.expect(self.p.img_array, np.zeros_like(mask), 0)
        self.c.undo()
        self.expect(before, mask, 1)

    def test_newer_brush_survives_undo_of_restoration_and_then_reveals_earlier_brush(self):
        self.brush(68)
        self.delete()
        self.brush(109)
        self.c.undo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 109)
        self.c.draw_undo_stack.undo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 68)
        self.c.draw_undo_stack.undo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 42)
        self.c.draw_undo_stack.redo()
        self.c.redo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 255)
        self.c.draw_undo_stack.redo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 109)

    def test_undo_local_paste_cannot_cut_a_hole_in_later_restoration(self):
        before, old_mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        self.brush(255, (36, 40, 49, 52), 0)
        self.delete()
        self.c.draw_undo_stack.undo()
        self.expect(self.p.img_array, np.zeros_like(old_mask), 0)
        self.c.undo()
        self.expect(before, old_mask, 1)
        self.c.redo()
        self.c.draw_undo_stack.redo()
        self.c.undo()
        before[40:52, 36:49] = 255
        old_mask[40:52, 36:49] = 0
        self.expect(before, old_mask, 1)

    def test_undo_full_paste_cannot_restore_erased_image_after_frame_is_gone(self):
        self.brush(255, (0, 10, 63, 63), 0)
        self.delete()
        self.c.draw_undo_stack.undo()
        self.expect(self.p.img_array, np.zeros_like(self.p.mask_array), 0)
        self.c.undo()
        self.assertTrue((self.p.inpainted_array[self.ink] == 42).all())
        self.assertTrue((self.p.mask_array[self.ink] == 127).all())

    def test_undo_paste_keeps_shared_ink_erased_for_surviving_translation(self):
        self.other(self.ink)
        before, mask = self.p.inpainted_array.copy(), self.p.mask_array.copy()
        self.brush(255, (0, 10, 63, 63), 0)
        self.delete()
        self.c.draw_undo_stack.undo()
        self.expect(before, mask, 1)

    def test_clearing_only_text_history_keeps_restoration_above_older_brush(self):
        self.brush(68)
        self.delete()
        self.c.clear_text_stack()
        self.c.draw_undo_stack.undo()
        self.expect(self.p.img_array, np.zeros_like(self.p.mask_array), 0)

    def test_older_drawing_undo_does_not_overwrite_later_nested_repair(self):
        self.brush(68)
        # The preview includes both newly repaired strokes and untouched brush pixels.
        preview = self.p.inpainted_array[40:46, 36:41].copy()
        mask = self.p.mask_array[40:46, 36:41].copy()
        preview[:3] = 70
        mask[:3] = 255
        self.item.blk.region_inpaint_dict = dict(
            inpaint_rect=[36, 40, 41, 46], inpainted=preview, mask=mask)
        repair = RunBlkTransCommand(self.c, [self.item], self.t.manager.pairwidget_list, 3)
        self.c.push_text_command(CommandSequence((CommandSequence((repair,)),)))
        self.c.draw_undo_stack.undo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 70)
        self.assertEqual(self.p.inpainted_array[44, 38, 0], 42)
        self.assertEqual(self.p.mask_array[44, 38], 127)
        self.c.undo()
        self.assertEqual(self.p.inpainted_array[41, 38, 0], 42)
        self.assertEqual(self.p.mask_array[41, 38], 127)
