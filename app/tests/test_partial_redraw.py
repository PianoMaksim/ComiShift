"""Partial hand redraws through the selected-box worker and real Qt undo commands."""
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np

import tests.test_selected_run as selected
from qtpy.QtCore import QPointF
from ballontranslator.ui import module_manager as mm
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.utils.erase_mask import pack_mask
from ballontranslator.utils.textblock import TextBlock


class PartialRedrawTests(selected.DrawnCase):
    def setUp(self) -> None:
        super().setUp()
        self.p = self.t.project
        self.p.mask_array.fill(0)
        self.mask.fill(0)
        for y in (24, 52, 80, 108):
            self.mask[y:y + 18, 319:361] = 255
        self.p.img_array[:] = 255
        self.p.img_array[self.mask > 0] = 0
        self.p.inpainted_array[:] = self.p.img_array

    def old(self, rect=(310, 20, 370, 80), *, translated=True):
        l, t, r, b = rect
        block = TextBlock(list(rect), _bounding_rect=[l, t, r - l, b - t],
                          text=['古い'] if translated else [], translation='旧译' if translated else '')
        self.p.pages[self.p.current_img].append(block)
        return self.t.manager.addTextBlock(block)

    def apply(self, *items):
        before = self.case._state()
        run, _ = self.case._dispatch(list(items))
        self.assertTrue(run.successful)
        self.assertEqual(before, self.case._state())
        MainWindow.on_blktrans_finished(self.t.host, run)
        return run

    def test_nearby_kept_symbol_does_not_protect_the_whole_bubble_on_redraw(self):
        self.old((310, 80, 370, 140))
        mark = self.old((332, 152, 353, 184), translated=False)
        mark.blk.keep_original = True
        mark.blk.text = ['OK!']
        mark.blk._bounding_rect = [310, 88, 60, 105]
        self.apply(self.case._draw())
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        self.assertTrue(mark.blk.keep_original)

    def test_unrecorded_wrong_box_does_not_cut_off_half_a_line(self) -> None:
        peer = self.old()
        box = self.case._box(peer)
        item = self.case._draw()
        before = self.case._state()
        self.apply(item)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 42))
        self.assertEqual(self.case._box(peer), box)
        self.assertIsNone(peer.blk.erase_mask)
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        self.t.canvas.undo()
        self.assertEqual(self.case._state()[:4], before[:4])
        self.assertIsNone(item.blk.erase_mask)
        self.t.canvas.redo()
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_empty_box_and_copy_cannot_own_a_stroke(self) -> None:
        self.old((310, 20, 340, 140), translated=False)
        self.old((340, 20, 370, 140)).blk.erase_mask = []
        self.apply(self.case._draw())
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_panel_does_not_clip_ink_before_checking_old_box(self) -> None:
        self.old((340, 20, 370, 140))
        self.source.plain_text_panel = True
        self.mask[18:25, 330:352] = 255
        self.apply(self.case._draw(309, 15, 62, 130))
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_overlay_keeps_target_dots_and_excludes_neighbour_dots(self) -> None:
        self.source.overlay_columns = [self.source.xyxy[:]]
        self.source.overlay_marks = [[371, 30, 375, 36]]
        self.mask[30:36, 371:375] = 255
        self.old()
        other = self.old((375, 20, 398, 140))
        other.blk.overlay_marks = [[364, 50, 368, 56]]
        expected = self.mask.copy()
        self.mask[50:56, 364:368] = 255
        self.apply(self.case._draw(308, 17, 69, 125))
        np.testing.assert_array_equal(self.p.mask_array, expected)

    def test_past_erase_and_brush_survive_while_unfinished_ink_is_removed(self) -> None:
        peer = self.old()
        already = self.p.mask_array
        already[24:42, 319:361] = 255
        record = peer.blk.erase_mask = pack_mask(already)
        already[80:83, 323:327] = 255
        self.p.inpainted_array[already > 0] = 87
        prior = already.copy()
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(np.all(self.p.inpainted_array[prior > 0] == 87))
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        expected = self.mask.copy()
        expected[80:83, 323:327] = 0  # A brush stroke has no owner to share.
        self.assertEqual(item.blk.erase_mask, pack_mask(expected))
        self.assertEqual(peer.blk.erase_mask, record)

    def test_moved_owner_does_not_surrender_original_pixels(self) -> None:
        peer = self.old((310, 80, 370, 140))
        self.p.mask_array[24:42, 319:361] = 255
        record = peer.blk.erase_mask = pack_mask(self.p.mask_array)
        self.p.inpainted_array[self.p.mask_array > 0] = 81
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 319:361] == 81))
        self.assertEqual(peer.blk.erase_mask, record)
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def copy_and_delete_owner(self, *, restore=False):
        old = self.old((310, 20, 370, 140))
        self.p.mask_array[:] = self.mask
        self.p.inpainted_array[self.mask > 0] = 85
        old.blk.erase_mask = pack_mask(self.mask)
        self.t.canvas.clearSelection()
        old.setSelected(True)
        with patch.object(type(self.t.manager), 'app_clipborad', Mock()):
            self.t.manager.onCopyBlkItems()
        self.t.manager.onDeleteBlkItems(1 if restore else 0)
        self.assertNotIn(old, self.t.manager.textblk_item_list)
        return QPointF(340, 80)

    def test_paste_cannot_move_ownership_across_pages_or_projects(self) -> None:
        pos = self.copy_and_delete_owner()
        # Keep coordinates and mask identical. Change only the page, then
        # only the project identity, as for two chapters both named 01.png.
        for key, value in [('current_img', '02.png'), ('_load_identity', object())]:
            with self.subTest(key=key), patch.object(self.p, key, value):
                self.t.manager.onPasteBlkItems(pos)
                pasted = self.t.manager.textblk_item_list[-1].blk
                self.t.canvas.undo()
                self.assertEqual(pasted.erase_mask, [])
                self.assertIsNone(pasted.kept_mask)
        self.t.manager.onPasteBlkItems(pos)
        self.assertEqual(self.t.manager.textblk_item_list[-1].blk.erase_mask, pack_mask(self.mask))

    def test_pasting_after_delete_and_restore_cannot_reclaim_ink(self) -> None:
        pos = self.copy_and_delete_owner(restore=True)
        self.assertFalse(self.p.mask_array.any())
        np.testing.assert_array_equal(self.p.inpainted_array, self.p.img_array)
        self.t.manager.onPasteBlkItems(pos)
        pasted = self.t.manager.textblk_item_list[-1].blk
        self.assertEqual(pasted.erase_mask, [])
        self.assertIsNone(pasted.kept_mask)

    def test_paste_can_reclaim_only_the_unrestored_strokes(self) -> None:
        pos = self.copy_and_delete_owner()
        self.p.mask_array[52:70] = 0
        self.p.inpainted_array[52:70] = self.p.img_array[52:70]
        remaining = pack_mask(self.p.mask_array)
        self.t.manager.onPasteBlkItems(pos)
        self.assertEqual(self.t.manager.textblk_item_list[-1].blk.erase_mask, remaining)

    def test_undo_typing_after_explicit_repair_does_not_resume_keep_original(self) -> None:
        mark = self.case._small_kept_mark()
        edit = self.t.manager.pairwidget_list[mark.idx].e_trans
        edit.setFocus()
        self.t.app.processEvents()
        edit.textCursor().insertText('手改')
        self.t.app.processEvents()
        self.t.manager.updateTextBlkList()
        self.assertIs(mark.blk.keep_original, False)
        self.assertEqual(mark.blk.translation, '手改')
        run, _ = self.case._dispatch([mark], mode=3)
        self.assertTrue(run.successful)
        MainWindow.on_blktrans_finished(self.t.host, run)
        erased = mark.blk.erase_mask
        self.assertTrue(erased)
        # Undo the document edit only, leaving the explicit repair in place.
        mark.document().undo()
        self.t.manager.updateTextBlkList()
        self.assertEqual(mark.blk.translation, '')
        self.assertEqual(mark.blk.erase_mask, erased)
        self.assertIs(mark.blk.keep_original, False)

    def test_partial_restore_with_fixed_record_can_be_repaired(self) -> None:
        self.old().blk.erase_mask = pack_mask(self.mask)
        self.p.mask_array[80:126] = self.mask[80:126]
        self.p.inpainted_array[self.p.mask_array > 0] = 88
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 319:361] == 42))
        self.assertTrue(np.all(self.p.inpainted_array[80:98, 319:361] == 88))
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))

    def test_already_erased_target_shares_record_without_repainting(self) -> None:
        self.old().blk.erase_mask = pack_mask(self.mask)
        self.p.mask_array[:] = self.mask
        self.p.inpainted_array[self.mask > 0] = 85
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(item.toPlainText())
        self.assertNotIn('paint', self.case.calls)
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 85))
        self.t.canvas.undo()
        self.assertIsNone(item.blk.erase_mask)
        self.t.canvas.redo()
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 85))

    def test_styled_drawn_box_can_repair_but_keeps_manual_layout_policy(self) -> None:
        self.old()
        item = self.case._draw()
        item.fontformat.italic = True
        run = self.apply(item)
        self.assertIn(item.idx, run.styled_drawn)
        self.assertNotIn(item.idx, run.layout_sources)
        self.assertTrue(item.fontformat.italic)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_short_saved_column_is_not_an_independent_caption(self) -> None:
        self.source.overlay_columns = [self.source.xyxy[:]]
        peer = self.old()
        peer.blk.overlay_columns = [list(peer.blk.xyxy)]
        self.apply(self.case._draw())
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_keep_original_is_not_released_when_body_is_redrawn(self) -> None:
        detector, kept, mask = self.case._thin_original()
        body = TextBlock([320, 24, 330, 136], label='text', det_model='koharu', src_is_vertical=True)
        body.set_lines_by_xywh([320, 24, 10, 112])
        detector.detect.return_value[1].append(body)
        self.old((320, 24, 330, 80))
        mask[60:75, 322:329] = 255
        self.p.img_array[60:75, 322:329] = 0
        self.p.inpainted_array[:] = self.p.img_array
        run = self.apply(self.case._draw(320, 20, 39, 120))
        self.assertFalse(run.replacements)
        self.assertTrue(kept.blk.keep_original)
        self.assertTrue(np.all(self.p.inpainted_array[60:75, 322:329] == 42))
        self.assertFalse(self.p.inpainted_array[50:65, 340:350].any())

    def test_unaffected_ruby_survives_target_filtering(self) -> None:
        self.old()
        self.source.set_lines_by_xywh([318, 20, 44, 120])
        self.mask[93:97, 364:367] = 255
        self.apply(self.case._draw())
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_empty_margin_contact_is_not_an_ambiguous_target(self) -> None:
        self.old((310, 20, 318, 140))
        run = self.apply(self.case._draw())
        self.assertFalse(run.redraw_peers)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_contact_with_outside_balloon_cannot_propagate_through_dilation(self) -> None:
        from ballontranslator.utils.bubble_shape import BubbleShape

        self.source.bubble_shape = BubbleShape.rectangle((316, 20, 48, 120))
        self.source.bubble_layout = True
        self.old()
        self.mask[31:35, 310:320] = 255
        self.apply(self.case._draw())
        self.assertFalse(self.p.mask_array[31:35, 310:316].any())
        self.assertTrue(np.all(self.p.mask_array[31:35, 317:361] == 255))

    def test_two_hand_boxes_cannot_claim_same_ink(self) -> None:
        # Direct duplicates have no conflicting old frame to catch them later.
        first = self.case._draw()
        second = self.case._draw(308, 18, 62, 124)
        self.assert_conflict([first, second], first.idx, second.idx)

    def assert_conflict(self, items, old: int, new: int) -> None:
        before = self.case._state()
        run, _ = self.case._dispatch(items)
        self.assertFalse(run.successful)
        self.assertNotIn('paint', self.case.calls)
        self.assertNotIn('translate', self.case.calls)
        self.assertIsNone(run.history)
        mm.create_error_dialog.assert_called_once()
        error = str(mm.create_error_dialog.call_args.args[0])
        self.assertIn(f'第 {old + 1} 框', error)
        self.assertIn(f'第 {new + 1} 框', error)
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertEqual(before, self.case._state())

    def test_shared_punctuation_overhang_is_limited_to_connected_ink_inside_hand(self) -> None:
        peer = self.old((340, 20, 390, 140))
        # The old detection extends past the tighter second detection. A
        # separate dot below, and the last pixels beyond the hand, stay old.
        self.mask[24:42, 360:382] = 255
        self.mask[56:60, 373:376] = 255
        self.p.img_array[self.mask > 0] = 0
        self.p.mask_array[:, 340:] = self.mask[:, 340:]
        self.p.inpainted_array[self.p.mask_array > 0] = 77
        peer.blk.erase_mask = pack_mask(self.p.mask_array)
        item = self.case._draw(310, 20, 67, 120)
        self.apply(item)
        expected = self.mask.copy()
        expected[:, 377:] = 0
        expected[56:60, 373:376] = 0
        self.assertEqual(item.blk.erase_mask, pack_mask(expected))
        self.t.canvas.clearSelection()
        peer.setSelected(True)
        self.t.manager.onDeleteBlkItems(1)
        np.testing.assert_array_equal(self.p.mask_array, expected)
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 370:377] == 42))

    def test_partial_repaint_excludes_a_manual_gap_even_inside_one_letter(self) -> None:
        peer = self.old()
        # The unregistered brush connects an otherwise clean left component
        # to a right component cut in two by the first repair.
        self.p.mask_array[24:42, 319:346] = 255
        self.p.mask_array[24:42, 333:336] = 0
        peer.blk.erase_mask = pack_mask(self.p.mask_array)
        self.p.inpainted_array[self.p.mask_array > 0] = 77
        self.p.mask_array[24:42, 333:336] = 255
        self.p.inpainted_array[24:42, 333:336] = 96
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 319:333] == 77))
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 333:336] == 96))
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 336:361] == 42))
        expected = self.mask.copy()
        expected[24:42, 333:336] = 0
        self.assertEqual(item.blk.erase_mask, pack_mask(expected))

    def test_unrelated_record_outside_its_frame_is_not_shared_or_repainted(self) -> None:
        peer = self.old()
        other = self.old((375, 20, 399, 140))
        protected = np.zeros_like(self.mask)
        protected[24:42, 329:338] = 255
        other.blk.erase_mask = pack_mask(protected)
        self.p.mask_array[24:42, 319:340] = 255
        peer.blk.erase_mask = pack_mask(self.p.mask_array)
        self.p.inpainted_array[self.p.mask_array > 0] = 77
        item = self.case._draw()
        self.apply(item)
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask & ~protected))
        self.assertTrue(np.all(self.p.inpainted_array[protected > 0] == 77))

    def test_shared_ink_may_cross_empty_editor_padding_of_a_kept_item(self) -> None:
        peer = self.old()
        kept = self.old((375, 20, 399, 140), translated=False)
        kept.blk.keep_original = True
        kept.blk._bounding_rect = [355, 18, 44, 122]
        self.p.mask_array[:80] = self.mask[:80]
        peer.blk.erase_mask = pack_mask(self.p.mask_array)
        self.p.inpainted_array[self.p.mask_array > 0] = 77
        item = self.case._draw()
        self.apply(item)
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 355:361] == 77))
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_shared_ink_does_not_cross_the_visible_frame_of_a_kept_item(self) -> None:
        peer = self.old()
        kept = self.old((375, 20, 399, 140), translated=False)
        kept.blk.keep_original = True
        kept.blk._bounding_rect = [355, 18, 44, 122]
        # Here the same strip actually contains preserved lettering. Its
        # recorded pixels must remain protected even after the frame moves.
        kept.blk.kept_mask = pack_mask(self.mask[:, 355:], 355)
        self.p.mask_array[:80] = self.mask[:80]
        peer.blk.erase_mask = pack_mask(self.p.mask_array)
        self.p.inpainted_array[self.p.mask_array > 0] = 77
        item = self.case._draw()
        self.apply(item)
        expected = self.mask.copy()
        expected[:, 355:] = 0
        self.assertEqual(item.blk.erase_mask, pack_mask(expected))
        self.assertTrue(np.all(self.p.inpainted_array[24:42, 355:361] == 77))
        self.assertFalse(self.p.mask_array[80:, 355:].any())

    def test_wide_redraw_does_not_steal_another_covered_sentence(self) -> None:
        # Two independent detections in the hand selection. A translated
        # neighbour cannot usurp the unclaimed sentence.
        other = TextBlock([302, 24, 310, 136], label='text')
        other.set_lines_by_xywh([302, 24, 8, 112])
        self.detector.detect.return_value[1].append(other)
        peer = self.old((302, 24, 310, 136))
        peer.blk.lines = other.lines
        self.mask[30:110, 303:308] = 255
        self.p.img_array[30:110, 303:308] = 0
        self.p.inpainted_array[:] = self.p.img_array
        item = self.case._draw(301, 2, 78, 156)
        run = self.apply(item)
        self.assertIs(run.redraw_sources[item.idx][0], self.source)
        self.assertFalse(self.p.mask_array[:, :310].any())
        np.testing.assert_array_equal(self.p.mask_array[:, 310:], self.mask[:, 310:])

    def test_miss_with_two_claimed_sentences_cannot_silently_overlay(self) -> None:
        other = TextBlock([302, 24, 310, 136], label='text')
        other.set_lines_by_xywh([302, 24, 8, 112])
        self.detector.detect.return_value[1].append(other)
        peer = self.old((302, 24, 310, 136))
        peer.blk.lines = other.lines
        blocker = self.old((310, 20, 349, 140))
        blocker.blk.lines = self.source.lines
        self._miss_detection()
        self.detector.detect.side_effect = [(self.mask, [self.source, other]), (np.zeros_like(self.mask), [])]
        item = self.case._draw(301, 2, 78, 156)
        self.assert_conflict([item], blocker.idx, item.idx)

    def _miss_detection(self) -> None:
        self.detector.detect.return_value = np.zeros_like(self.mask), []

    def _miss_beside_detected(self, top: int = 128, *, bottom: int = 193):
        # Only the sentence being redrawn is missing. Its neighbour has an
        # expanded editing frame and a separate, still recognisable source.
        self._miss_detection()
        nearby = TextBlock([310, 130, 370, bottom], label='text')
        nearby.set_lines_by_xywh([310, 130, 60, bottom - 130])
        peer = self.old((305, top, 375, bottom))
        peer.blk.lines = nearby.lines
        mask = np.zeros_like(self.mask)
        mask[133:137, 320:333] = 255
        peer.blk.erase_mask = pack_mask(mask)
        self.p.img_array[mask > 0] = 0
        self.p.mask_array[:] = mask
        self.p.inpainted_array[:] = self.p.img_array
        self.p.inpainted_array[mask > 0] = 81
        self.detector.detect.side_effect = [(mask, [nearby]), (np.zeros_like(mask), [])]
        return peer

    def test_missed_target_can_graze_a_recognised_neighbours_saved_ink(self) -> None:
        peer = self._miss_beside_detected()
        previous = self.case._box(peer)
        record = peer.blk.erase_mask
        item = self.case._draw()
        run = self.apply(item)
        self.assertIsNone(run.redraw_sources[item.idx][0])
        self.assertEqual(self.detector.detect.call_count, 2)
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 42))
        self.assertTrue(np.all(self.p.inpainted_array[133:137, 320:333] == 81))
        self.assertEqual(peer.blk.erase_mask, record)
        self.assertEqual(self.case._box(peer), previous)
        self.assertFalse(run.redraw_peers)

    def test_missed_target_ignores_rim_crossing_the_hand_boundary(self) -> None:
        self.p.img_array[128:132, 300:317] = 0
        self.p.img_array[129:153, 339:343] = 0
        self.p.img_array[128:132, 362:380] = 0
        self.p.img_array[130:140:2, 349:363] = 248
        self._miss_beside_detected()
        image, mask = self.p.inpainted_array[128:].copy(), self.p.mask_array[128:].copy()
        self.apply(self.case._draw())
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 42))
        np.testing.assert_array_equal(self.p.inpainted_array[128:], image)
        np.testing.assert_array_equal(self.p.mask_array[128:], mask)

    def test_missed_target_hidden_by_neighbour_stops_before_translation(self) -> None:
        # Just the bottom row of the final stroke lies under the other box.
        peer = self._miss_beside_detected(top=125)
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)
        message = str(mm.create_error_dialog.call_args.args[0])
        self.assertIn(f'把第 {peer.idx + 1} 框靠近原字的一边往回拉', message)
        self.assertIn(f'再选第 {item.idx + 1} 框重试', message)
        self.assertIn('整个气泡，请先缩到原字周围', message)
        self.assertIn('若邻框挡字', message)
        self.assertNotIn('调整新框', message)

    def test_detected_inside_hand_cannot_pass_as_neighbour_on_a_miss(self) -> None:
        # The only available detection is inside an oversized selection, so
        # the unmatched selection could be another attempt at the same word.
        peer = self._miss_beside_detected(bottom=155)
        item = self.case._draw(310, 20, 60, 145)
        self.assert_conflict([item], peer.idx, item.idx)

    def test_missed_target_still_checks_an_unknown_peer_next_to_a_known_one(self) -> None:
        self._miss_beside_detected()
        wrong = self.old((311, 18, 356, 51), translated=False)
        item = self.case._draw()
        self.assert_conflict([item], wrong.idx, item.idx)

    def test_missed_target_does_not_treat_the_rim_as_ink_after_subtracting_a_record(self) -> None:
        # The registered mark crosses a line leading out of the selection.
        # Masking the mark first would leave a detached segment at the top.
        self.p.img_array[129:144, 324:328] = 0
        self.p.img_array[129:131, 349:352] = 0  # isolated screen dots
        self._miss_beside_detected()
        plate = self.p.inpainted_array[128:].copy()
        self.apply(self.case._draw())
        np.testing.assert_array_equal(self.p.inpainted_array[128:], plate)

    def test_missed_target_on_dark_paper_keeps_small_interior_punctuation(self) -> None:
        self.p.img_array[:] = 18
        self.p.img_array[47:101, 320:326] = 190
        self.p.img_array[128:132, 320:323] = 190
        peer = self._miss_beside_detected()
        peer.blk.erase_mask = None
        self.p.img_array[133:137, 320:333] = 18
        self.p.inpainted_array[:] = self.p.img_array
        self.p.mask_array.fill(0)
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)
        self.assertIn(f'移开第 {peer.idx + 1} 框', str(mm.create_error_dialog.call_args.args[0]))

    def test_missed_target_does_not_exempt_a_different_old_line(self) -> None:
        peer = self._miss_beside_detected()
        peer.blk.set_lines_by_xywh([100, 100, 20, 80])
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)

    def test_missed_balloons_can_touch_on_compressed_paper(self) -> None:
        self._miss_detection()
        # Both detector passes miss. The first frame has its own sentence.
        self.p.img_array[28:125, 381:390] = 0
        self.p.img_array[20:140:2, 362:370] = 247
        self.p.inpainted_array[:] = self.p.img_array
        peer = self.old((362, 20, 397, 140))
        for pad in (3, 8):
            with self.subTest(pad=pad):
                item = self.case._draw(310, 20, 52 + pad, 120)
                self.apply(item)
                self.assertTrue(self.p.mask_array[40:85, 320:348].any())
                self.assertFalse(self.p.mask_array[:, 362:].any())
                self.assertEqual(peer.toPlainText(), '旧译')
                self.t.canvas.undo()
                self.t.canvas.undo()

    def test_missed_balloons_with_real_ink_in_narrow_strip_stop_safely(self) -> None:
        self._miss_detection()
        self.p.img_array[43:65, 365:367] = 40
        peer = self.old((362, 20, 397, 140))
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)
        self.assertNotIn('直接选中', str(mm.create_error_dialog.call_args.args[0]))

    def test_missed_ink_can_continue_beyond_the_overlap_but_must_touch_it(self) -> None:
        from ballontranslator.ui.selected_overlap import _has_detail

        old = self.old((310, 17, 370, 23))
        rect = (310, 20, 370, 140)
        run = selected.SelectionRun.capture(self.t.host, [self.case._draw()], 2)
        image = run.project.img_array
        # A neighbouring stroke starts on the next row outside the overlap.
        image[20, 330] = 10
        image[23:28, 337] = 10
        self.assertFalse(_has_detail(run, rect, old.blk))
        image[21:23, 337] = 10
        self.assertTrue(_has_detail(run, rect, old.blk))

    def test_wide_redraw_recovers_single_target_from_translated_partial_box(self) -> None:
        # An actual OCR+translate run without repair. The first drawing covers
        # 65% of the source and the second has 15% padding on every side.
        peer = self.case._draw(310, 20, 39, 120)
        first, _ = self.case._dispatch([peer], mode=1)
        self.assertTrue(first.successful)
        MainWindow.on_blktrans_finished(self.t.host, first)
        self.assertTrue(peer.toPlainText())
        self.assertFalse(self.p.mask_array.any())
        item = self.case._draw(301, 2, 78, 156)
        run = self.apply(item)
        self.assertIs(run.redraw_sources[item.idx][0], self.source)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))

    def test_wide_redraw_recovers_single_target_after_ocr_only(self) -> None:
        peer = self.old((310, 20, 349, 140), translated=False)
        peer.blk.text = ['原文']
        self.t.manager.pairwidget_list[peer.idx].e_source.setPlainText('原文')
        item = self.case._draw(301, 2, 78, 156)
        run = self.apply(item)
        self.assertIs(run.redraw_sources[item.idx][0], self.source)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_second_draw_repaints_cut_strokes_and_survives_removal_of_first(self) -> None:
        # Actually apply the first selection, including segmentation, repair
        # and fitting. The model leaves dark half-strokes on the cut side.
        peer = self.case._draw(310, 20, 30, 120)
        left = deepcopy(self.source)
        left.xyxy[2] = 340
        left.set_lines_by_xywh([310, 20, 30, 120])
        self.detector.detect.return_value = self.mask.copy(), [left]
        self.case.worker.inpaint_thread.inpainter.inpaint = lambda im, mask: np.full_like(im, 9)
        self.apply(peer)
        before = self.p.inpainted_array.copy()
        first = self.p.mask_array.copy()
        self.assertTrue(first[:, 319:340].any())
        self.assertFalse(first[:, 340:].any())
        self.assertEqual(peer.blk.erase_mask, pack_mask(first))
        self.detector.detect.return_value = self.mask, [self.source]
        self.case.worker._drawn_page = None
        self.case.worker.inpaint_thread.inpainter.inpaint = self.case._paint
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 42))
        self.assertEqual(peer.blk.erase_mask, pack_mask(first))
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        self.t.canvas.undo()
        np.testing.assert_array_equal(self.p.inpainted_array, before)
        np.testing.assert_array_equal(self.p.mask_array, first)
        self.assertIsNone(item.blk.erase_mask)
        self.t.canvas.redo()
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask))
        self.t.canvas.clearSelection()
        peer.setSelected(True)
        self.t.manager.onDeleteBlkItems(1)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        self.assertTrue(np.all(self.p.inpainted_array[self.mask > 0] == 42))

    def test_missing_mask_stops_with_actual_numbers_before_writing(self) -> None:
        self.case._manual_edit()
        peer = self.old()
        self.mask.fill(0)
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)

    def test_conflicting_detection_cannot_erase_an_independent_small_word(self) -> None:
        peer = self.old()
        small = TextBlock([320, 24, 328, 42], label='text', text=['字'])
        small.set_lines_by_xywh([320, 24, 8, 18])
        self.detector.detect.return_value[1].append(small)
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)

    def test_discard_on_cancel_and_error_preserves_old_record(self) -> None:
        peer = self.old()
        prior = self.p.mask_array
        prior[24:42, 319:361] = 255
        record = peer.blk.erase_mask = pack_mask(prior)
        item = self.case._draw()
        for problem in ('error', 'cancel'):
            with self.subTest(problem=problem):
                self.case.fault = (problem, 'paint')
                state = self.case._state()
                run, _ = self.case._dispatch([item])
                self.assertFalse(run.successful)
                MainWindow.on_blktrans_finished(self.t.host, run)
                self.assertEqual(state, self.case._state())
                self.assertEqual(peer.blk.erase_mask, record)
                self.assertIsNone(item.blk.erase_mask)

    def test_local_retry_records_only_its_own_ink(self) -> None:
        self.old()
        # Local retry crops 42 pixels to the left and stops at the page edge.
        body = deepcopy(self.source)
        body.xyxy = [42, 20, 102, 140]
        body.set_lines_by_xywh([42, 20, 60, 120])
        self.detector.detect.side_effect = [(np.zeros_like(self.mask), []),
                                            (self.mask[:182, 268:].copy(), [body])]
        self.apply(self.case._draw())
        self.assertEqual(self.detector.detect.call_count, 2)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_overlap_notice_refers_to_old_translation_after_fitting(self) -> None:
        peer = self.old()
        item = self.case._draw()
        self.apply(item)
        self.t.app.processEvents()
        self.t.manager._format_notice.assert_called_once()
        self.assertIn(f'第 {peer.idx + 1} 框', self.t.manager._format_notice.call_args.args[0])
        self.assertIn('重叠', self.t.manager._format_notice.call_args.args[0])

    def test_real_neighbour_expanded_to_balloon_keeps_the_original_exclusion(self) -> None:
        # A normal lower balloon has its own lettering but an expanded editor
        # reaching the last line above it. Only an unrelated top box may release.
        nearby = TextBlock([310, 146, 370, 193], label='text')
        nearby.set_lines_by_xywh([310, 146, 60, 47])
        self.detector.detect.return_value[1].append(nearby)
        self.old((302, 103, 380, 195)).blk.lines = nearby.lines
        self.old()
        expected = self.mask.copy()
        expected[103:] = 0
        self.apply(self.case._draw())
        np.testing.assert_array_equal(self.p.mask_array, expected)

    def test_neighbour_only_does_not_change_existing_balloon_processing(self) -> None:
        nearby = TextBlock([310, 146, 370, 193], label='text')
        nearby.set_lines_by_xywh([310, 146, 60, 47])
        self.detector.detect.return_value[1].append(nearby)
        self.old((302, 103, 380, 195)).blk.lines = nearby.lines
        run = self.apply(self.case._draw())
        self.assertFalse(run.redraw_peers)
        self.assertFalse(self.p.mask_array[103:].any())
        np.testing.assert_array_equal(self.p.mask_array[:103], self.mask[:103])

    def test_shared_ink_survives_deleting_either_owner_after_saving_and_paging(self) -> None:
        peer = self.old()
        self.p.mask_array[:80] = self.mask[:80]
        first = self.p.mask_array.copy()
        record = peer.blk.erase_mask = pack_mask(first)
        self.p.inpainted_array[first > 0] = 90
        item = self.case._draw()
        self.apply(item)
        second = pack_mask(self.mask)
        self.assertEqual(item.blk.erase_mask, second)
        self.assertTrue(self.t.host.saveCurrentPage(wait_for_write=True))
        for row in (1, 0):
            self.t.host.pageList.setCurrentRow(row)
            self.t.app.processEvents()
        old, new = self.t.manager.textblk_item_list[-2:]
        self.assertEqual(old.blk.erase_mask, record)
        self.assertEqual(new.blk.erase_mask, second)
        self.t.canvas.clearSelection()
        old.setSelected(True)
        before = self.p.inpainted_array.copy()
        self.t.manager.onDeleteBlkItems(1)
        np.testing.assert_array_equal(self.p.inpainted_array, before)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        self.t.canvas.undo()
        self.t.canvas.clearSelection()
        new.setSelected(True)
        self.t.manager.onDeleteBlkItems(1)
        np.testing.assert_array_equal(self.p.mask_array, first)
        self.assertTrue(np.all(self.p.inpainted_array[first > 0] == 90))
        self.t.canvas.undo()
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_legacy_clean_overlap_does_not_gain_geometric_restore_on_delete(self) -> None:
        self.old()
        self.p.mask_array[:] = self.mask
        self.p.inpainted_array[self.mask > 0] = 100
        item = self.case._draw()
        self.apply(item)
        self.assertEqual(item.blk.erase_mask, [])
        self.t.canvas.undo()
        self.assertIsNone(item.blk.erase_mask)
        self.t.canvas.redo()
        self.assertEqual(item.blk.erase_mask, [])
        self.t.canvas.clearSelection()
        item.setSelected(True)
        self.t.manager.onDeleteBlkItems(1)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_record_with_missing_page_mask_preserves_changed_pixels(self) -> None:
        peer = self.old()
        earlier = self.mask.copy()
        earlier[80:] = 0
        peer.blk.erase_mask = pack_mask(earlier)
        self.p.inpainted_array[earlier > 0] = 87
        item = self.case._draw()
        self.apply(item)
        self.assertTrue(np.all(self.p.inpainted_array[earlier > 0] == 87))
        self.assertEqual(item.blk.erase_mask, pack_mask(self.mask & ~earlier))
        self.assertEqual(self.p.mask_array[:80].sum(), 0)

    def test_ocr_and_translation_without_repair_do_not_acquire_ownership(self) -> None:
        self.old()
        item = self.case._draw()
        for mode in (0, 1):
            with self.subTest(mode=mode):
                run, _ = self.case._dispatch([item], mode=mode)
                self.assertTrue(run.successful)
                self.assertFalse(run.redraw_peers)
                self.assertFalse(run.redraw_sources)
                self.assertNotIn('paint', self.case.calls)

    def test_empty_ocr_preserves_conflicting_box_and_translation_history(self) -> None:
        self.old()
        self.case.empty = {0}
        item = self.case._draw()
        before = self.case._state()
        run, _ = self.case._dispatch([item])
        self.assertEqual(run.skipped, [item.idx])
        MainWindow.on_blktrans_finished(self.t.host, run)
        self.assertEqual(before, self.case._state())
        self.assertNotIn('translate', self.case.calls)

    def test_embedded_word_missed_by_current_detector_cannot_be_silently_erased(self) -> None:
        peer = self.old((322, 45, 346, 76))
        self.mask[52:70] = 0
        self.mask[53:68, 326:340] = 255
        item = self.case._draw()
        self.assert_conflict([item], peer.idx, item.idx)

    def test_two_local_retries_cannot_write_the_same_released_stroke(self) -> None:
        self.old()
        first = self.case._draw()
        second = self.case._draw()
        body = deepcopy(self.source)
        body.xyxy = [42, 20, 102, 140]
        body.set_lines_by_xywh([42, 20, 60, 120])
        crop = self.mask[:182, 268:].copy()
        self.detector.detect.side_effect = [(np.zeros_like(self.mask), []),
                                            (crop, [deepcopy(body)]), (crop, [deepcopy(body)])]
        self.assert_conflict([first, second], first.idx, second.idx)

    def test_non_overlapping_translation_does_not_warn_on_frame_contact(self) -> None:
        from ballontranslator.ui.selected_overlap import overlapping_translations

        peer = self.old()
        item = self.case._draw()
        self.apply(item)
        peer.setPlainText('旧')
        peer.setPos(item.pos().x() + item.boundingRect().width() - 12, item.pos().y() - 40)
        self.t.app.processEvents()
        self.assertTrue(peer.toPlainText() and item.toPlainText())
        self.assertTrue(item.sceneBoundingRect().intersects(peer.sceneBoundingRect()))
        self.assertFalse(overlapping_translations([(item, peer)]))

    def test_old_full_redraw_keeps_its_original_rule(self) -> None:
        self.old((310, 20, 370, 110), translated=False)
        run = self.apply(self.case._draw())
        self.assertFalse(run.redraw_peers)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_full_redraw_warns_when_old_translation_also_spans_the_bubble(self) -> None:
        peer = self.old((310, 20, 370, 140))
        item = self.case._draw(301, 2, 78, 156)
        before = self.case._box(peer)
        self.apply(item)
        self.t.app.processEvents()
        self.assertEqual(self.case._box(peer), before)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)
        self.t.manager._format_notice.assert_called_once()
        self.assertIn(f'第 {peer.idx + 1} 框', self.t.manager._format_notice.call_args.args[0])

    def test_partial_and_full_overlaps_are_both_reported_after_fitting(self) -> None:
        first = self.old((310, 20, 370, 140))
        second = self.old()
        item = self.case._draw()
        self.apply(item)
        self.t.app.processEvents()
        self.t.manager._format_notice.assert_called_once()
        notice = self.t.manager._format_notice.call_args.args[0]
        self.assertIn(f'第 {first.idx + 1}、{second.idx + 1} 框', notice)
        self.assertIn('重叠', notice)
        np.testing.assert_array_equal(self.p.mask_array, self.mask)

    def test_writing_the_result_does_not_modify_cached_source_mask(self) -> None:
        self.old()
        before = self.mask.copy()
        self.p.mask_array[24:42, 319:361] = 255
        self.p.inpainted_array[self.p.mask_array > 0] = 85
        item = self.case._draw()
        self.apply(item)
        np.testing.assert_array_equal(self.mask, before)
        self.t.canvas.undo()
        self.apply(item)
        self.detector.detect.assert_called_once()
        np.testing.assert_array_equal(self.mask, before)
