"""Page reload must replace both histories and keep missing masks distinct from empty ones."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import tests.test_canvas_save_state as fixture
from ballontranslator.ui import mainwindow, module_manager
from ballontranslator.ui.drawing_commands import InpaintUndoCommand
from ballontranslator.utils import io_utils, proj_imgtrans
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.erase_mask import pack_mask
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class PageMaskStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture.CanvasSaveStateTests.setUpClass()

    def setUp(self) -> None:
        self.t = t = fixture.CanvasSaveStateTests()
        self.addCleanup(t.doCleanups)
        t.setUp()
        self.addCleanup(t.tearDown)
        self.enterContext(patch.multiple(pcfg, intermediate_imgsave_ext='.png',
                                         imgsave_ext='.png', imgtrans_textblock=False))
        self.enterContext(patch.multiple(module_manager.cfg_module, enable_detect=False,
                                         enable_ocr=False, enable_translate=False, enable_inpaint=True))
        self.p, self.c, self.host = t.project, t.canvas, t.host
        self.writer = t._setup_render_pipeline()
        self.addCleanup(self.writer.wait, 10000)
        self.host._render_only = False
        self.host._render_global_format = t.panel.formatpanel.global_format
        self.host.module_manager.imgtrans_thread = module_manager.ImgtransThread(
            SimpleNamespace(), SimpleNamespace(), module_manager.TranslateThread(),
            SimpleNamespace(inpainter=None),
        )
        self.c.updateCanvas()
        self.ink = np.zeros_like(self.p.mask_array, dtype=bool)
        self.ink[20:40, 40:80] = True
        self.page = self.p.current_img

    def brush(self, x: int) -> None:
        self.c.push_draw_command(InpaintUndoCommand(
            self.c, np.full((20, 40, 3), 80, np.uint8), np.full((20, 40), 255, np.uint8),
            [x, 20, x + 40, 40]))

    def open_recorded_page(self, *, restored: bool = False) -> None:
        self.t.item.blk.erase_mask = pack_mask(self.ink)
        self.t._save_page()
        if restored:
            self.p.save_mask(self.page, self.p.mask_array)
        else:
            self.p.inpainted_array[self.ink] = 42
        self.p.save_inpainted(self.page, self.p.inpainted_array)
        self.p.set_current_img(self.page)
        self.c.updateCanvas()
        self.t.manager.updateSceneTextitems()

    def test_successful_current_page_reload_discards_old_brush_history(self) -> None:
        self.brush(40)
        self.assertTrue(self.host.saveCurrentPage(wait_for_write=True))
        self.assertTrue(self.c.draw_undo_stack.canUndo())
        replacement = self.p.inpainted_array.copy()
        replacement[self.ink] = 173
        self.p.save_inpainted(self.page, replacement)
        self.host.on_pagtrans_finished(0)
        self.assertTrue(self.writer.wait(10000))
        self.c.draw_undo_stack.undo()
        np.testing.assert_array_equal(self.p.inpainted_array, replacement)
        np.testing.assert_array_equal(self.p.mask_array, self.ink.astype(np.uint8) * 255)
        self.assertEqual(self.c.draw_undo_stack.count(), 0)

    def test_unreadable_mask_does_not_discard_a_brush_command(self) -> None:
        self.brush(40)
        path = Path(self.p.get_mask_path())
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'broken mask')
        with patch.object(proj_imgtrans, 'imread', partial(io_utils.imread, max_retry_limit=1)), \
                patch.object(io_utils, 'LOGGER'), patch.object(mainwindow, 'create_error_dialog') as report:
            self.host.on_pagtrans_finished(0)
        report.assert_called_once()
        self.assertTrue(self.c.draw_undo_stack.canUndo())
        self.c.draw_undo_stack.undo()
        np.testing.assert_array_equal(self.p.inpainted_array, self.p.img_array)
        self.assertFalse(self.p.mask_array.any())

    def assert_missing_mask_blocks_repair(self) -> ProjImgTrans:
        self.assertTrue(self.host.saveCurrentPage(wait_for_write=True))
        reopened = ProjImgTrans(self.t.directory.name)
        self.assertIsNone(reopened.load_mask_by_imgname(self.page))
        thread = self.host.module_manager.imgtrans_thread
        thread.imgtrans_proj = reopened
        thread.process_idx_to_page_idx = {}
        with patch.object(module_manager, '_create_page_error_dialog') as report, \
                patch.object(thread, '_repair_page') as repair:
            thread._imgtrans_pipeline()
        report.assert_called_once()
        repair.assert_not_called()
        return reopened

    def test_ocr_only_kept_ink_does_not_replace_a_lost_dialogue_mask(self) -> None:
        # Before the first repair only the symbol has a record. Saving the
        # empty placeholder would silently turn the dialogue into a no-op.
        held = pack_mask(np.ones((12, 8), np.uint8), 330, 45)
        mark = fixture.TextBlock([330, 45, 338, 57], text=['！'], keep_original=True, kept_mask=held)
        mark.set_lines_by_xywh([330, 45, 8, 12])
        self.p.pages[self.page].append(mark)
        self.p.save()
        self.p.set_current_img(self.page)
        self.c.updateCanvas()
        self.t.manager.updateSceneTextitems()
        reopened = self.assert_missing_mask_blocks_repair()
        dialogue, kept = reopened.pages[self.page]
        self.assertIsNone(dialogue.erase_mask)
        self.assertEqual(kept.kept_mask, held)

    def test_save_without_a_mask_does_not_authorize_an_empty_page_repair(self) -> None:
        self.open_recorded_page()
        reopened = self.assert_missing_mask_blocks_repair()
        self.assertEqual(reopened.pages[self.page][0].erase_mask, pack_mask(self.ink))
        self.assertTrue((reopened.load_inpainted_by_imgname(self.page)[self.ink] == 42).all())

    def test_local_brush_cannot_replace_missing_mask_or_allow_unrestored_deletion(self) -> None:
        self.open_recorded_page()
        self.brush(240)
        item, = self.t.manager.textblk_item_list
        item.setSelected(True)
        notice = self.t.manager._format_notice = Mock()
        self.t.manager.onDeleteBlkItems(1)
        notice.assert_called_once()
        self.assertEqual(self.t.manager.textblk_item_list, [item])
        self.assertTrue((self.p.inpainted_array[self.ink] == 42).all())
        with patch.object(mainwindow, 'create_error_dialog') as report:
            self.assertFalse(self.host.saveCurrentPage(wait_for_write=True))
        report.assert_called_once()
        self.assertIsNone(self.p.load_mask_by_imgname(self.page))
        self.assertTrue(self.c.draw_change_unsaved())
        self.assertEqual(self.p.mask_array[20, 240], 255)
        self.c.draw_undo_stack.undo()
        self.assertTrue(self.host.saveCurrentPage(wait_for_write=True))
        self.assertIsNone(self.p.load_mask_by_imgname(self.page))

    def test_real_empty_mask_allows_a_new_brush_and_restored_deletion(self) -> None:
        self.open_recorded_page(restored=True)
        self.brush(240)
        self.t.manager.textblk_item_list[0].setSelected(True)
        self.t.manager.onDeleteBlkItems(1)
        self.assertFalse(self.t.manager.textblk_item_list)
        self.assertTrue(self.host.saveCurrentPage(wait_for_write=True))
        reopened = ProjImgTrans(self.t.directory.name)
        self.assertEqual(reopened.mask_array[20, 240], 255)
        self.assertFalse(reopened.mask_array[self.ink].any())
        self.assertTrue((reopened.inpainted_array[self.ink] == reopened.img_array[self.ink]).all())
