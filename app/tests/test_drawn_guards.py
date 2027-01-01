"""Selection recovery when a partial mask, empty neighbour or rotated frame is present."""
from unittest.mock import patch

import numpy as np

import tests.test_selected_run as selected
from ballontranslator.ui import module_manager as mm, selected_detection as detection
from ballontranslator.ui.selected_run import SelectionRun
from ballontranslator.utils.textblock import TextBlock


class DrawnGuardTests(selected.DrawnCase):
    def test_segmented_hand_box_keeps_earlier_brush_pixels_and_mask(self) -> None:
        project = self.t.project
        project.inpainted_array[:] = project.img_array
        project.mask_array.fill(0)
        project.mask_array[70, 320] = 255
        project.inpainted_array[70, 320] = 83
        # Both detectors missed, so the normal segmenter supplies only the black ink.
        # The synthetic inpainter repaints its whole crop, including the old brush mark.
        def segment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, None, None]:
            return (image[:, :, 0] == 0).astype(np.uint8) * 255, None, None

        block = TextBlock([310, 20, 370, 140], label='text')
        self.case.worker.clearStopRequest()
        with patch.object(mm, 'get_maskseg_method', return_value=segment):
            self.case.worker._inpaint_selected(
                project, project.current_img, [block], drawn_masks={id(block): (block.xyxy, None)})
        result = block.region_inpaint_dict
        self.assertTrue(np.all(result['inpainted'][30:45, 30:40] == 42))
        self.assertTrue(np.all(result['inpainted'][50, 10] == 83))
        self.assertTrue(np.all(result['inpainted'][50, 11] == 255))
        self.assertEqual(result['mask'][50, 10], 255)
        self.assertEqual(np.count_nonzero(result['mask']), 151)

    def test_tilted_lettering_does_not_set_the_dialogue_size(self) -> None:
        upright = TextBlock([50, 40, 80, 110], label='text', _detected_font_size=20)
        tilted = TextBlock([100, 40, 130, 110], label='text', _detected_font_size=24, angle=-18)
        run = SelectionRun.capture(self.t.host, [self.case._draw()], 2)
        with patch.object(detection, 'measure_block', return_value=self.source):
            run.prepare_drawn([upright, tilted], None, grouped=True)
        self.assertEqual(run.blocks[0]._detected_font_size, 20)
        self.assertEqual(run.blocks[0].font_size, 20)

    def test_small_neighbour_inside_a_large_box_is_not_a_redraw(self) -> None:
        small = TextBlock([320, 50, 340, 80], label='text', translation='保留')
        mask = np.full_like(self.mask, 255)
        clipped = detection.restrict_mask(mask, 0, 0, self.source, self.source.xyxy, [self.source, small])
        self.assertFalse(clipped[50:80, 320:340].any())
        self.assertTrue(np.all(clipped[50:80, 340:360] == 255))

    def test_empty_neighbour_does_not_claim_a_second_speaker(self) -> None:
        self.case._draw(240, 20, 55, 115)
        other = TextBlock([240, 20, 295, 135], label='text')
        run = SelectionRun.capture(self.t.host, [self.case._draw(261, 15, 100, 130)], 2)
        with patch.object(detection, 'measure_block', return_value=None) as measure:
            run.prepare_drawn([self.source, other], self.mask, grouped=True)
        measure.assert_called_once()
        self.assertFalse(measure.call_args.kwargs['allow_bubble'])
        self.assertEqual(list(run.blocks[0].xyxy), [261, 15, 361, 145])

    def test_revisiting_rotated_empty_frame_keeps_manual_layout_after_straightening(self) -> None:
        t = self.t
        self.case._draw().setAngle(18)
        t._save_page()
        for page in ('02.png', '01.png'):
            t.project.set_current_img(page)
            t.manager.updateSceneTextitems()
        restored = t.manager.textblk_item_list[-1]
        self.assertEqual(restored.rotation(), 18)
        # Active rotation already blocks layout. Straighten it to exercise the reload guard.
        restored.setAngle(0)
        run = SelectionRun.capture(t.host, [restored], 2)
        self.assertNotIn(restored.idx, run.drawn)
