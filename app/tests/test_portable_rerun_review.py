"""The editor and chapter list use the on-disk review after a single-page stage."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault('BT_PORTABLE_TOOLS', str(Path(__file__).resolve().parents[2] / 'tools'))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from qtpy.QtWidgets import QApplication, QLabel  # noqa: E402
from PIL import Image  # noqa: E402
from ballontranslator.ui import portable_chapter_ui as chapter_ui  # noqa: E402
from ballontranslator.ui.portable_workspace import PageMark  # noqa: E402
import launch  # noqa: E402


class RerunReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        pages = {n: [{'text': ['声'], 'translation': '声音'}] for n in ('1.jpg', '2.jpg')}
        pix = Image.new('L', (8, 8), 255)
        for n in pages:
            pix.save(self.folder / n)
            for folder in ('mask', 'inpainted', 'result'):
                (self.folder / folder).mkdir(exist_ok=True)
                pix.save(self.folder / folder / Path(n).with_suffix('.png'))
        launch.write(self.folder / launch.MARKER, {'complete': True})
        launch.write(self.folder / f'imgtrans_{self.folder.name}.json',
                     {'pages': pages, 'image_info': {n: {'finish_code': 15} for n in pages}})
        self.data = {launch.PAGE_MARKS: {'1.jpg': {'状态': '已完成', '当时的提示': []}, '2.jpg': {'状态': '待完成'}}}
        launch.write(self.folder / launch.LAYOUT_REPORT, self.data)
        self.proj = SimpleNamespace(current_img='1.jpg', directory=str(self.folder), pages=pages,
                                    pagename2idx=list(pages).index, get_page_progress=lambda *_: True)
        window = mock.Mock(imgtrans_proj=self.proj)
        window.modeBar.texteditChecker.isChecked.return_value = False
        ui = SimpleNamespace(manual=True, page_mark=PageMark(None), check_place=QLabel(),
                             prev_check=QLabel(), next_check=QLabel(), notify=mock.Mock())
        self.chapter = c = SimpleNamespace(
            window=window, ui=ui, queue=SimpleNamespace(running=None), check_index=None, checks=[], found=[],
            statuses={self.folder: None}, current=self.folder, marks={}, _save_edits=lambda: True,
            preselect_step=mock.Mock(), refresh_rows=mock.Mock(),
            ext_config=lambda: {'imgsave_ext': '.png', 'intermediate_imgsave_ext': '.png'})
        for name in ('run_step', 'refresh_status', 'list_checks', 'editing_folder', 'check_key', 'show_check_position'):
            setattr(c, name, getattr(chapter_ui.PortableChapter, name).__get__(c))
        self.pcfg = mock.patch.object(chapter_ui, 'pcfg')
        self.pcfg.start()
        self.addCleanup(self.pcfg.stop)

    def stage(self, *_, complete: bool = True) -> bool:
        self.data['1.jpg'] = [{'文字框': 1, '请检查': ['新的排版提示']}]
        launch.write(self.folder / launch.LAYOUT_REPORT, self.data)
        return complete

    def run_stage(self) -> None:
        self.chapter.run_step(chapter_ui.RunStatus.FIN_OCR, '识别', '1.jpg')

    def test_finished_stage_updates_toolbar_and_other_page_mark_from_disk(self) -> None:
        self.chapter.ui.page_mark.show_state(False, True)
        self.chapter.process_stage = self.stage
        self.run_stage()
        self.assertEqual(self.chapter.found, [('1.jpg', 1, '新的排版提示')])
        self.assertEqual(self.chapter.checks[-1], ('2.jpg', 0, launch.MARKED_TODO))
        self.assertFalse(self.chapter.ui.page_mark.done.isChecked())
        self.assertIn('2 处', self.chapter.ui.check_place.text())
        self.assertEqual(self.chapter.statuses[self.folder]['checks'], self.chapter.checks)

    def test_interrupted_stage_rereads_saved_work_without_rechecking_the_visible_canvas(self) -> None:
        def interrupted(*_) -> bool:
            self.proj.current_img = '2.jpg'
            return self.stage(complete=False)
        self.chapter.process_stage = interrupted
        self.run_stage()
        self.assertEqual(self.chapter.checks, [('1.jpg', 1, '新的排版提示'), ('2.jpg', 0, launch.MARKED_TODO)])
        self.assertIn('中断', self.chapter.window.titleBar.setTitleContent.call_args.kwargs['save_state'])
        self.assertTrue(self.chapter.ui.page_mark.todo.isChecked())

    def test_new_chapter_does_not_receive_old_chapters_review(self) -> None:
        def switched(*_) -> bool:
            self.chapter.current = self.folder / '下一章'
            self.proj.directory = str(self.chapter.current)
            return self.stage()
        self.chapter.process_stage = switched
        self.run_stage()
        self.assertEqual(self.chapter.found, [])
        self.assertEqual(self.chapter.checks, [])
        self.assertEqual(self.chapter.statuses[self.folder]['found'], [('1.jpg', 1, '新的排版提示')])

    def test_cancel_before_stage_does_not_replace_current_review(self) -> None:
        self.chapter._save_edits = lambda: False
        self.chapter.process_stage = mock.Mock()
        self.run_stage()
        self.chapter.process_stage.assert_not_called()
        self.chapter.refresh_rows.assert_not_called()
        self.assertIsNone(self.chapter.statuses[self.folder])


if __name__ == '__main__':
    unittest.main()
