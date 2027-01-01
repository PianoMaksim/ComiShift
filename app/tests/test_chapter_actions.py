"""Single-chapter actions with real controls, a temporary library and a held queue."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(TOOLS))

from PIL import Image  # noqa: E402
import pillow_jxl  # noqa: E402,F401 - register JPEG XL with Pillow
from qtpy.QtCore import QPoint  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QListWidget, QMenu, QMessageBox, QWidget  # noqa: E402

import launch  # noqa: E402
from ballontranslator.ui import portable_chapter_ui as chapter  # noqa: E402
from ballontranslator.ui.portable_workspace import ChapterDetail, ChapterPanel, THEMES, WORKBENCH_STYLE  # noqa: E402


class ChapterActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.object(launch, 'PROJECTS', root / '工程'))
        self.enterContext(mock.patch.object(launch, 'OUTPUT', root / '成品'))
        self.folder = launch.PROJECTS / '第1话'
        (self.folder / 'result').mkdir(parents=True)
        for name in ('1.png', '2.png', 'result/1.png'):
            Image.new('RGB', (20, 24), 'white').save(self.folder / name)
        launch.write(self.folder / launch.MARKER, {'complete': True})
        launch.write(self.folder / 'imgtrans_第1话.json', {
            'pages': {'1.png': [], '2.png': []},
            'image_info': {'1.png': {'finish_code': 15}, '2.png': {'finish_code': 3}},
        })
        window = QWidget()
        self.addCleanup(window.deleteLater)
        window.save_config = mock.Mock(return_value=False)
        window.pageList, window.canvas = QListWidget(window), SimpleNamespace(gv=QListWidget(window))
        window.leftBar, window.page_saved = QWidget(window), mock.Mock()
        window.module_manager = manager = mock.Mock()
        manager.imgtrans_thread.isRunning.return_value = manager._module_preparation_running.return_value = False
        manager.helper_inpaint_running.return_value = False
        self.detail = ChapterDetail(window)
        self.addCleanup(self.detail.stop_loading)
        ui = mock.Mock(manual=False, root=window, detail=self.detail, panel=ChapterPanel(window))
        with mock.patch.object(chapter, 'PortableWorkspace', return_value=ui), \
                mock.patch.object(chapter.PortableChapter, '_start_task'):
            self.ctrl = ctrl = chapter.PortableChapter(window)
        ctrl.queue._advance = mock.Mock()  # Never launch a model, even on a successful copy.
        ctrl.read_names = mock.Mock()
        ctrl.busy = False
        ctrl.chapters.place([self.folder], lambda _: (None, 0, None))
        ctrl.statuses[self.folder] = launch.chapter_status(self.folder, ctrl.ext_config())
        ctrl.apply_list(self.folder)
        self.warning = self.enterContext(mock.patch.object(QMessageBox, 'warning'))

    def menu(self, choice='', *, right_click=False):
        options = {}

        def pick(menu, point):
            options.update((a.text(), a.isEnabled()) for a in menu.actions() if not a.isSeparator())
            return next((a for a in menu.actions() if a.text() == choice and a.isEnabled()), None)

        with mock.patch.object(QMenu, 'exec', pick):
            if right_click:
                self.ctrl.ui.panel.menu_requested.emit([self.folder], -1, QPoint())
            else:
                self.detail.more_button.click()
        return options

    def wait_for_copy(self):
        for _ in range(500):
            if not self.ctrl.busy:
                return
            QTest.qWait(10)
        self.fail('chapter copy did not finish')

    def test_resume_in_header_and_menu_uses_normal_queue_even_after_error(self):
        detail, ctrl = self.detail, self.ctrl
        self.assertIn('已完成 1/2 页', detail.meta.full)
        with mock.patch.object(chapter, 'create_rerun') as copy:
            for dark in (False, True):
                detail.setStyleSheet(WORKBENCH_STYLE.format(**THEMES[dark]))
                if dark:
                    ctrl.queue.errors[self.folder] = '翻译未完成'
                    ctrl.refresh_rows()
                self.assertEqual(detail.run_button.text(), '继续补跑 1 页')
                self.assertIn('继续补跑 1 页', self.menu(right_click=True))
                if dark:
                    self.menu('继续补跑 1 页')
                else:
                    detail.run_button.click()
                self.assertEqual(ctrl.queue.waiting, [self.folder])
                self.assertEqual(detail.run_button.text(), '取消排队')
                self.assertTrue(detail.more_button.isHidden())
                detail.run_button.click()
                self.assertFalse(ctrl.queue.waiting)
            ctrl.ui.panel.all_button.click()
            self.assertEqual(ctrl.queue.waiting, [self.folder])
            copy.assert_not_called()

    def test_retranslate_accepts_mixed_masks_only_after_detection_and_ocr(self):
        project = self.folder / 'imgtrans_第1话.json'
        data = launch.read(project)
        data['pages'] = {name: [{'text': ['朝']}] for name in data['pages']}
        masks = self.folder / 'mask'
        masks.mkdir()
        image = Image.new('L', (20, 24), 127)
        image.save(masks / '1.png')
        for ext in ('.png', '.jxl'):
            config = {'intermediate_imgsave_ext': ext, 'imgsave_ext': '.png'}
            with mock.patch.object(self.ctrl, 'ext_config', return_value=config):
                for code, available in ((3, False), (1, True), (2, True), (3, True)):
                    with self.subTest(ext=ext, code=code, available=available):
                        if available:
                            image.save(masks / '2.jxl', lossless=True)
                        else:
                            (masks / '2.jxl').unlink(missing_ok=True)
                        data['image_info']['2.png']['finish_code'] = code
                        launch.write(project, data)
                        self.ctrl.refresh_status(self.folder)
                        self.assertEqual(self.ctrl.statuses[self.folder]['stage'], 0)
                        self.assertEqual(self.menu(right_click=True)['重新翻译整章…'], code == 3 and available)

    def test_both_commands_select_and_queue_separate_copies(self):
        ctrl = self.ctrl
        for scratch, text in ((False, '重新翻译整章…'), (True, '从头重跑整章…')):
            ctrl.ui.panel.select(self.folder)
            with mock.patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes) as question:
                self.assertTrue(self.menu(text, right_click=scratch)[text])
                self.assertIn('独立副本', question.call_args.args[2])
            self.assertFalse(ctrl.close_allowed())
            self.wait_for_copy()
            self.warning.assert_not_called()
            self.assertNotEqual(ctrl.current, self.folder)
            self.assertEqual(ctrl.queue.waiting, [ctrl.current])
            self.assertEqual(ctrl.statuses[ctrl.current]['stage'], 0 if scratch else 2)
            ctrl.queue.cancel(ctrl.current)
        self.assertEqual(len(ctrl.folders), 3)
        self.assertEqual(ctrl.statuses[self.folder]['resume'], ['2.png'])

    def test_cancel_or_queue_change_during_confirmation_does_not_start_a_copy(self):
        with mock.patch.object(chapter, 'create_rerun') as copy:
            with mock.patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No):
                self.menu('重新翻译整章…')

            def queue_first(*args):
                self.ctrl.queue.enqueue([self.folder])
                return QMessageBox.StandardButton.Yes

            with mock.patch.object(QMessageBox, 'question', side_effect=queue_first):
                self.menu('从头重跑整章…')
            self.assertFalse(self.ctrl.busy)
            self.assertEqual(self.ctrl.queue.waiting, [self.folder])
            copy.assert_not_called()

    def test_failed_copy_leaves_original_and_queue_alone(self):
        with mock.patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes), \
                mock.patch.object(chapter, 'create_rerun', side_effect=OSError('空间不足')):
            self.menu('从头重跑整章…')
            self.wait_for_copy()
        self.assertIn('空间不足', self.warning.call_args.args[2])
        self.assertEqual(self.ctrl.folders, [self.folder])
        self.assertFalse(self.ctrl.queue.active)
        self.assertEqual(self.detail.run_button.text(), '继续补跑 1 页')

    def test_ready_chapter_offers_only_restarts_and_no_bulk_restart(self):
        status = self.ctrl.statuses[self.folder]
        status.update(stage=None, missing={}, resume=[])
        self.ctrl.refresh_rows()
        self.assertTrue(self.detail.run_button.isHidden())
        self.assertEqual(set(self.menu()), {'重新翻译整章…', '从头重跑整章…'})
        self.ctrl.ui.panel.set_selecting(True)
        self.assertFalse(self.detail.more_button.isEnabled())
        self.assertNotIn('从头重跑整章…', self.menu(right_click=True))
        self.ctrl.ui.panel.set_selecting(False)
        self.assertTrue(self.detail.more_button.isEnabled())
