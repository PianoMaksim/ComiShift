"""A sleeping child stands in for the helper; these tests load no models."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('BT_PORTABLE_TOOLS', str(Path(__file__).resolve().parents[2] / 'tools'))

from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtTest import QSignalSpy, QTest
from qtpy.QtWidgets import QApplication

from ballontranslator.ui.module_manager import ModuleManager
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.portable_chapter_ui import PortableChapter
from ballontranslator.utils.proj_imgtrans import ProjImgTrans


class InpaintGPUHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = ModuleManager(ProjImgTrans())
        self.helper = self.manager.inpaint_helper
        self.helper.command = [sys.executable, '-B', '-I', '-c', 'import sys; sys.stdin.buffer.read()']
        self.ready, self.blocked = Mock(), Mock()

    def tearDown(self):
        self.manager.close_inpaint_helper()
        self.manager.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def start_idle(self):
        self.helper._start()
        self.assertTrue(self.helper.process.waitForStarted(3000))

    def claim(self, **kwargs):
        return self.manager.defer_for_inpaint_helper(self.ready, self.blocked, **kwargs)

    def await_exit(self):
        for _ in range(150):
            if self.helper.process is None:
                return
            QTest.qWait(20)
        self.fail('The stand-in did not exit.')

    def test_idle_resumes_once_only_after_actual_exit(self):
        self.assertFalse(self.claim())
        self.start_idle()
        self.assertTrue(self.claim())
        self.ready.assert_not_called()
        self.assertTrue(self.claim())
        self.blocked.assert_called_once()
        failed = QSignalSpy(self.manager.canvas_inpaint_failed)
        self.manager.canvas_inpaint({})
        self.assertEqual(len(failed), 1)
        self.await_exit()
        self.ready.assert_called_once()
        self.assertFalse(self.claim())

    def test_active_stroke_and_retry_keep_gpu(self):
        self.start_idle()
        for attempt in (1, 2):
            self.manager._helper_job = {'attempt': attempt}
            self.assertTrue(self.claim())
            self.assertFalse(self.helper.ending)
        self.manager._helper_job = None
        self.assertEqual(self.blocked.call_count, 2)
        self.ready.assert_not_called()

    def test_explicit_module_preparation_waits_but_selection_does_not_load(self):
        self.manager.imgtrans_thread = SimpleNamespace(isRunning=lambda: False)
        with (patch.object(self.manager, '_module_preparation_running', return_value=False),
              patch.object(self.manager, '_prepare_modules_then') as prepare):
            self.start_idle()
            self.manager.selectInpainter()
            self.assertFalse(self.helper.ending)
            prepare.assert_not_called()
            self.manager.prepareSelectedModules()
            prepare.assert_not_called()
            self.await_exit()
            prepare.assert_called_once()
            self.manager._helper_stuck = True
            self.manager.prepareSelectedModules()
            prepare.assert_called_once()

    def test_timeout_forgets_the_action_even_if_exit_arrives_later(self):
        self.start_idle()
        with patch.object(self.helper, 'kill', side_effect=lambda: setattr(self.helper, 'ending', True)):
            self.assertTrue(self.claim())
        self.manager.helper_exit_timer.stop()
        self.manager._on_helper_exit_unconfirmed()
        self.assertTrue(self.claim())
        self.assertEqual(self.blocked.call_count, 2)
        self.helper.process.kill()
        self.await_exit()
        self.ready.assert_not_called()
        self.assertFalse(self.claim())

    def test_page_change_and_close_cancel_a_pending_resume(self):
        for closing in (False, True):
            self.start_idle()
            self.assertTrue(self.claim(same_page=True))
            if closing:
                self.manager.close_inpaint_helper()
            else:
                self.manager.imgtrans_thread = SimpleNamespace(isRunning=lambda: False)
                self.manager.inpaint_thread = SimpleNamespace(pipeline_stop_event=None)
                self.manager.handle_page_changed()
            self.await_exit()
        self.ready.assert_not_called()
        self.blocked.assert_not_called()

    def test_box_command_revalidates_items_and_reads_edits_after_exit(self):
        from ballontranslator.utils.textblock import TextBlock
        block = TextBlock(text='old')
        item = Mock(idx=0, blk=block)
        item.absBoundingRect.return_value = [1, 2, 3, 4]
        item.toPlainText.return_value = ''
        field = Mock()
        field.toPlainText.return_value = 'edited while waiting'
        owner = SimpleNamespace(
            module_manager=self.manager, global_search_widget=Mock(),
            canvas=Mock(), imgtrans_proj=SimpleNamespace(img_array=object(), current_img='p', pages={'p': [block]}),
            st_manager=SimpleNamespace(textblk_item_list=[item], pairwidget_list=[Mock(e_source=field)]))
        owner.translateBlkitemList = lambda items, mode: MainWindow.translateBlkitemList(owner, items, mode)
        with patch.object(self.manager, 'runBlktransPipeline') as run:
            self.start_idle()
            self.assertFalse(owner.translateBlkitemList([item], 0))
            self.assertEqual(block.text, 'old')
            self.await_exit()
            self.assertEqual(block.text, 'old')
            run.assert_called_once()
            request = run.call_args.args[0]
            self.assertEqual(request.blocks[0].get_text(), 'edited while waiting')
            self.assertEqual((request.mode, request.indices, request.page_key), (0, [0], 'p'))
            self.start_idle()
            self.assertFalse(owner.translateBlkitemList([item], 0))
            owner.st_manager.textblk_item_list.clear()
            self.await_exit()
            self.assertEqual(run.call_count, 1)

    def test_portable_page_run_waits_without_touching_the_page(self):
        project = SimpleNamespace(current_img='p', pages={'p': [object()]})
        owner = SimpleNamespace(window=SimpleNamespace(imgtrans_proj=project, module_manager=self.manager),
                                _models_running=lambda: False, queue=SimpleNamespace(active=False),
                                ui=SimpleNamespace(manual=True, stage_choice=SimpleNamespace(currentData=lambda: 2)),
                                run_step=Mock(), names_rerun=None)
        owner.names_rerun_busy = lambda title: PortableChapter.names_rerun_busy(owner, title)
        owner.run_page = lambda: PortableChapter.run_page(owner)
        self.start_idle()
        owner.run_page()
        owner.run_step.assert_not_called()
        self.await_exit()
        owner.run_step.assert_called_once()
        self.manager._helper_stuck = True
        owner.run_page()
        self.assertEqual(owner.run_step.call_count, 1)

    def test_a_names_table_sentence_waits_for_the_helper_to_end(self):
        dialog = Mock(pending=object())
        owner = SimpleNamespace(names_dialog=dialog, names=(Path('第1话'), [], [], ''), queue=SimpleNamespace(active=False),
                                window=SimpleNamespace(module_manager=self.manager), title=lambda folder: folder.name,
                                names_rerun=None, names_rerun_timer=Mock(),
                                translate_name_sentence=Mock(return_value='重翻的译文'))
        owner.retranslate_name_sentence = lambda page, box: PortableChapter.retranslate_name_sentence(owner, page, box)
        # Back from the inpaint brush: its idle process still holds the GPU.
        self.start_idle()
        owner.retranslate_name_sentence('1.png', 2)
        self.assertIsNone(owner.names_rerun)
        self.await_exit()
        owner.names_rerun.join(10)
        self.assertEqual(owner.translate_name_sentence.call_args.args[4:6], ('1.png', 2))
        dialog.show_retranslation.assert_not_called()

        # A stroke still being inpainted keeps the GPU: the table is told, nothing is sent.
        owner.names_rerun = None
        self.start_idle()
        self.manager._helper_job = {'attempt': 1}
        owner.retranslate_name_sentence('1.png', 3)
        self.manager._helper_job = None
        self.assertIn('修补画笔还在用显卡', dialog.show_retranslation.call_args.args[3])
        self.assertIsNone(owner.names_rerun)

        # A table closed while the process ends asked for nothing any more.
        owner.retranslate_name_sentence('1.png', 4)
        owner.names_dialog = None
        self.await_exit()
        self.assertIsNone(owner.names_rerun)
        owner.translate_name_sentence.assert_called_once()

    def test_a_names_table_closed_while_waiting_leaves_the_gpu_to_the_queue(self):
        owner = SimpleNamespace(names=(Path('第1话'), [], [], ''), names_shown=set(), previous_choices={},
                                window=SimpleNamespace(module_manager=self.manager,
                                                       titleBar=SimpleNamespace(darkModeAction=Mock(isChecked=lambda: False))),
                                ui=SimpleNamespace(detail=SimpleNamespace(items={})), title=lambda folder: folder.name,
                                queue=SimpleNamespace(active=False), names_dialog=None, names_rerun=None,
                                names_helper_wait=None, names_rerun_timer=Mock(), translate_name_sentence=Mock())
        owner.retranslate_name_sentence = lambda page, box: PortableChapter.retranslate_name_sentence(owner, page, box)

        class Table:
            """Asks for a sentence again while the inpaint process gives up the GPU, then is closed."""
            def __init__(self, *args, **kwargs):
                self.retranslate_requested, self.pending, self.show_retranslation = Mock(), object(), Mock()

            def exec(self):
                owner.retranslate_name_sentence('1.png', 2)
                return 0

            def deleteLater(self):
                pass

        self.start_idle()
        with patch('ballontranslator.ui.portable_chapter_ui.NamesTable', Table):
            PortableChapter.open_names(owner)
        # Two chapters added to the queue now wait for the process to end, as without the table.
        self.assertTrue(self.claim())
        self.blocked.assert_not_called()
        self.await_exit()
        self.ready.assert_called_once()
        owner.translate_name_sentence.assert_not_called()
