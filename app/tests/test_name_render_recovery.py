"""Exercise sentence approval, blocked reads and restartable delivery without models."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS
from unittest import mock

if __package__:
    from .test_name_table import ChapterCase
else:
    from test_name_table import ChapterCase
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QWidget
import launch
import name_table
import name_recovery as recovery
from ballontranslator.ui.names_table import CHANGE, JA, PICK, SENTENCES, ZH, Decision, NamesTable
from ballontranslator.ui.portable_chapter_ui import PortableChapter, read_chapter_names
from ballontranslator.ui.portable_model_ui import PortableModelControls
from ballontranslator.ui.portable_queue import ChapterQueue, SentenceRerun
from ballontranslator.ui.portable_workspace import THEMES


class NameDeliveryTests(ChapterCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def controller(self, folder: Path, names: tuple, previous: dict) -> NS:
        """What open_names reads of the chapter view, with a dark window for the table to sit on."""
        window = QWidget()
        self.addCleanup(window.deleteLater)
        window.titleBar = NS(darkModeAction=NS(isChecked=lambda: True))
        return NS(window=window, names=names, previous_choices=previous, names_shown=set(), title=lambda f: f.name,
                  current=folder, ui=NS(manual=False, detail=NS(items={'1.png': None, '2.png': None})),
                  blocked=lambda f: False, unavailable=lambda: False, on_names_confirmed=mock.Mock(),
                  _start_task=mock.Mock(), retranslate_name_sentence=mock.Mock(), names_rerun=None,
                  names_helper_wait=None)

    def sentence_rows(self, dialog: NamesTable) -> dict[tuple[str, int], int]:
        return {key: row for row in range(dialog.sentences.rowCount()) if (key := dialog.key_of(row)) is not None}

    def rerun_controller(self, dialog: mock.Mock) -> NS:
        _, lines, names, _ = name_table.read_names(self.folder)
        # No inpaint process holds the GPU; test_inpaint_gpu_handoff waits for one.
        window = NS(module_manager=NS(defer_for_inpaint_helper=mock.Mock(return_value=False)))
        return NS(names_dialog=dialog, names=(self.folder, lines, names, ''), queue=NS(active=False), window=window,
                  title=lambda f: f.name, names_rerun=None, names_rerun_timer=mock.Mock(), queue_after_rerun=None,
                  translate_name_sentence=PortableChapter.translate_name_sentence)

    def test_a_sentence_is_translated_again_with_the_unsaved_names_while_the_queue_rests(self) -> None:
        dialog = mock.Mock(pending=Decision({'夢子': '由梅子'}, {'夢子': 1}))
        ctrl = self.rerun_controller(dialog)
        ctrl.queue.active = True
        PortableChapter.retranslate_name_sentence(ctrl, '1.png', 2)
        self.assertIn('全部暂停', dialog.show_retranslation.call_args.args[3])
        self.assertIsNone(ctrl.names_rerun)

        ctrl.queue.active = False
        dialog.reset_mock()
        with mock.patch('ballontranslator.modules.translators.portable_compare.translate_box',
                        return_value='由梅子精神十足') as translate:
            PortableChapter.retranslate_name_sentence(ctrl, '1.png', 2)
            rerun = ctrl.names_rerun
            rerun.join(10)
        ctrl.names_rerun_timer.start.assert_called_once()
        folder, page, box, glossary, stop = translate.call_args.args
        self.assertEqual((folder, page, box), (self.folder, '1.png', 2))
        # The names chosen in the table, though nothing of them is saved yet.
        self.assertIn('夢子->由梅子 #人名', glossary)
        self.assertFalse(self.names_file.exists())
        self.assertFalse((self.folder / '术语表.txt').exists())
        self.assertIs(stop, rerun.stop)

        # Once its thread has ended, the answer goes to the table that asked.
        dialog.show_retranslation.assert_not_called()
        PortableChapter.check_name_sentence(ctrl)
        dialog.show_retranslation.assert_called_once_with('1.png', 2, '由梅子精神十足')
        ctrl.names_rerun_timer.stop.assert_called_once()
        self.assertIsNone(ctrl.names_rerun)

    def test_a_sentence_still_stopping_after_its_table_closed_holds_back_the_next_one(self) -> None:
        dialog = mock.Mock(pending=Decision({'夢子': '由梅子'}, {'夢子': 1}))
        ctrl = self.rerun_controller(dialog)
        gate = Event()
        # A model reply on its way when the table that asked for it was closed.
        late = SentenceRerun(lambda stop: gate.wait(10) and '迟到的译文', ('1.png', 1))
        late.start()
        self.addCleanup(gate.set)
        late.stop.set()
        ctrl.names_rerun = late
        with mock.patch('ballontranslator.modules.translators.portable_compare.translate_box') as translate:
            PortableChapter.retranslate_name_sentence(ctrl, '1.png', 2)
            self.assertIn('还没停下来', dialog.show_retranslation.call_args.args[3])
            PortableChapter.check_name_sentence(ctrl)
            self.assertIs(ctrl.names_rerun, late)
            gate.set()
            late.join(10)
            dialog.reset_mock()
            PortableChapter.check_name_sentence(ctrl)
            # Its answer goes nowhere, and the next sentence may go to the model.
            dialog.show_retranslation.assert_not_called()
            self.assertIsNone(ctrl.names_rerun)
            translate.assert_not_called()
            translate.return_value = '由梅子精神十足'
            PortableChapter.retranslate_name_sentence(ctrl, '1.png', 2)
            ctrl.names_rerun.join(10)
        translate.assert_called_once()

    def test_rerun_all_stops_on_a_busy_queue_then_runs_one_worker_at_a_time_without_saving(self) -> None:
        data, previous = read_chapter_names(self.folder)
        ctrl = self.controller(self.folder, data, previous)
        ctrl.queue = NS(active=True)
        ctrl.window.module_manager = NS(defer_for_inpaint_helper=mock.Mock(return_value=False))
        ctrl.names_rerun_timer = mock.Mock()
        ctrl.queue_after_rerun = None
        ctrl.translate_name_sentence = PortableChapter.translate_name_sentence
        ctrl.retranslate_name_sentence.side_effect = lambda page, box: PortableChapter.retranslate_name_sentence(
            ctrl, page, box)

        def edit(dialog: NamesTable) -> int:
            row = next(r for r in dialog.name_rows() if dialog.table.item(r, JA).text() == '夢子')
            dialog.table.item(row, ZH).setText('由梅子')
            dialog.accept()
            dialog.rerun_all_button.click()
            ctrl.retranslate_name_sentence.assert_called_once_with('1.png', 1)
            self.assertIn('全部暂停', dialog.sentences.item(1, CHANGE).text())
            self.assertIsNone(ctrl.names_rerun)
            ctrl.queue.active = False
            dialog.rerun_all_button.click()
            for key in self.sentence_rows(dialog):
                worker = ctrl.names_rerun
                self.assertEqual(worker.place, key)
                worker.join(10)
                self.assertIs(ctrl.names_rerun, worker)
                PortableChapter.check_name_sentence(ctrl)
            self.assertIsNone(ctrl.names_rerun)
            self.assertIn('成功 2 句，失败 1 句', dialog.batch_status.text())
            self.assertIn('模型没有给出译文', dialog.sentences.item(2, CHANGE).text())
            dialog.reject()
            return dialog.result()

        replies = ['由梅子来啦', ValueError('模型没有给出译文'), '由梅子，这里']
        with mock.patch.object(NamesTable, 'exec', new=edit), \
                mock.patch('ballontranslator.modules.translators.portable_compare.translate_box',
                           side_effect=replies) as model:
            PortableChapter.open_names(ctrl)
        self.assertEqual(model.call_count, 3)
        for call in model.call_args_list:
            self.assertIn('夢子->由梅子 #人名', call.args[3])
        ctrl._start_task.assert_not_called()
        self.assertFalse(self.names_file.exists() or (self.folder / '术语表.txt').exists())

    def test_the_queue_and_editor_models_wait_for_a_sentence_still_stopping(self) -> None:
        gate = Event()
        # A model reply on its way when the table that asked for it was closed.
        late = SentenceRerun(lambda stop: gate.wait(10) and '迟到的译文', ('1.png', 1))
        late.start()
        self.addCleanup(gate.set)
        late.stop.set()
        helper = mock.Mock(return_value=False)
        window = NS(module_manager=NS(defer_for_inpaint_helper=helper), imgtrans_proj=NS(current_img='1.png'))
        ctrl = NS(names_rerun=late, queue_after_rerun=None, names_dialog=None, names_rerun_timer=mock.Mock(),
                  window=window, statuses={}, _models_running=lambda: False)
        ctrl.names_rerun_busy = lambda title: PortableChapter.names_rerun_busy(ctrl, title)
        ctrl.queue = ChapterQueue(None, defer_for_helper=lambda ready, blocked: PortableChapter.defer_queue_start(
            ctrl, ready, blocked))
        window.portable_chapter = ctrl
        # The model menu's page comparison, as the window builds it.
        menu = NS(window=window, is_busy=lambda: False)
        started = []
        ctrl.queue.chapter_starting.connect(started.append)
        with mock.patch.object(ctrl.queue, '_plan'), \
                mock.patch('ballontranslator.ui.portable_chapter_ui.QMessageBox.information') as told:
            # Recognition, translation and the inpaint brush in the editor are refused meanwhile,
            # and so are running a step of this page again and comparing models on it.
            self.assertTrue(PortableChapter.inference_blocked(ctrl))
            self.assertIn('人名表的重翻还没停下来', told.call_args.args[2])
            with mock.patch.object(ctrl, 'run_step', create=True) as run_step:
                PortableChapter.run_page(ctrl)
            run_step.assert_not_called()
            with mock.patch('ballontranslator.ui.portable_model_ui.PageComparisonDialog') as compared:
                PortableModelControls.compare_page(menu)
            compared.assert_not_called()
            self.assertEqual([call.args[1] for call in told.call_args_list], ['精修', '本页步骤', '同页对比'])
            self.assertEqual(len({call.args[2] for call in told.call_args_list}), 1)
            ctrl.queue.enqueue([self.folder])
            self.assertEqual(PortableChapter.stage_row_state(ctrl, self.folder)[1], '等待人名表的重翻停下来…')
            PortableChapter.check_name_sentence(ctrl)
            self.assertEqual(started, [])
            helper.assert_not_called()
            gate.set()
            late.join(10)
            PortableChapter.check_name_sentence(ctrl)
            # Then the chapter starts, once the inpaint helper has been checked for as well.
            helper.assert_called_once()
            self.assertEqual(started, [self.folder])
            ctrl.queue.pause_all()
            told.reset_mock()
            self.assertFalse(PortableChapter.inference_blocked(ctrl))
            told.assert_not_called()

    def test_closing_the_window_does_not_wait_for_a_sentence_still_stopping(self) -> None:
        gate = Event()
        rerun = SentenceRerun(lambda stop: gate.wait(10), ('1.png', 2))
        rerun.start()
        self.addCleanup(gate.set)
        ctrl = NS(_models_running=lambda: False, queue=NS(active=False, shutdown=mock.Mock()), tasks=set(),
                  names_rerun=rerun, names_rerun_timer=mock.Mock(), list_unsaved=False, list_writable=False,
                  ui=NS(detail=mock.Mock()))
        self.assertTrue(PortableChapter.close_allowed(ctrl))
        self.assertTrue(rerun.is_alive() and rerun.stop.is_set())
        ctrl.names_rerun_timer.stop.assert_called_once()

    def test_a_handwritten_term_for_a_renamed_name_is_reported_before_the_model_is_asked(self) -> None:
        _, lines, _, _ = name_table.read_names(self.folder)
        decision = Decision({'夢子': '由梅子'}, {'夢子': 1}, glossary='夢子->梦子\n')
        with mock.patch('ballontranslator.modules.translators.portable_compare.translate_box') as translate:
            with self.assertRaises(ValueError) as caught:
                PortableChapter.translate_name_sentence(self.folder, self.folder.name, lines, decision, '1.png', 2,
                                                        Event())
            translate.assert_not_called()
            self.assertIn('术语表里手写了「夢子->梦子」', str(caught.exception))
            # A sentence without that name is translated as usual.
            PortableChapter.translate_name_sentence(self.folder, self.folder.name, lines, decision, '1.png', 3,
                                                    Event())
            translate.assert_called_once()

    def test_a_handwritten_one_character_name_is_not_found_inside_a_longer_word(self) -> None:
        folder = self.chapter('第2话', (('1.png', '夢子は恋愛が苦手', '梦子不擅长恋爱'), ('1.png', '愛さん、おはよう', '爱，早上好')))
        _, lines, _, _ = name_table.read_names(folder)
        decision = Decision({'愛': '小爱'}, {'愛': 1}, glossary='愛->爱\n')
        with mock.patch('ballontranslator.modules.translators.portable_compare.translate_box') as translate:
            # 愛 in 恋愛 is not the person.
            PortableChapter.translate_name_sentence(folder, folder.name, lines, decision, '1.png', 1, Event())
            translate.assert_called_once()
            with self.assertRaises(ValueError) as caught:
                PortableChapter.translate_name_sentence(folder, folder.name, lines, decision, '1.png', 2, Event())
            self.assertIn('术语表里手写了「愛->爱」', str(caught.exception))
            translate.assert_called_once()

    def test_manual_request_during_read_does_not_open_while_busy_queued_or_editing(self) -> None:
        for busy, queued, editing in [(True, False, False), (False, True, False), (False, False, True)]:
            task = NS(folder=self.folder, result=((self.folder, [], [], ''), {}), error=None)
            ctrl = NS(_take_task=lambda: task, names_task=task, names_reading=self.folder, names_wanted=self.folder,
                      current=self.folder, blocked=lambda _: queued, ui=NS(manual=editing, detail=mock.Mock()),
                      unavailable=lambda: busy, names_shown=set(), statuses={self.folder: {'complete': True}},
                      open_names=mock.Mock())
            PortableChapter.on_names_read(ctrl)
            ctrl.open_names.assert_not_called()

    def test_back_then_close_keeps_the_draft_while_open_and_never_starts_a_write(self) -> None:
        ctrl = self.controller(self.folder, read_chapter_names(self.folder)[0], {})
        rerun = ctrl.names_rerun = mock.Mock()

        def edit_form(dialog: NamesTable) -> int:
            row = next(r for r in dialog.name_rows() if dialog.table.item(r, JA).text() == '夢子')
            dialog.table.item(row, ZH).setText('由梅子')
            dialog.show_terms()
            dialog.glossary.setPlainText('学園->学院')
            dialog.accept()
            dialog.accept()
            self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
            self.assertIs(ctrl.names_dialog, dialog)
            dialog.show_names()
            self.assertEqual(dialog.table.item(row, ZH).text(), '由梅子')
            self.assertEqual(dialog.glossary.toPlainText(), '学園->学院')
            dialog.reject()
            return dialog.result()

        with mock.patch.object(NamesTable, 'exec', new=edit_form):
            PortableChapter.open_names(ctrl)
        ctrl._start_task.assert_not_called()
        # A sentence still being translated again is stopped with the table, and held until its thread ends.
        rerun.stop.set.assert_called_once()
        self.assertEqual((ctrl.names_dialog, ctrl.names_rerun), (None, rerun))
        self.assertFalse(self.names_file.exists())
        self.assertFalse((self.folder / '术语表.txt').exists())

    def test_other_terms_conflict_stops_rerun_and_confirmation_before_any_file_changes(self) -> None:
        path = self.folder / '术语表.txt'
        old = '学園->学院\n'.encode()
        external = '神社->神社 #手写\n'.encode()
        for before, after in [(old, old + external), (old, external), (old, None), (None, b'')]:
            with self.subTest(before=before, after=after):
                if before is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(before)
                data, previous = read_chapter_names(self.folder)
                ctrl = self.controller(self.folder, data, previous)

                def edit(dialog: NamesTable) -> int:
                    dialog.glossary.setPlainText('学園->学园\n')
                    dialog.go_on()
                    if dialog.stack.currentIndex() == SENTENCES:
                        dialog.accept()
                    if after is None:
                        path.unlink()
                    else:
                        path.write_bytes(after)
                    with mock.patch('ballontranslator.modules.translators.portable_compare.translate_box') as model:
                        with self.assertRaisesRegex(OSError, '术语表.txt.*别处'):
                            PortableChapter.translate_name_sentence(self.folder, '本章', data[1], dialog.decision,
                                                                    '1.png', 1, Event())
                        model.assert_not_called()
                    return dialog.result()

                with mock.patch.object(NamesTable, 'exec', new=edit), \
                        mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
                    PortableChapter.open_names(ctrl)
                files = {p: p.read_bytes() for p in self.folder.iterdir() if p.is_file()}
                with self.assertRaisesRegex(OSError, '术语表.txt.*重新打开人名表'):
                    ctrl._start_task.call_args.args[0]()
                self.assertEqual(files, {p: p.read_bytes() for p in self.folder.iterdir() if p.is_file()})
                self.assertFalse(self.names_file.exists())

    def test_untouched_terms_merge_latest_handwritten_lines_and_rollback_leaves_an_external_edit(self) -> None:
        path = self.folder / '术语表.txt'
        folder, lines, names, _ = name_table.read_names(self.folder)
        human = '学園->学院 #手写\n'
        path.write_bytes(human.encode())
        args = folder, '本章', lines, names, {'夢子': '梦子'}, {'夢子': 1}, set()
        latest = '学園->学园 #后来校正\n'.encode()

        def concurrent_edit(_memory: name_table.Memory) -> None:
            self.assertIn(human, path.read_text(encoding='utf8'))
            self.assertIn('夢子->梦子', path.read_text(encoding='utf8'))
            path.write_bytes(latest)
            raise OSError('模拟人名记录保存失败')

        with mock.patch.object(name_table, 'save_memory', concurrent_edit), self.assertRaises(OSError) as failed:
            name_table.confirm_names(*args)
        self.assertIn('术语表.txt', '\n'.join(failed.exception.__notes__))
        self.assertEqual(path.read_bytes(), latest)
        self.assertFalse(self.names_file.exists())
        name_table.confirm_names(*args)
        self.assertIn(latest.decode(), path.read_text(encoding='utf8'))

    def test_translation_preparation_checks_a_glossary_created_while_its_temp_file_is_written(self) -> None:
        path = self.folder / '术语表.txt'
        name_table.save_memory(name_table.Memory([name_table.Person({'夢子': '梦子'})]))
        real_temp = recovery.tempfile.NamedTemporaryFile
        external = '必殺技->必杀技 #手写\n'.encode()

        def open_temp(*args, **kwargs):
            handle = real_temp(*args, **kwargs)
            path.write_bytes(external)
            return handle

        with mock.patch.object(recovery.tempfile, 'NamedTemporaryFile', open_temp):
            with self.assertRaisesRegex(OSError, '术语表.txt.*别处'):
                name_table.add_remembered_names(self.folder)
        self.assertEqual(path.read_bytes(), external)
        self.assertFalse(list(self.folder.glob('*.tmp')))

    def test_write_cancel_does_not_start_export_or_retire_the_work(self) -> None:
        pages, _ = launch.checked_project(self.folder)
        recovery.record_name_work(self.folder, ['1.png'], [], pages)
        ctrl = NS(window=NS(imgtrans_proj=NS(directory=str(self.folder), current_img='1.png', img_valid=True),
                            st_manager=NS(textblk_item_list=[]), saveCurrentPage=mock.Mock(return_value=True)),
                  retypeset=['1.png'], names_note=mock.Mock(), names_outcome=NS(pages=['1.png']),
                  _finish_saves=lambda: False, end_names=mock.Mock(), _start_task=mock.Mock())
        with mock.patch('ballontranslator.ui.text_engine.local_review.record_layout_review'):
            PortableChapter.retypeset_next(ctrl)
        ctrl._start_task.assert_not_called()
        self.assertEqual(recovery.pending_name_pages(self.folder), {'1.png'})
        self.assertIn('更新译图', ctrl.end_names.call_args.args[1])

    def test_sentences_left_as_they_were_come_back_unticked_and_a_new_name_ticks_them(self) -> None:
        folder = self.folder
        _, lines, names, _ = name_table.read_names(folder)
        name_table.confirm_names(folder, '第一章', lines, names, {'夢子': '由梅子'}, {'夢子': 1}, set())
        for target, left in [('由梅子', True), ('新名字', False)]:
            data, previous = read_chapter_names(folder)
            ctrl = self.controller(folder, data, previous)

            def decide(dialog: NamesTable) -> int:
                row = next(r for r in dialog.name_rows() if dialog.table.item(r, JA).text() == '夢子')
                dialog.table.item(row, ZH).setText(target)
                dialog.accept()
                rows = self.sentence_rows(dialog)
                self.assertEqual(len(rows), 3)
                for key, sentence in rows.items():
                    pick = dialog.sentences.item(sentence, PICK)
                    self.assertEqual(pick.checkState(), Qt.CheckState.Unchecked if left else Qt.CheckState.Checked)
                    self.assertEqual(pick.text().endswith('上次没改'), left)
                dialog.accept()
                return dialog.result()

            with mock.patch.object(NamesTable, 'exec', new=decide), \
                 mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
                PortableChapter.open_names(ctrl)
            keywords = ctrl._start_task.call_args.args[0].keywords
            self.assertEqual(len(keywords['approved']), 0 if left else 3)
            self.assertEqual(len(keywords['shown']), 3)

    def test_same_chapter_failed_reload_must_not_render_stale_text(self) -> None:
        old = NS(directory=str(self.folder), pages={'1.png': []}, current_img='1.png')
        ctrl = NS(window=NS(openDir=mock.Mock(return_value=False), imgtrans_proj=old), end_names=mock.Mock())
        PortableChapter.start_name_render(ctrl, self.folder, name_table.Outcome(pages=['1.png']))
        self.assertIn('更新译图', ctrl.end_names.call_args.args[1])
        self.assertFalse(hasattr(ctrl, 'retypeset'))

    def test_back_then_save_names_only_discards_checked_retranslation_and_manual_pick(self) -> None:
        project = self.folder / f'imgtrans_{self.folder.name}.json'
        original = project.read_bytes()
        ctrl = self.controller(self.folder, *read_chapter_names(self.folder))

        def decide(dialog: NamesTable) -> int:
            row = next(i for i in dialog.name_rows() if dialog.table.item(i, JA).text() == '夢子')
            dialog.table.item(row, ZH).setText('由梅子')
            dialog.next_button.click()
            rows = self.sentence_rows(dialog)
            dialog.sentences.item(0, PICK).setCheckState(Qt.CheckState.Unchecked)
            dialog.sentences.item(rows['1.png', 1], PICK).setCheckState(Qt.CheckState.Checked)
            key = ('1.png', 2)
            dialog.rerun_buttons[key].click()
            dialog.show_retranslation(*key, '由梅子今天精神很好。')
            self.assertEqual(set(dialog.ticked_keys()), {('1.png', 1), key})
            self.assertEqual(dialog.rewritten[key], '由梅子今天精神很好。')
            dialog.back_button.click()
            dialog.only_names.click()
            return dialog.result()

        with mock.patch.object(NamesTable, 'exec', new=decide), \
                mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
            PortableChapter.open_names(ctrl)
        save = ctrl._start_task.call_args.args[0]
        for field in ('approved', 'accepted', 'shown', 'rewritten'):
            self.assertFalse(save.keywords[field], field)
        outcome = save()
        self.assertEqual((outcome.sentences, outcome.pages), (0, []))
        self.assertEqual(project.read_bytes(), original)
        self.assertEqual(name_table.load_memory().translations()['夢子'], '由梅子')

    def test_rejecting_one_word_alone_clears_only_its_old_reminders(self) -> None:
        folder = self.chapter('仅排除', (('1.png', '夢子ちゃん', '梦子酱'), ('1.png', '山田さん', '山田先生')))
        _, lines, names, _ = name_table.read_names(folder)
        name_table.confirm_names(folder, folder.name, lines, names, {'夢子': '由梅子', '山田': '小山'},
                                 {'夢子': 1, '山田': 2}, set())
        pages, _ = name_table.checked_project(folder)
        before = recovery.unchanged_name_choices(folder, pages)
        self.assertEqual(before, {('1.png', 1): {('夢子', '由梅子')}, ('1.png', 2): {('山田', '小山')}})
        ctrl = self.controller(folder, *read_chapter_names(folder))

        def reject(dialog: NamesTable) -> int:
            for row in dialog.name_rows():
                dialog.table.item(row, JA).setCheckState(Qt.CheckState.Unchecked)
            row = next(i for i in dialog.name_rows() if dialog.table.item(i, JA).text() == '夢子')
            dialog.table.selectRow(row)
            dialog.on_reject()
            dialog.only_names.click()
            self.assertEqual(dialog.decision.confirmed, {})
            self.assertEqual(dialog.decision.rejected, {'夢子'})
            return dialog.result()

        with mock.patch.object(NamesTable, 'exec', new=reject), \
                mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
            PortableChapter.open_names(ctrl)
        outcome = ctrl._start_task.call_args.args[0]()
        self.assertEqual((outcome.sentences, outcome.pages), (0, []))
        self.assertIn('夢子', name_table.load_memory().rejected)
        self.assertEqual(recovery.unchanged_name_choices(folder, pages), {('1.png', 2): {('山田', '小山')}})
        self.assertEqual(self.translations(folder), ['梦子酱', '山田先生'])

    def test_keep_original_is_forwarded_through_the_chapter_save_task(self) -> None:
        data, previous = read_chapter_names(self.folder)
        ctrl = self.controller(self.folder, data, previous)
        original = self.translations(self.folder)

        def keep(table: NamesTable) -> int:
            row = next(i for i in table.name_rows() if table.table.item(i, JA).text() == '夢子')
            table.table.item(row, ZH).setText('由梅子')
            table.next_button.click()
            table.sentences.item(0, PICK).setCheckState(Qt.CheckState.Unchecked)
            table.keep_button.click()
            return table.result()

        with mock.patch.object(NamesTable, 'exec', new=keep), \
                mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
            PortableChapter.open_names(ctrl)
        outcome = ctrl._start_task.call_args.args[0]()
        self.assertEqual((outcome.retained, outcome.sentences, outcome.unreplaced), (3, 0, []))
        self.assertEqual(self.translations(self.folder), original)
        self.assertEqual(recovery.name_review(self.folder, name_table.checked_project(self.folder)[0]), (set(), {}))

    def test_all_unticked_can_finish_without_a_spelling_or_sentence_and_survive_export(self) -> None:
        folder = self.chapter('仅核对', (('1.png', '夢子ちゃんが来た', '梦子酱来了'), ('1.png', '夢子は元気だ', '梦子很精神')))
        ctrl = self.controller(folder, *read_chapter_names(folder))
        project = folder / f'imgtrans_{folder.name}.json'
        original = project.read_bytes()

        def review(dialog: NamesTable) -> int:
            item = dialog.table.item(0, JA)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.assertEqual(dialog.next_button.text(), '下一步：确认本章')
            dialog.next_button.click()
            self.assertEqual(dialog.stack.currentIndex(), SENTENCES)
            self.assertFalse(dialog.shown)
            self.assertTrue(dialog.rerun_all_button.isHidden())
            dialog.back_button.click()
            item.setCheckState(Qt.CheckState.Checked)
            dialog.next_button.click()
            self.assertTrue(dialog.shown)
            self.assertFalse(dialog.rerun_all_button.isHidden())
            dialog.back_button.click()
            item.setCheckState(Qt.CheckState.Unchecked)
            dialog.next_button.click()
            dialog.save_button.click()
            return dialog.result()

        with mock.patch.object(NamesTable, 'exec', review), mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
            PortableChapter.open_names(ctrl)
        outcome = ctrl._start_task.call_args.args[0]()
        self.assertEqual((outcome.remembered, outcome.sentences, outcome.pages), (0, 0, []))
        self.assertFalse(self.names_file.exists() or (folder / '术语表.txt').exists())
        self.assertEqual(project.read_bytes(), original)
        recovery.record_name_work(folder, ['1.png'], [], {})
        recovery.finish_name_pages(folder, ['1.png'])
        data, previous = read_chapter_names(folder)
        self.assertEqual(name_table.undecided_names(data[1], data[2], previous), 0)
        self.assertFalse(previous)
        self.assertEqual(recovery.name_review(folder, name_table.checked_project(folder)[0]), (set(), {}))

    def test_reviewed_unticked_sure_spelling_is_not_ticked_again_on_reopen(self) -> None:
        def reopen() -> tuple[NamesTable, int]:
            data, previous = read_chapter_names(self.folder)
            dialog = NamesTable('第1话', *data[1:], THEMES[False], previous=previous)
            self.addCleanup(dialog.deleteLater)
            return dialog, next(i for i in dialog.name_rows() if dialog.table.item(i, JA).text() == '夢子')

        dialog, row = reopen()
        item = dialog.table.item(row, JA)
        self.assertEqual(item.checkState(), Qt.CheckState.Checked)
        item.setCheckState(Qt.CheckState.Unchecked)
        dialog.next_button.click()
        dialog.save_button.click()
        name_table.confirm_names(self.folder, '第1话', dialog.lines, dialog.names, **vars(dialog.decision))
        again, row = reopen()
        self.assertNotIn('夢子', again.undecided)
        self.assertEqual(again.table.item(row, JA).checkState(), Qt.CheckState.Unchecked)
        self.assertNotIn('夢子', name_table.load_memory().translations())

    def test_review_survives_unrelated_box_renumbering_but_tracks_each_occurrence(self) -> None:
        folder = self.chapter('增删框', (('1.png', 'お客さんですか', '是客人吗'), ('1.png', '夢子ちゃんが来た', '梦子酱来了'),
                                        ('1.png', '夢子は元気だ', '梦子很精神')))
        _, lines, names, _ = name_table.read_names(folder)
        name_table.confirm_names(folder, folder.name, lines, names, {}, {}, set(), reviewed={'夢子'})
        path = folder / 'imgtrans_增删框.json'
        project = launch.read(path)
        other, first, second = project['pages']['1.png']
        for case, boxes, expected in (
                ('delete', [first, second], 0),
                ('insert', [other, other, first, second], 0),
                ('reorder', [second, first, other], 0),
                ('duplicate', [other, first, second, first], 1),
                ('punctuation', [other, first, dict(second, translation='梦子很精神！')], 1)):
            with self.subTest(case=case):
                project['pages']['1.png'] = boxes
                launch.write(path, project)
                data, previous = read_chapter_names(folder)
                self.assertEqual(name_table.undecided_names(data[1], data[2], previous), expected)

    def test_original_batch_44_review_is_read_only_until_save_then_survives_renumbering(self) -> None:
        folder = self.chapter('旧记录', (('1.png', 'お客さんですか', '是客人吗'), ('1.png', '夢子ちゃんが来た', '梦子酱来了'),
                                         ('1.png', '夢子は元気だ', '梦子很精神')))
        side = folder / recovery.FILE
        # Batch 44 included box numbers 2 and 3 in this chapter's stamp.
        stamp = '53da4e02c2b81bebae89d46cf6a5f5521b48e2c91b5ee53a4e8f120a1f6595b5'
        launch.write(side, {'pages': [], 'notes': {}, 'reviewed_names': {'夢子': stamp}})
        before = side.read_bytes()
        _, lines, names, _ = name_table.read_names(folder)
        self.assertTrue(self.found(folder)['夢子'].reviewed)
        self.assertEqual(side.read_bytes(), before)
        name_table.confirm_names(folder, folder.name, lines, names, {'美久': '美久'}, {'美久': 2}, set())
        self.assertNotEqual(launch.read(side)['reviewed_names']['夢子'], stamp)
        path = folder / 'imgtrans_旧记录.json'
        project = launch.read(path)
        project['pages']['1.png'].pop(0)
        launch.write(path, project)
        self.assertTrue(self.found(folder)['夢子'].reviewed)

    def test_review_matches_only_this_chapter_and_the_dialogue_seen_before_save(self) -> None:
        text = (('1.png', '夢子ちゃんが来た', '梦子酱来了'), ('1.png', 'お客さんですか', '是客人吗'),
                ('1.png', '夢子は元気だ', '梦子很精神'))
        folder = self.chapter('甲', text)
        other = self.chapter('乙', text)
        _, lines, names, _ = name_table.read_names(folder)
        path = folder / 'imgtrans_甲.json'
        data = launch.read(path)
        boxes = data['pages']['1.png']
        boxes[0]['translation'] = '有人改了'
        launch.write(path, data)
        name_table.confirm_names(folder, '甲', lines, names, {}, {}, set(), reviewed={'夢子'})

        def pending(chapter: Path) -> set[str]:
            (_, saved, found, _), previous = read_chapter_names(chapter)
            return {n.ja for n in found if name_table.needs_confirmation(saved, n, previous)}

        self.assertEqual(pending(folder), {'夢子'})
        boxes[0].update(translation=text[0][2], rich_text='字体和颜色变了')
        boxes[1]['translation'] = '和名字无关'
        launch.write(path, data)
        self.assertFalse(pending(folder))
        self.assertEqual(pending(other), {'夢子'})
        boxes.append({'text': ['ミヤマさん'], 'translation': '她好呀'})
        launch.write(path, data)
        self.assertEqual(pending(folder), {'ミヤマ'})
        boxes[0]['text'] = ['夢子ちゃんが来たよ']
        launch.write(path, data)
        self.assertEqual(pending(folder), {'夢子', 'ミヤマ'})
        boxes[0]['text'] = [text[0][1]]
        launch.write(path, data)
        name_table.save_memory(name_table.Memory([name_table.Person({'夢子': '由梅子'})]))
        self.assertEqual(pending(folder), {'夢子', 'ミヤマ'})

    def test_review_uses_approved_retranslation_but_rolls_back_on_project_failure(self) -> None:
        data, previous = read_chapter_names(self.folder)
        lines, names = data[1:3]
        target = {'宇佐美': '宇佐美'}
        rows = name_table.build_preview(lines, names, target, previous=previous, include_matches=True)
        key = ('1.png', 4)
        changes = dict(shown=rows, approved={key}, rewritten={key: '这是宇佐美未来小姐'}, reviewed={'みく'})
        person = next(n.person for n in names if n.ja == '宇佐美')
        args = (self.folder, '第1话', lines, names, target, {'宇佐美': person}, set())
        recovery.record_name_work(self.folder, ['2.png'], [], {})
        side = self.folder / recovery.FILE
        before = side.read_bytes()
        with mock.patch.object(name_table, '_backup_for_commit', side_effect=OSError('写入失败')):
            with self.assertRaisesRegex(OSError, '写入失败'):
                name_table.confirm_names(*args, **changes)
        self.assertEqual(side.read_bytes(), before)
        self.assertFalse(self.names_file.exists() or (self.folder / '术语表.txt').exists())
        self.assertFalse(self.found(self.folder)['みく'].reviewed)
        outcome = name_table.confirm_names(*args, **changes)
        self.assertEqual(outcome.sentences, 1)
        self.assertEqual(recovery.pending_name_pages(self.folder), {'1.png', '2.png'})
        self.assertTrue(self.found(self.folder)['みく'].reviewed)

    def test_later_approved_edit_preserves_the_review_of_another_name_in_that_box(self) -> None:
        _, lines, names, _ = name_table.read_names(self.folder)
        name_table.confirm_names(self.folder, '第1话', lines, names, {}, {}, set(), reviewed={'みく'})
        data, previous = read_chapter_names(self.folder)
        ctrl = self.controller(self.folder, data, previous)
        key = ('1.png', 4)

        def revise(dialog: NamesTable) -> int:
            self.assertNotIn('みく', dialog.undecided)
            dialog.next_button.click()
            dialog.rerun_buttons[key].click()
            dialog.show_retranslation(*key, '这位是宇佐美未来小姐')
            dialog.save_button.click()
            return dialog.result()

        with mock.patch.object(NamesTable, 'exec', revise), mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
            PortableChapter.open_names(ctrl)
        self.assertEqual(ctrl._start_task.call_args.args[0]().sentences, 1)
        data, previous = read_chapter_names(self.folder)
        self.assertEqual(name_table.undecided_names(data[1], data[2], previous), 0)
        self.assertNotIn('みく', name_table.load_memory().translations())

    def test_invalid_confirmation_does_not_hide_a_name_or_block_delivery(self) -> None:
        _, lines, names, _ = name_table.read_names(self.folder)
        name_table.confirm_names(self.folder, '本章', lines, names, {}, {}, set(), reviewed={'夢子', 'みく'})
        path = self.folder / recovery.FILE
        contents = launch.read(path)
        contents['reviewed_names']['夢子'] = []
        contents['pages'] = ['2.png']
        launch.write(path, contents)
        before = path.read_bytes()
        with self.assertLogs('name_recovery', 'WARNING'):
            state = recovery.read_name_work(self.folder)
            found = self.found(self.folder)
        self.assertFalse(state.problem)
        self.assertEqual(state.data['pages'], ['2.png'])
        self.assertFalse(found['夢子'].reviewed)
        self.assertTrue(found['みく'].reviewed)
        self.assertEqual(path.read_bytes(), before)

    def test_reopening_after_partial_confirmation_submits_the_exact_displayed_box(self) -> None:
        folder = self.chapter('重开', (('1.png', '夢子、こっち', '梦子，这边。'), ('1.png', '夢子はどこ', '梦子在哪？'),
                                      ('1.png', '夢子ちゃんだね', '是梦子酱。'), ('1.png', '夢子またね', '明天见。')))
        chosen = {'夢子': '由梅子'}
        _, lines, names, _ = name_table.read_names(folder)
        name_table.confirm_names(folder, folder.name, lines, names, chosen, {'夢子': 1}, set(),
                                 approved=frozenset([('1.png', 1), ('1.png', 2)]))
        data, previous = read_chapter_names(folder)
        ctrl = self.controller(folder, data, previous)

        def choose_one(table: NamesTable) -> int:
            table.accept()
            rows = self.sentence_rows(table)
            self.assertEqual(list(rows), [('1.png', 3), ('1.png', 4)])
            edit, lock = (table.sentences.item(rows[key], PICK) for key in rows)
            self.assertTrue(edit.flags() & Qt.ItemFlag.ItemIsUserCheckable)
            self.assertFalse(lock.flags() & Qt.ItemFlag.ItemIsUserCheckable)
            self.assertEqual(table.sentences.item(rows[('1.png', 3)], CHANGE).text(), '是梦子酱。\n→ 是由梅子酱。')
            self.assertEqual(edit.checkState(), Qt.CheckState.Unchecked)
            edit.setCheckState(Qt.CheckState.Checked)
            table.accept()
            return table.result()

        with mock.patch.object(NamesTable, 'exec', new=choose_one), \
                mock.patch('ballontranslator.ui.portable_chapter_ui.BusyNote'):
            PortableChapter.open_names(ctrl)
        outcome = ctrl._start_task.call_args.args[0]()
        self.assertEqual(outcome.sentences, 1)
        self.assertEqual(self.translations(folder), ['由梅子，这边。', '由梅子在哪？', '是由梅子酱。', '明天见。'])
        self.assertEqual(set(read_chapter_names(folder)[1]), {('1.png', 4)})

    def test_broken_optional_note_does_not_hide_pending_export(self) -> None:
        data = {"pages": ["1.png"], "notes": {"1.png": [None]}}
        launch.write(self.folder / recovery.FILE, data)
        pages, _ = launch.checked_project(self.folder)
        with self.assertLogs('name_recovery', 'WARNING'):
            self.assertEqual(recovery.name_review(self.folder, pages), ({"1.png"}, {}))
        self.assertEqual(launch.read(self.folder / recovery.FILE), data)

    def test_restart_skips_stale_exports_then_delivers_and_keeps_declined_box_notes(self) -> None:
        pages, _ = launch.checked_project(self.folder)
        cfg = {'imgsave_ext': '.png', 'intermediate_imgsave_ext': '.png'}
        output = self.base / 'out'
        output.mkdir()
        images = self.folder / 'result'
        images.mkdir()
        (images / '1.png').write_bytes(b'outdated')
        (output / '1.png').write_bytes(b'previous')
        recovery.record_name_work(self.folder, ['1.png'], [('1.png', 2, '夢子', '由梅子')], pages)
        # A fresh chapter status and library export reconstruct their state entirely from disk.
        with mock.patch.object(launch, 'chapter_output', return_value=output):
            status = launch.chapter_status(self.folder, cfg)
            self.assertIn(('1.png', 0, recovery.WAITING), status['checks'])
            self.assertEqual(status['name_renders'], ['1.png'])
            self.assertEqual(launch.export_results(self.folder, cfg), 0)
            self.assertEqual((output / '1.png').read_bytes(), b'previous')
            (images / '1.png').write_bytes(b'fresh')
            with mock.patch.object(launch.shutil, 'copy2', side_effect=OSError('磁盘已满')):
                with self.assertRaises(OSError):
                    PortableChapter.export_name_pages(self.folder, cfg, {'1.png'})
            self.assertEqual(recovery.pending_name_pages(self.folder), {'1.png'})
            PortableChapter.export_name_pages(self.folder, cfg, {'1.png'})
        self.assertEqual((output / '1.png').read_bytes(), b'fresh')
        self.assertFalse(recovery.pending_name_pages(self.folder))
        self.assertTrue(recovery.name_review(self.folder, pages)[1]['1.png'])
        pages['1.png'][1]['translation'] = '手动校对后'
        self.assertFalse(recovery.name_review(self.folder, pages)[1])

    def test_unfinished_pages_wait_for_the_pipeline_and_handmade_results_can_be_exported(self) -> None:
        cfg = {'imgsave_ext': '.png'}
        project = self.folder / f'imgtrans_{self.folder.name}.json'
        data = launch.read(project)
        for state in data['image_info'].values():
            state['finish_code'] = 11
        launch.write(project, data)
        result = self.folder / 'result'
        result.mkdir()
        (result / '1.png').write_bytes(b'manual page')
        _, lines, names, _ = name_table.read_names(self.folder)
        out = name_table.confirm_names(self.folder, 'test', lines, names, {'夢子': '由梅子'}, {'夢子': 1}, set(),
                                       approved=frozenset((l.page, l.box) for l in lines))
        self.assertEqual((out.pages, out.unfinished), (['1.png'], 1))
        self.assertEqual(recovery.pending_name_pages(self.folder), {'1.png'})
        with mock.patch.object(launch, 'chapter_output', return_value=self.base / 'out'):
            PortableChapter.export_name_pages(self.folder, cfg, {'1.png'})
        self.assertEqual((self.base / 'out' / '1.png').read_bytes(), b'manual page')
        self.assertFalse((self.base / 'out' / '2.png').exists())
