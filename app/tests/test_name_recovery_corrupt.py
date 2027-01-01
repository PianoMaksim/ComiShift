"""Recovery of optional name records must keep both a usable chapter and safe exports."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

if __package__:
    from .test_name_table import ChapterCase
else:
    from test_name_table import ChapterCase
from PIL import Image
from qtpy.QtCore import QEventLoop, QObject, QTimer, Qt
from qtpy.QtGui import QFont, QFontDatabase
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMessageBox, QPushButton, QWidget

import launch
import name_recovery as recovery
from ballontranslator.ui.portable_chapter_ui import PortableChapter
from ballontranslator.ui.portable_workspace import BADGE_ROLE, PAGE_ROLE, THEMES, WORKBENCH_STYLE, ChapterDetail, ChapterRow


class CorruptNameRecordsTests(ChapterCase):
    config = {'imgsave_ext': '.png'}

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        super().setUp()
        self.side = self.folder / recovery.FILE
        self.result = self.folder / 'result'
        self.result.mkdir()
        self.output = self.base / 'out'
        self.output.mkdir()
        patch = mock.patch.object(launch, 'chapter_output', return_value=self.output)
        patch.start()
        self.addCleanup(patch.stop)

    def picture(self, directory: Path, page: str, colour: str) -> None:
        Image.new('RGB', (20, 30), colour).save(directory / page)

    def test_accept_original_keeps_proof_and_only_silences_that_name_and_dialogue(self) -> None:
        project, _ = launch.checked_project(self.folder)
        first = ('1.png', 4, '宇佐美', '宇佐见')
        other = ('1.png', 4, 'みく', '美久')
        proof = {'hits': [[1, '宇佐美']]}
        recovery.record_name_work(self.folder, ['2.png'], [first, other], project, evidence={first: proof})
        recovery.record_name_work(self.folder, [], [], project, accepted=iter([first]))
        records = recovery.deferred_name_records(self.folder, project)[first[:2]]
        self.assertIs(records[first[2:]]['accepted'], True)
        self.assertEqual(records[first[2:]]['proof'], proof)
        self.assertNotIn('accepted', records[other[2:]])
        self.assertEqual(recovery.unchanged_name_choices(self.folder, project), {other[:2]: {other[2:]}})
        self.assertEqual(recovery.name_review(self.folder, project),
                         ({'2.png'}, {'1.png': [(4, '人名没改：みく → 美久')]}))
        recovery.record_name_work(self.folder, [], [], project, resolved=[other[:3]])
        self.assertEqual(recovery.name_review(self.folder, project), ({'2.png'}, {}))
        self.assertEqual(recovery.unchanged_name_choices(self.folder, project), {})
        recovery.finish_name_pages(self.folder, ['2.png'])
        self.assertIn(first[2:], recovery.deferred_name_records(self.folder, project)[first[:2]])
        for key, changed in (('text', ['新しい原文']), ('translation', '改过的译文')):
            with self.subTest(key=key), mock.patch.dict(project['1.png'][3], {key: changed}):
                self.assertEqual(recovery.deferred_name_records(self.folder, project), {})

    def test_changed_target_reopens_review_and_does_not_reuse_the_old_proof(self) -> None:
        project, _ = launch.checked_project(self.folder)
        first = ('1.png', 1, '夢子', '由梅子')
        next_target = (*first[:3], '梦子')
        proof = {'hits': [[0, '梦子']]}
        recovery.record_name_work(self.folder, ['1.png'], [], project, accepted=[first], evidence={first: proof})
        self.assertEqual(recovery.deferred_name_records(self.folder, project)[first[:2]][first[2:]]['proof'], proof)
        recovery.record_name_work(self.folder, [], [next_target], project)
        records = recovery.deferred_name_records(self.folder, project)[first[:2]]
        self.assertEqual(set(records), {next_target[2:]})
        self.assertNotIn('proof', records[next_target[2:]])
        self.assertEqual(recovery.unchanged_name_choices(self.folder, project), {first[:2]: {next_target[2:]}})
        recovery.record_name_work(self.folder, [], [], project, accepted=[next_target])
        recovery.record_name_work(self.folder, [], [], project, resolved=[first[:3]])
        self.assertEqual(recovery.deferred_name_records(self.folder, project), {})
        self.assertEqual(recovery.pending_name_pages(self.folder), {'1.png'})

    def test_invalid_acceptance_keeps_the_reminder_and_requires_explicit_repair(self) -> None:
        project, _ = launch.checked_project(self.folder)
        first = ('1.png', 1, '夢子', '由梅子')
        recovery.record_name_work(self.folder, ['1.png'], [first], project)
        data = launch.read(self.side)
        for bad in (1, 'true', None, []):
            with self.subTest(bad=bad):
                data['notes']['1.png'][0]['accepted'] = bad
                launch.write(self.side, data)
                before = self.side.read_bytes()
                state = recovery.read_name_work(self.folder)
                self.assertTrue(state.problem)
                self.assertFalse(state.unknown_pages)
                self.assertEqual(recovery.unchanged_name_choices(self.folder, project, state=state),
                                 {first[:2]: {first[2:]}})
                with self.assertRaises(ValueError):
                    recovery.record_name_work(self.folder, [], [], project, accepted=[first])
                self.assertEqual(self.side.read_bytes(), before)
                backup = recovery.repair_name_work(self.folder, [])
                self.assertEqual(backup.read_bytes(), before)
                self.assertEqual(recovery.name_review(self.folder, project),
                                 ({'1.png'}, {'1.png': [(1, '人名没改：夢子 → 由梅子')]}))

    def test_truncated_record_blocks_stale_exports_and_recovers_without_touching_text(self) -> None:
        # A finished page and a page with no result that never reached the final stage.
        project = self.folder / f'imgtrans_{self.folder.name}.json'
        data = launch.read(project)
        data['image_info']['2.png']['finish_code'] = 11
        launch.write(project, data)
        before = project.read_bytes()
        self.side.write_bytes(b'{"pages":["1.png"')
        broken = self.side.read_bytes()
        self.picture(self.result, '1.png', 'red')
        self.picture(self.output, '1.png', 'blue')
        previous = (self.output / '1.png').read_bytes()
        status = launch.chapter_status(self.folder, self.config)
        self.assertIn('name_warning', status)
        self.assertEqual(status['pages'], 2)
        self.assertEqual(launch.export_results(self.folder, self.config), 0)
        with self.assertRaisesRegex(ValueError, '更新译图'):
            PortableChapter.export_name_pages(self.folder, self.config, {'1.png'})
        self.assertEqual((self.output / '1.png').read_bytes(), previous)
        for write in (
            lambda: recovery.record_name_work(self.folder, ['2.png'], [], {}),
            lambda: recovery.finish_name_pages(self.folder, ['1.png']),
            lambda: PortableChapter.prepare_name_retry(self.folder, False),
        ):
            with self.assertRaises(ValueError):
                write()
            self.assertEqual(self.side.read_bytes(), broken)
        pages, backup = PortableChapter.prepare_name_retry(self.folder, True)
        self.assertEqual(pages, ['1.png'])
        self.assertEqual(backup.read_bytes(), broken)
        self.assertEqual(launch.export_results(self.folder, self.config), 0)
        self.picture(self.result, '1.png', 'green')
        PortableChapter.export_name_pages(self.folder, self.config, set(pages))
        with Image.open(self.output / '1.png') as result:
            self.assertEqual(result.getpixel((0, 0)), (0, 128, 0))
        self.assertFalse((self.output / '2.png').exists())
        self.assertEqual(project.read_bytes(), before)
        self.assertNotIn('name_warning', launch.chapter_status(self.folder, self.config))
        self.assertFalse(recovery.pending_name_pages(self.folder))

    def test_partially_broken_notes_keep_valid_reminders_and_known_safe_pages(self) -> None:
        project, _ = launch.checked_project(self.folder)
        recovery.record_name_work(self.folder, ['1.png'], [('1.png', 1, '夢子', '由梅子')], project)
        data = launch.read(self.side)
        data['notes']['1.png'].append(None)
        self.side.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
        before = self.side.read_bytes()
        for page in project:
            self.picture(self.result, page, 'red')
        status = launch.chapter_status(self.folder, self.config)
        self.assertIn('name_warning', status)
        self.assertIn(('1.png', 1, '人名没改：夢子 → 由梅子'), status['found'])
        self.assertIn(('1.png', 0, recovery.WAITING), status['checks'])
        # A sentence left as it was and an image still to update are both the names change's.
        self.assertEqual(status['name_pages'], ['1.png'])
        self.assertEqual(launch.export_results(self.folder, self.config), 1)
        self.assertFalse((self.output / '1.png').exists())
        self.assertTrue((self.output / '2.png').is_file())
        self.assertEqual(self.side.read_bytes(), before)
        pages, backup = PortableChapter.prepare_name_retry(self.folder, True)
        self.assertEqual(backup.read_bytes(), before)
        self.assertEqual(pages, ['1.png'])
        self.assertEqual(recovery.unchanged_name_choices(self.folder, project), {('1.png', 1): {('夢子', '由梅子')}})

    def test_invalid_page_entry_requires_checking_all_results_including_manual_ones(self) -> None:
        project = self.folder / f'imgtrans_{self.folder.name}.json'
        data = launch.read(project)
        data['image_info']['2.png']['finish_code'] = 0
        launch.write(project, data)
        self.picture(self.result, '2.png', 'red')
        launch.write(self.side, {'pages': ['1.png', 0], 'notes': {}})
        self.assertTrue(recovery.read_name_work(self.folder).unknown_pages)
        self.assertEqual(PortableChapter.prepare_name_retry(self.folder, True)[0], ['1.png', '2.png'])

    def test_unreadable_record_stays_in_place_and_retry_gives_recovery_instructions(self) -> None:
        # A directory at the file's path makes opening it for reading fail on Windows and Linux.
        self.side.mkdir()
        self.picture(self.result, '1.png', 'red')
        self.assertIn('权限', launch.chapter_status(self.folder, self.config)['name_warning'])
        self.assertEqual(launch.export_results(self.folder, self.config), 0)
        with self.assertRaisesRegex(OSError, '权限'):
            PortableChapter.prepare_name_retry(self.folder, True)
        self.assertTrue(self.side.is_dir())
        self.assertFalse((self.output / '1.png').exists())

    def test_archived_page_is_only_pending_if_it_had_a_finished_or_handmade_result(self) -> None:
        from page_archive import archive_pages, restore_batch

        project = self.folder / f'imgtrans_{self.folder.name}.json'
        data = launch.read(project)
        for info in data['image_info'].values():
            info['finish_code'] = 0
        launch.write(project, data)
        self.picture(self.result, '1.png', 'red')
        batch = archive_pages(self.folder, ['1.png', '2.png'], self.folder.parent)
        self.side.write_bytes(b'{')
        pages, backup = PortableChapter.prepare_name_retry(self.folder, True)
        self.assertEqual(pages, [])
        self.assertEqual(backup.read_bytes(), b'{')
        restore_batch(self.folder, batch)
        self.assertEqual(PortableChapter.prepare_name_retry(self.folder, False), (['1.png'], None))

    def test_cancel_repair_does_not_start_work_or_back_up_the_file(self) -> None:
        self.side.write_bytes(b'{')
        ctrl = NS(current=self.folder, ui=NS(manual=False), blocked=lambda f: False, unavailable=lambda: False,
                  statuses={self.folder: launch.chapter_status(self.folder, self.config)}, window=None,
                  _start_task=mock.Mock())
        with mock.patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No):
            PortableChapter.retry_name_render(ctrl)
        ctrl._start_task.assert_not_called()
        self.assertEqual(self.side.read_bytes(), b'{')
        self.assertFalse(list(self.folder.glob(recovery.FILE + '.备份-*')))

    def test_chapter_warning_survives_page_marks_and_routes_to_repair_in_a_narrow_window(self) -> None:
        class Controller:
            row_state = PortableChapter.row_state
            stage_row_state = PortableChapter.stage_row_state
            refresh_detail_header = PortableChapter.refresh_detail_header
            blocked = PortableChapter.blocked
            show_chapter = PortableChapter.show_chapter

        app = QApplication.instance() or QApplication([])
        for part in (self.result, self.folder / 'mask', self.folder / 'inpainted'):
            part.mkdir(exist_ok=True)
            for page in ('1.png', '2.png'):
                self.picture(part, page, 'white')
        for page in ('1.png', '2.png'):
            launch.mark_page(self.folder, page, {'done': True, 'seen': []})
        detail = ChapterDetail(None)
        font_file = Path(__file__).resolve().parents[1] / 'fonts' / 'NotoSansCJKsc-Regular.otf'
        font_id = QFontDatabase.addApplicationFont(str(font_file))
        self.addCleanup(QFontDatabase.removeApplicationFont, font_id)
        detail.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0], 10))
        row = ChapterRow('第1话', '', None)
        self.addCleanup(row.deleteLater)
        self.addCleanup(detail.deleteLater)
        self.addCleanup(detail.stop_loading)
        ctrl = Controller()
        ctrl.current = self.folder
        ctrl.names, ctrl.names_reading = (self.folder,), None
        ctrl.queue = NS(running=None, waiting=[], errors={}, position=lambda folder: None)
        ctrl.ui = NS(detail=detail, panel=NS(rows={self.folder: row}))
        ctrl.title = lambda folder: folder.name
        opens, repairs = [], []
        detail.check_requested.connect(lambda *args: opens.append(args))
        detail.name_retry_button.clicked.connect(lambda: repairs.append(True))

        def refresh() -> dict:
            status = launch.chapter_status(self.folder, self.config)
            ctrl.statuses = {self.folder: status}
            row.show_state(*ctrl.row_state(self.folder))
            ctrl.show_chapter(self.folder, '2.png')
            app.processEvents()
            return status

        detail.setObjectName('CrimsonWorkbench')
        for raw, message, dark in ((b'{', '已暂停导出译图', False),
                                   (b'{"pages":[],"notes":{"1.png":[null]}}', '部分人名提示丢失', True)):
            detail.setStyleSheet(WORKBENCH_STYLE.format(**THEMES[dark]))
            self.side.write_bytes(raw)
            status = refresh()
            self.assertEqual((status['review'], status['checks']), ([], []))
            self.assertEqual(ctrl.row_state(self.folder)[0], 'review')
            self.assertIn(message, row.meta.full)
            detail.show()
            for width in (1060, 680, 1000):
                detail.resize(width, 600)
                app.processEvents()
                notice = detail.checks.item(0)
                self.assertTrue(detail.checks_panel.isVisible())
                self.assertEqual(detail.checks_title.text(), '需检查 · 整章 1 项')
                self.assertIn(message, notice.text())
                self.assertIsNone(notice.data(PAGE_ROLE))
                self.assertEqual(detail.checks.count(), 1)
                # Both the explanation and the action fit; horizontal scrolling is never needed.
                rect = detail.checks.visualItemRect(notice)
                self.assertTrue(detail.checks.viewport().rect().contains(rect.center()))
                self.assertGreaterEqual(rect.height(), 2 * detail.checks.fontMetrics().height())
                self.assertTrue(detail.mark.done.isChecked())
                self.assertTrue(all(not item.data(BADGE_ROLE) for item in detail.items.values()))
                if width == 680:
                    self.assertGreaterEqual(detail.checks_panel.geometry().top(), detail.source.geometry().bottom())
                QTest.mouseClick(detail.checks.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
            self.assertEqual(detail.current_page(), '2.png')
        self.assertEqual((len(repairs), opens), (6, []))
        ctrl.queue.waiting = [self.folder]
        ctrl.refresh_detail_header()
        notice = detail.checks.item(0)
        self.assertIn('暂停队列', notice.text())
        self.assertFalse(notice.flags() & Qt.ItemFlag.ItemIsEnabled)
        ctrl.queue.waiting = []
        PortableChapter.prepare_name_retry(self.folder, True)
        refresh()
        self.assertEqual(ctrl.row_state(self.folder)[0], 'done')
        self.assertFalse(detail.checks_panel.isVisible())

    def test_retry_button_confirms_then_hands_recovered_work_back_to_the_editor(self) -> None:
        class Controller(QObject):
            retry = PortableChapter.retry_name_render
            prepare_name_retry = staticmethod(PortableChapter.prepare_name_retry)
            _start_task = PortableChapter._start_task
            _take_task = PortableChapter._take_task
            on_name_retry_ready = PortableChapter.on_name_retry_ready

            def start_name_render(self, folder, outcome) -> None:
                self.recovered = (folder, outcome.pages)
                self.names_note.finish()
                self.loop.quit()

        app = QApplication.instance() or QApplication([])
        self.side.write_bytes(b'{')
        ctrl = Controller()
        ctrl.tasks, ctrl.loop, ctrl.recovered = set(), QEventLoop(), None
        ctrl.current, ctrl.window = self.folder, QWidget()
        ctrl.statuses = {self.folder: launch.chapter_status(self.folder, self.config)}
        ctrl.blocked, ctrl.unavailable = lambda folder: False, lambda: False
        ctrl.ui = NS(manual=False, notify=mock.Mock())
        button = QPushButton('更新译图', ctrl.window)
        button.clicked.connect(ctrl.retry)
        ctrl.window.show()
        timer = QTimer(ctrl)
        timer.setSingleShot(True)
        timer.timeout.connect(ctrl.loop.quit)

        def confirm() -> None:
            modal = app.activeModalWidget()
            if isinstance(modal, QMessageBox):
                modal.button(QMessageBox.StandardButton.Yes).click()

        try:
            timer.start(5000)
            QTimer.singleShot(0, button.click)
            QTimer.singleShot(0, confirm)
            ctrl.loop.exec()
            self.assertEqual(ctrl.recovered, (self.folder, ['1.png', '2.png']))
            self.assertFalse(ctrl.tasks)
            self.assertTrue(ctrl.ui.notify.called)
            self.assertEqual(next(self.folder.glob(recovery.FILE + '.备份-*')).read_bytes(), b'{')
        finally:
            timer.stop()
            ctrl.window.close()
            ctrl.window.deleteLater()
