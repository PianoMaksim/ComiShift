"""Chapter library, background queue and page edits of the portable editor.

The workbench lists every imported chapter. Queued chapters run in headless
processes, so the editor only ever loads a chapter for 精修, always from disk.
"""
import os
import sys
from functools import partial
from pathlib import Path
from threading import Event
from typing import Callable, Optional, Union

from qtpy.QtCore import QEvent, QEventLoop, QObject, QTimer, QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import QApplication, QCheckBox, QFileDialog, QInputDialog, QMenu, QMessageBox

from ballontranslator.utils.config import RunStatus, pcfg
from ballontranslator.utils.shared import PORTABLE_APP_NAME
from .names_table import BusyNote, Decision, NamesTable
from .portable_queue import ChapterQueue, SentenceRerun, Task
from .portable_workspace import THEMES, PortableWorkspace

# The isolated embedded Python does not read PYTHONPATH.
sys.path.insert(0, os.environ['BT_PORTABLE_TOOLS'])
import chapter_list
import name_table
from name_recovery import FILE as NAME_WORK_FILE, finish_name_pages, name_review, read_name_work, repair_name_work
from chapter_list import ChapterList, DropInfo, Row, drop_info
from chapter_rerun import create_rerun
from launch import (ARCHIVES, IMPORTABLE, MARKER, OUTPUT, PROJECTS, STAGES, ChapterScan, OutputClaims, chapter_export_files, chapter_output, chapter_status,
                    checked_project, delete_chapters, export_results, image_files, import_inputs,
                    layout_review, mark_page, name_render_candidates, open_places, pending, purge_removed_pages,
                    pending_text_checks, result_available, retire_stage_acknowledgements,
                    toggled_mark, translation_problem, verify_text)
from page_archive import archive_pages, archived_images, restore_batch


def read_chapter_names(folder: Path) -> tuple:
    pages, _ = checked_project(folder)
    state = read_name_work(folder)
    return (name_table.read_names(folder, pages=pages, state=state),
            name_table.read_preview_records(folder, pages, state=state))


def current_name_places(folder: Path, page: str, items) -> list[tuple[int, str]]:
    if not (folder / NAME_WORK_FILE).is_file():
        return []
    blocks = [{'text': item.blk.text, 'translation': item.toPlainText()} for item in items]
    return name_review(folder, {page: blocks})[1].get(page, [])

Status = Union[dict, str]
# Row states the ▶ button and 全部开始 put in the queue.
STARTABLE = ('idle', 'paused', 'error', 'resume')


def chapter_action_label(state: str, status: Optional[Status]) -> str:
    """Label the current chapter's queue action, including a retry after a failed run.

    >>> chapter_action_label('error', {'resume': ['003.jpg']})
    '继续补跑 1 页'
    """
    if state in ('resume', 'error') and isinstance(status, dict) and status['resume']:
        return f'继续补跑 {len(status["resume"])} 页'
    return {'idle': '开始翻译', 'paused': '继续翻译', 'error': '重试本章',
            'queued': '取消排队', 'running': '暂停本章'}.get(state, '')


def prepare_rerun(folder: Path, config: dict, *, from_scratch: bool) -> tuple[Path, Status]:
    """Read just the new chapter before queueing it, without re-exporting the library."""
    copy = create_rerun(folder, config, from_scratch=from_scratch)
    try:
        return copy, chapter_status(copy, config)
    except Exception as error:
        # The copy already exists. Show it even if reading its status failed.
        return copy, str(error)


def load_chapters() -> tuple[ChapterList, list[str], bool]:
    """The chapter list, notes for the user, and whether changes to it may be saved.

    A list that cannot be read or rebuilt still shows the library, but is not
    overwritten, so a passing disk error never replaces it.
    """
    try:
        chapters, notes = chapter_list.load()
        return chapters, notes, True
    except Exception as error:
        return chapter_list.migrate(), [f'章节列表读不出来（{error}）。这次先列出「工程」里的全部章节，列表的改动不会保存。'], False


def scan_chapters(config: dict, busy: set[Path], folders: list[Path]) -> tuple[dict[Path, Status], list[Path]]:
    """Derive each listed chapter's state from its files; a broken one reports its error.

    Also returns the chapters whose folder is gone. Finished pages are copied to
    翻译结果 on the way, which also gives chapters imported before that folder
    existed their place in it. ``busy`` chapters, the running one and the one
    open in the editor, are left to their owners.
    """
    statuses, missing = {}, []
    claims = OutputClaims()
    for folder in folders:
        if folder in busy:
            continue
        if not (folder / MARKER).is_file():
            missing.append(folder)
            continue
        try:
            scan = ChapterScan(folder)
            statuses[folder] = chapter_status(folder, config, scan=scan)
        except Exception as error:
            statuses[folder] = str(error)
            continue
        try:
            export_results(folder, config, claims=claims, scan=scan)
        except Exception:
            # A locked or missing output file is reported when the chapter is next exported.
            pass
    return statuses, missing


def import_chapters(paths: list[Path], listed: list[Path]) -> tuple[list[Path], list[str], dict[Path, DropInfo]]:
    """Import a drop, and read where each imported and listed chapter came from for the list."""
    folders, errors = import_inputs(paths)
    return folders, errors, {folder: drop_info(folder) for folder in dict.fromkeys([*listed, *folders])}


INPAINT_WAIT = '正在修复…'
IMPORT_WAIT = '正在导入'


class PortableChapter(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        # Busy until the chapter list is read; drops wait for it.
        self.busy = True
        self.rendered_pages: set[str] = set()
        # The list owns rows, order and names; ``folders`` is its chapters in order.
        self.chapters = ChapterList()
        self.folders: list[Path] = []
        self.list_saving = self.list_unsaved = False
        self.list_writable = False
        self.statuses: dict[Path, Status] = {}
        self.current: Optional[Path] = None
        self.tasks: set[Task] = set()
        # Scans overlap, e.g. one after a drop and one after a page edit; only the newest is shown.
        self.scans = 0
        # The notice's 撤销 undoes the last page deletion, or the last removal from the list.
        self.undo: Optional[tuple[Path, Path]] = None
        self.list_undo: Optional[list] = None
        # Chapters to delete once the running one among them has paused, and whether with outputs.
        self.pending_delete: Optional[tuple[list[Path], dict[Path, tuple[Path, ...]]]] = None
        # The 需检查 places of the chapter open in 精修: (page, box number or 0, reason), in page order.
        self.checks: list[tuple[str, int, str]] = []
        # What the checks found before the pages' 待完成 / 已完成 marks, and those marks (see open_places).
        self.found: list[tuple[str, int, str]] = []
        self.marks: dict[str, dict] = {}
        self.check_index: Optional[int] = None
        self.pending_box = 0
        # The names of the chapter on show as name_table.read_names returns them; None until they are read.
        self.names: Optional[tuple] = None
        self.previous_choices: dict[tuple[str, int], dict[tuple[str, str], dict]] = {}
        self.names_reading: Optional[Path] = None
        self.names_task: Optional[Task] = None
        # The chapter whose names button was clicked before its names were read.
        self.names_wanted: Optional[Path] = None
        # Chapters whose names table already came up by itself since the program started.
        self.names_shown: set[Path] = set()
        # The names table on show, and a sentence being translated again until its thread ends,
        # also after the table that asked for it closed.
        self.names_dialog: Optional[NamesTable] = None
        self.names_rerun: Optional[SentenceRerun] = None
        self.names_rerun_timer = QTimer(self)
        self.names_rerun_timer.setInterval(100)
        self.names_rerun_timer.timeout.connect(self.check_name_sentence)
        # A sentence the table asked for while the inpaint brush's process gives up the GPU: start it then.
        self.names_helper_wait: Optional[Callable[[], None]] = None
        # The queue's next chapter, held until that sentence's thread has ended: (start it, give up).
        self.queue_after_rerun: Optional[tuple[Callable[[], None], Callable[[], None]]] = None
        # A names change being carried out: its note, what it changed, and the pages still to typeset again.
        self.names_note: Optional[BusyNote] = None
        self.names_outcome: Optional[name_table.Outcome] = None
        self.retypeset: list[str] = []
        self.queue = ChapterQueue(self, save_config=window.save_config, defer_for_helper=self.defer_queue_start)
        self.queue.changed.connect(self.refresh_rows)
        self.queue.progressed.connect(self.on_progress)
        self.queue.chapter_starting.connect(self.on_chapter_starting)
        self.queue.chapter_ended.connect(self.on_chapter_ended)
        self.queue.release_unconfirmed.connect(self.on_release_unconfirmed)
        self.queue.log_unavailable.connect(self.on_queue_log_unavailable)
        self.ui = ui = PortableWorkspace(self)
        ui.panel.action_clicked.connect(self.on_row_action)
        ui.panel.group_clicked.connect(self.on_group_action)
        ui.panel.toggled.connect(self.on_toggled)
        ui.panel.menu_requested.connect(self.show_menu)
        ui.panel.selection_changed.connect(self.refresh_all_button)
        ui.panel.bulk_requested.connect(self.on_bulk)
        ui.panel.list.row_moved.connect(self.on_row_moved)
        ui.panel.list.chapter_moved.connect(self.on_chapter_moved)
        ui.panel.all_button.clicked.connect(self.on_all)
        ui.panel.selected.connect(self.show_chapter)
        ui.panel.import_folder.triggered.connect(self.pick_folder)
        ui.panel.import_images.triggered.connect(self.pick_images)
        ui.detail.empty_folder.clicked.connect(self.pick_folder)
        ui.detail.empty_images.clicked.connect(self.pick_images)
        ui.detail.edit_requested.connect(self.enter_edit)
        ui.detail.check_requested.connect(self.open_check)
        ui.detail.mark_requested.connect(self.mark_listed_page)
        ui.page_mark.chosen.connect(self.mark_open_page)
        ui.prev_check.clicked.connect(self.on_prev_check)
        ui.next_check.clicked.connect(self.on_next_check)
        window.page_saved.connect(self.on_page_saved)
        ui.detail.delete_requested.connect(self.delete_page)
        ui.detail.names_button.clicked.connect(self.edit_names)
        ui.detail.name_retry_button.clicked.connect(self.retry_name_render)
        ui.detail.folder_button.clicked.connect(self.open_folder)
        ui.detail.run_button.clicked.connect(self.on_detail_action)
        ui.detail.more_button.clicked.connect(self.show_detail_menu)
        ui.panel.select_button.toggled.connect(ui.detail.more_button.setDisabled)
        ui.back_button.clicked.connect(self.leave_edit)
        ui.run_page_button.clicked.connect(self.run_page)
        ui.undo_button.clicked.connect(self.undo_delete)
        self.drop_targets = (window, window.canvas.gv.viewport(), window.pageList.viewport(),
                             ui.root, ui.panel.list.viewport(), ui.detail.thumbs.viewport())
        for target in self.drop_targets:
            target.setAcceptDrops(True)
            target.installEventFilter(self)
        window.leftBar._import_before_remembering = True
        # Connected after the editor's own handler, which switches the page first.
        window.pageList.currentItemChanged.connect(self.preselect_step)
        window.pageList.currentItemChanged.connect(self.show_check_position)
        window.module_manager.inference_blocked = self.inference_blocked
        # Quick inpaints finish before the notice would flash; slower ones say they are running.
        self.inpaint_wait = QTimer(self)
        self.inpaint_wait.setSingleShot(True)
        self.inpaint_wait.setInterval(1500)
        self.inpaint_wait.timeout.connect(self.show_inpaint_wait)
        window.module_manager.canvas_inpaint_busy.connect(self.on_inpaint_busy)
        window.module_manager.canvas_inpaint_timed_out.connect(self.on_inpaint_timed_out)
        window.module_manager.canvas_inpaint_load_timed_out.connect(self.on_inpaint_load_timed_out)
        window.module_manager.canvas_inpaint_retrying.connect(self.on_inpaint_retrying)
        window.module_manager.canvas_inpaint_unapplied.connect(self.on_inpaint_unapplied)
        window.module_manager.model_load_blocked.connect(self.on_model_load_blocked)
        ui.set_editing(False)
        self._start_task(load_chapters, self.on_list_loaded)

    # ----- shared editor state -------------------------------------------------

    @property
    def translating(self) -> bool:
        return self.window.module_manager.imgtrans_thread.portable_chapter_run

    def on_inpaint_busy(self, busy: bool) -> None:
        if busy:
            self.inpaint_wait.start()
            return
        self.inpaint_wait.stop()
        if self.ui.notice.isVisible() and self.ui.notice_text.text().startswith(INPAINT_WAIT):
            self.ui.notice.hide()

    def show_inpaint_wait(self) -> None:
        manager = self.window.module_manager
        if manager.helper_inpaint_running():
            self.ui.notify(f'{INPAINT_WAIT}刚打开时的第一笔要先加载模型，多等几秒。一直没有结果的话，'
                           '会自动结束这次修补并重试一次；等待时可以照常改文字、保存和翻页。')
        else:
            self.ui.notify(f'{INPAINT_WAIT}超过 {manager.canvas_job_seconds} 秒没有结果会放弃这一笔；'
                           '等待时可以照常改文字和保存。')
        # Stay up for as long as the inpaint runs.
        self.ui.notice_timer.stop()

    def on_inpaint_retrying(self) -> None:
        # Starts like the wait notice, so it is taken down the same way when the stroke ends.
        self.ui.notify(f'{INPAINT_WAIT}刚才这一笔一直没有结果，已经结束那次修补，正在自动重试一次'
                       '（要重新加载模型，多等几秒）。等待时可以照常改文字、保存和翻页。')
        self.ui.notice_timer.stop()

    def _unapplied_stroke_note(self, request_key: str | None) -> str:
        """What the user can do about the area of a stroke that was not applied."""
        # The brush keeps its mask only while its tool stays up; the wand and
        # the rectangle tool have no mask to keep.
        if not self.window.drawingPanel.has_retained_inpaint_mask(request_key):
            return '这一处需要重新涂（或重新选取）。'
        return '这笔涂过的区域还留在画面上，下次补涂时可以一起重试，换工具或翻页会丢掉它。'

    def on_inpaint_unapplied(self, reason: str, request_key: str | None) -> None:
        kept = self._unapplied_stroke_note(request_key)
        if reason == 'retry-failed':
            self.ui.notify('这一笔没有修补上：自动重试后仍然没有结果。' + kept +
                           '已经做好的改动不受影响，可以继续改稿和保存；如果反复失败，请保存后重启。')
        elif reason == 'changed':
            self.ui.notify('这一笔没有修补上：修补一直没有结果，而等待期间这块画面被改动过（撤销或其他修改），'
                           '所以没有自动重试。' + kept)
        elif reason == 'source-changed':
            self.ui.notify('等待期间这块区域的底图或蒙版有改动，已跳过这笔修补。' + kept)
        else:
            self.ui.notify('这一笔没有修补上：卡住的修补进程没能结束，暂时不能再修补。' + kept +
                           '改字、保存和翻页不受影响；请保存后重启。')

    def on_inpaint_timed_out(self, seconds: int, request_key: str | None) -> None:
        self.ui.notify(f'修复等待 {seconds} 秒仍无结果，已放弃这一笔。{self._unapplied_stroke_note(request_key)}'
                       '如果再次超时，请保存后重启编辑器。')

    def on_inpaint_load_timed_out(self, seconds: int) -> None:
        self.ui.notify(f'修补模型 {seconds} 秒还没有加载好，这一笔没有修补上，已放弃。'
                       '请先保存，然后重启编辑器；重启前不要再用修补画笔或重跑本页。')

    def on_model_load_blocked(self) -> None:
        self.ui.notify('刚才那次模型加载还卡着没有结束，现在再加载模型会一起卡住，所以这次操作没有执行。'
                       '改字、保存和关闭不受影响；请先保存，然后重启编辑器。')

    def unavailable(self) -> bool:
        # A brush stroke in the helper process holds these actions back as one on the worker thread does.
        return self._models_running() or self.window.module_manager.helper_inpaint_running()

    def _models_running(self) -> bool:
        manager = self.window.module_manager
        return self.busy or manager.imgtrans_thread.isRunning() or manager._module_preparation_running()

    def defer_queue_start(self, on_ready: Callable[[], None], on_blocked: Callable[[], None]) -> bool:
        """Return False if the queue's next chapter may start now; otherwise start or give it up later.

        A sentence of a closed names table may still be with the model: the chapter
        waits for its thread to end, then for the inpaint helper as before.
        """
        if self.names_rerun is not None:
            self.queue_after_rerun = on_ready, on_blocked
            return True
        return self.window.module_manager.defer_for_inpaint_helper(on_ready, on_blocked)

    def inference_blocked(self) -> bool:
        """Refuse editor-side model work while a queued chapter's process holds the GPU.

        Text edits stay available; box OCR/translation and the inpaint brush
        would load a second set of models next to the stage process. A sentence
        of a closed names table still being translated holds it as well.
        """
        if self.names_rerun_busy('精修'):
            return True
        if not self.queue.active:
            return False
        QMessageBox.information(self.window, '精修', '后台正在翻译其他章节，显卡被占用。\n'
                                '识别、翻译和修补画笔要等队列跑完，或点「全部暂停」后再用；改文字、移动文字框不受影响。')
        return True

    def names_rerun_busy(self, title: str) -> bool:
        """Say so and return True while a sentence of a closed names table is still being translated."""
        if self.names_rerun is None:
            return False
        QMessageBox.information(self.window, title, '人名表的重翻还没停下来，显卡还被占用。\n'
                                '过几秒再试；改文字、移动文字框不受影响。')
        return True

    def _save_edits(self) -> bool:
        w = self.window
        w.st_manager.formatpanel.resolve_text_transform_edits_for_save()
        return w.conditional_save() and self._finish_saves()

    def _finish_saves(self) -> bool:
        writer = self.window.imsave_thread
        if not writer.wait_for_saves(self.window):
            return False
        folder = self.window.imgtrans_proj.directory
        failed = [path for path in writer.failed_paths if folder and Path(path).is_relative_to(folder)]
        if failed:
            raise OSError('图片保存失败：' + failed[0])
        return True

    def save_before_switch(self) -> bool:
        try:
            return self._save_edits()
        except Exception as error:
            QMessageBox.warning(self.window, '保存工程', str(error))
            return False

    def close_allowed(self) -> bool:
        """Ask before closing over a running queue; stop it and all workers on yes."""
        # A stroke in the helper process does not keep the window open: closing ends that process.
        if self._models_running():
            return False
        if self.queue.active:
            answer = QMessageBox.question(
                self.window, f'关闭 {PORTABLE_APP_NAME}',
                '翻译队列还在运行。关闭后当前章节会暂停，已完成的页面会保留；排队中的章节下次需要重新点开始。\n\n确定关闭吗？')
            if answer != QMessageBox.StandardButton.Yes:
                return False
        self.queue.shutdown()
        for task in list(self.tasks):
            task.wait()
        # A sentence still being translated again is not waited for: its thread touches nothing of the window.
        self.names_rerun_timer.stop()
        if self.names_rerun is not None:
            self.names_rerun.stop.set()
        if self.list_unsaved and self.list_writable:
            # A change made while the last save was running; nothing else writes the list now.
            try:
                chapter_list.write_data(self.chapters.to_json())
            except Exception as error:
                QMessageBox.warning(self.window, '章节列表', f'章节列表没能保存：{error}')
        self.ui.detail.stop_loading()
        return True

    def ext_config(self) -> dict:
        return dict(imgsave_ext=pcfg.imgsave_ext, intermediate_imgsave_ext=pcfg.intermediate_imgsave_ext)

    def _start_task(self, action, slot) -> Task:
        task = Task(action, self)
        task.finished.connect(slot)
        self.tasks.add(task)
        task.start()
        return task

    def _take_task(self) -> Task:
        task = self.sender()
        self.tasks.discard(task)
        task.deleteLater()
        return task

    # ----- importing -----------------------------------------------------------

    def eventFilter(self, target, event) -> bool:
        if target not in self.drop_targets:
            return False
        kind = event.type()
        if kind not in (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop):
            return False
        urls = event.mimeData().urls()
        if not urls or not all(url.isLocalFile() for url in urls):
            return False
        if not self.unavailable():
            event.acceptProposedAction()
            if kind == QEvent.Type.Drop:
                self.open_inputs([url.toLocalFile() for url in urls])
        return True

    def open_startup_inputs(self) -> None:
        import json
        self.open_inputs(json.loads(os.environ.pop('BT_PORTABLE_INPUTS')))

    def pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self.window, '选择漫画文件夹')
        if folder:
            self.open_inputs([folder])

    def pick_images(self) -> None:
        patterns = ' '.join('*' + ext for ext in sorted(IMPORTABLE))
        pages, _ = QFileDialog.getOpenFileNames(self.window, '选择漫画页面、PDF 或压缩包', '',
                                                f'漫画图片、PDF 和压缩包 ({patterns})')
        if pages:
            self.open_inputs(pages)

    def open_inputs(self, paths) -> None:
        """Import dropped folders, images, PDFs or archives, then show the first new chapter.

        Chapters already in the library are reopened rather than copied again,
        and folders from 工程 come back into the list as they were.
        """
        if self.unavailable():
            return
        paths = [Path(path) for path in paths]
        # A native project file stands for its chapter folder.
        paths = [path.parent if path.suffix.lower() == '.json' and path.is_file() else path for path in paths]
        if any(path.suffix.lower() in ARCHIVES | {'.pdf'} for path in paths):
            self.ui.notify(f'{IMPORT_WAIT}：PDF 和压缩包要先拆成图片，页数多时需要一会儿…')
        self.busy = True
        self._start_task(partial(import_chapters, paths, list(self.folders)), self.on_imported)

    def on_imported(self) -> None:
        task = self._take_task()
        self.busy = False
        if self.ui.notice_text.text().startswith(IMPORT_WAIT):
            self.ui.notice.hide()
        if task.error is not None:
            QMessageBox.warning(self.window, '导入', str(task.error))
            return
        folders, errors, infos = task.result
        if errors:
            more = f'\n…另有 {len(errors) - 10} 项' if len(errors) > 10 else ''
            QMessageBox.warning(self.window, '有些内容没有导入', '\n'.join(errors[:10]) + more)
        if not folders:
            return
        # The list may have changed during the import; chapters are placed into it as it is now.
        added = self.chapters.place(folders, lambda folder: infos.get(folder, (None, 0, None)))
        if self.ui.manual and not self.leave_edit():
            self.apply_list()
            self.rescan()
            return
        self.apply_list(folders[0])
        self.rescan()
        if len(folders) > 1:
            back = len(folders) - len(added)
            self.ui.notify(f'已加入 {len(folders)} 章' + (f'（其中 {back} 章本来就在列表里）' if back else '')
                           + '。点 ▶ 或「全部开始」翻译。')

    # ----- chapter list --------------------------------------------------------

    def on_list_loaded(self) -> None:
        task = self._take_task()
        self.busy = False
        if task.error is not None:
            QMessageBox.warning(self.window, '章节列表', f'章节列表读不出来：{task.error}')
            return
        self.chapters, notes, self.list_writable = task.result
        if notes:
            self.ui.notify(' '.join(notes))
        self.apply_list(None, save=False)
        self.rescan()
        if os.environ.get('BT_PORTABLE_INPUTS', '[]') != '[]':
            self.open_startup_inputs()

    def apply_list(self, select: Optional[Path] = None, save: bool = True) -> None:
        """Show the list after it changed and save it; ``select`` shows that chapter, opening its stack."""
        chapters = self.chapters
        self.folders = chapters.folders()
        self.statuses = {folder: self.statuses.get(folder) for folder in self.folders}
        panel = self.ui.panel
        # Rebuilding keeps the current chapter, or shows the first one when it left the list.
        panel.set_rows([(row.name, row.chapters, row.expanded) for row in chapters.rows], chapters.titles)
        if select is not None:
            panel.select(select)
        self.refresh_rows()
        if save:
            self.save_list()

    def save_list(self) -> None:
        """Write the list off the Qt thread; changes made meanwhile follow in one more write."""
        if not self.list_writable:
            return
        if self.list_saving:
            self.list_unsaved = True
            return
        self.list_saving, self.list_unsaved = True, False
        self._start_task(partial(chapter_list.write_data, self.chapters.to_json()), self.on_list_saved)

    def on_list_saved(self) -> None:
        task = self._take_task()
        self.list_saving = False
        if task.error is not None:
            # Written again with the next change, or when the window closes.
            self.list_unsaved = True
            self.ui.notify(f'章节列表暂时没能保存：{task.error}')
            return
        if self.list_unsaved:
            self.save_list()

    def on_toggled(self, number: int, expanded: bool) -> None:
        self.chapters.rows[number].expanded = expanded
        self.save_list()

    def on_row_moved(self, source: int, target: int) -> None:
        self.chapters.move_row(source, target)
        self.apply_list()

    def on_chapter_moved(self, number: int, source: int, target: int) -> None:
        self.chapters.move_chapter(number, source, target)
        self.apply_list()

    def title(self, folder: Path) -> str:
        return self.chapters.title(folder)

    def rescan(self) -> None:
        busy = {self.queue.running, self.editing_folder()} - {None}
        self.scans += 1
        task = self._start_task(partial(scan_chapters, self.ext_config(), busy, list(self.folders)), self.on_scanned)
        task.setProperty('scan', self.scans)

    def editing_folder(self) -> Optional[Path]:
        project = self.window.imgtrans_proj
        return Path(project.directory) if self.ui.manual and project.directory else None

    def on_scanned(self) -> None:
        task = self._take_task()
        if task.property('scan') != self.scans:
            return
        if task.error is not None:
            QMessageBox.warning(self.window, '读取章节', str(task.error))
            return
        statuses, missing = task.result
        for folder, status in statuses.items():
            if folder in self.statuses:
                self.statuses[folder] = status
        # A folder deleted outside the app leaves the list; the queue no longer holds it.
        missing = [folder for folder in missing
                   if folder in self.statuses and folder != self.queue.running and folder not in self.queue.waiting]
        if missing:
            self.chapters.remove(missing)
            names = '、'.join(folder.name for folder in missing[:5]) + (' 等' if len(missing) > 5 else '')
            self.ui.notify(f'有 {len(missing)} 章的文件夹已不在「工程」里，已从列表移除：{names}。')
            self.apply_list()
        else:
            self.refresh_rows()
        # Re-show the current chapter with its new state.
        self.ui.panel.select(self.current, reveal=False)

    def refresh_status(self, folder: Path) -> None:
        if folder == self.queue.running or folder not in self.statuses:
            return
        try:
            self.statuses[folder] = chapter_status(folder, self.ext_config())
        except Exception as error:
            self.statuses[folder] = str(error)

    def row_state(self, folder: Path) -> tuple[str, str, str, str, Optional[int]]:
        """State, status line, button glyph, button tip and progress of one row."""
        state, line, glyph, tip, progress = self.stage_row_state(folder)
        status = self.statuses.get(folder)
        if isinstance(status, dict) and status.get('name_check'):
            line = f'{status["name_check"]} · {line}'
            if state == 'done':
                state, tip = 'review', '整章有一项需检查'
            tip = f'{tip}\n{status["name_warning"]}'
        return state, line, glyph, tip, progress

    def stage_row_state(self, folder: Path) -> tuple[str, str, str, str, Optional[int]]:
        """The queue action stays available when a separate chapter-level issue needs attention."""
        queue = self.queue
        status = self.statuses.get(folder)
        if folder == queue.running:
            if queue.releasing_model:
                if queue.stopping:
                    line = '正在暂停，等待翻译模型卸载…'
                elif queue.index is None:
                    line = '正在准备，检查翻译模型…'
                else:
                    line = '正在释放翻译模型占用的显存…'
            elif queue.finishing_page:
                # Translation does not keep the page in progress; the other stages do.
                line = '正在停止翻译，未完成的页下次重做…' if queue.translating else '正在保存当前页，随后暂停…'
            elif queue.stopping:
                line = '正在暂停…'
            elif queue.index is None:
                line = '正在准备…'
            else:
                line = (f'第 {queue.index + 1}/{len(STAGES)} 步 · {STAGES[queue.index][1]}'
                        f' · {queue.done}/{len(queue.names)} 页')
            return ('running', line, '■', '暂停这一章（做完当前这一页再停；翻译步骤里正在翻的这一页下次重做。'
                    '已完成的页面会保留，排队的下一章接着开始）',
                    queue.progress())
        position = queue.position(folder)
        if position is not None:
            if position == 1 and queue.waiting_for_helper:
                waiting = '等待人名表的重翻停下来…' if self.queue_after_rerun is not None else '等待修补进程退出…'
                return 'queued', waiting, str(position), '点击取消排队', None
            return 'queued', f'排队中 · 第 {position} 位', str(position), '点击取消排队', None
        error = queue.errors.get(folder) or (status if isinstance(status, str) else None)
        if error:
            return 'error', '出错 · ' + error.splitlines()[0], '▶', '重新加入队列\n\n' + error, None
        if status is None:
            return 'loading', '读取中…', '…', '', None
        if not status['pages']:
            return 'empty', '空章节 · 没有页面', '▶', '这一章没有页面', None
        if status['complete']:
            review = len(status['review'])
            check = f' · {review} 页需检查' if review else ''
            if status['resume']:
                return ('resume', f'有 {len(status["resume"])} 页待补{check}', '▶',
                        '补跑这几页缺的步骤：' + '、'.join(status['resume'][:6]), None)
            if review:
                return 'review', '已完成' + check, '✓', '已完成，有页面需要检查', None
            return 'done', f'已完成 · {status["pages"]} 页', '✓', '已完成', None
        if status['started']:
            step = status['stage'] + 1
            return ('paused', f'已暂停 · 停在第 {step}/{len(STAGES)} 步', '▶', '继续翻译',
                    status['stage'] * 100 // len(STAGES))
        return 'idle', f'未开始 · {status["pages"]} 页', '▶', '加入翻译队列', None

    def group_state(self, folders: list[Path]) -> tuple[str, str, str, str, Optional[int]]:
        """State, status line, button glyph, button tip and progress of a stack of chapters."""
        queue = self.queue
        states = [self.row_state(folder) for folder in folders]
        kinds = [state[0] for state in states]
        count, done = len(folders), sum(kind in ('done', 'review') for kind in kinds)
        running = queue.running if queue.running in folders else None
        queued = [position for position in map(queue.position, folders) if position is not None]
        parts = [f'{count} 章']
        if running is not None:
            parts.append(f'正在翻 {self.title(running)}')
        elif queued:
            parts.append(f'排队中 · 第 {min(queued)} 位')
        if done:
            parts.append('全部完成' if done == count else f'完成 {done}')
        elif running is None and not queued and all(kind == 'idle' for kind in kinds):
            parts.append('未开始')
        errors = kinds.count('error')
        review = sum(1 for folder, kind in zip(folders, kinds)
                     if kind == 'review' or (isinstance(status := self.statuses.get(folder), dict)
                                             and status.get('name_check')))
        if errors:
            parts.append(f'{errors} 章出错')
        if review:
            parts.append(f'{review} 章需检查')
        line = ' · '.join(parts)
        percent = sum(100 if kind in ('done', 'review') else state[4] or 0
                      for kind, state in zip(kinds, states)) // count
        progress = percent if running is not None or 0 < percent < 100 else None
        if 'loading' in kinds:
            return 'loading', line, '…', '', progress
        if running is not None:
            return ('running', line, '■', '暂停这一摞：正在翻译的章节暂停（已完成的页面会保留），'
                    '这一摞里排队的章节取消排队', progress)
        if queued:
            return 'queued', line, str(min(queued)), '点击取消这一摞的排队', progress
        if any(kind in STARTABLE for kind in kinds):
            return 'error' if errors else 'idle', line, '▶', '把这一摞里没完成的章节按顺序加入翻译队列', progress
        if review:
            return 'review', line, '✓', '已完成，有章节需要检查', progress
        return 'done', line, '✓', '这一摞已全部完成', progress

    def refresh_rows(self) -> None:
        idle = False
        for folder, row in self.ui.panel.rows.items():
            state = self.row_state(folder)
            row.show_state(*state)
            idle = idle or state[0] in STARTABLE
        for group in self.ui.panel.groups:
            group.show_state(*self.group_state(group.folders))
        self.refresh_all_button(idle)
        self.refresh_detail_header()

    def refresh_all_button(self, idle: Optional[bool] = None) -> None:
        """全部开始 or 全部暂停; 开始所选 while chapters are being picked.

        ``idle`` says whether any listed chapter can start, when already known.
        """
        panel = self.ui.panel
        if panel.selecting:
            chosen = panel.selected_folders()
            panel.show_all_button(False, any(self.row_state(folder)[0] in STARTABLE for folder in chosen), '开始所选')
            return
        if idle is None:
            idle = any(self.row_state(folder)[0] in STARTABLE for folder in self.folders)
        # Pausing everything is offered only once nothing is left to start.
        panel.show_all_button(not idle and self.queue.active, idle or self.queue.active)

    def on_progress(self) -> None:
        running = self.queue.running
        row = self.ui.panel.rows.get(running)
        if row is not None:
            row.show_state(*self.row_state(running))
        group = self.ui.panel.group_of.get(running)
        if group is not None:
            group.show_state(*self.group_state(group.folders))
        if running == self.current:
            self.refresh_detail_header()
            # Pages of the final stage are finished as soon as their export exists.
            if self.queue.index == len(STAGES) - 1:
                self.show_chapter(running)

    def on_row_action(self, folder: Path) -> None:
        state = self.row_state(folder)[0]
        if state == 'running':
            self.queue.stop_running()
        elif state == 'queued':
            self.queue.cancel(folder)
        elif state in STARTABLE:
            self.queue.enqueue([folder])

    def on_group_action(self, folders: list[Path]) -> None:
        queue = self.queue
        if queue.running in folders or any(queue.position(folder) for folder in folders):
            for folder in folders:
                queue.cancel(folder)
            if queue.running in folders:
                queue.stop_running()
        else:
            queue.enqueue([folder for folder in folders if self.row_state(folder)[0] in STARTABLE])

    def on_all(self) -> None:
        if self.ui.panel.selecting:
            self.act('start', self.ui.panel.selected_folders())
            return
        waiting = [folder for folder in self.folders
                   if self.row_state(folder)[0] in STARTABLE]
        if waiting:
            self.queue.enqueue(waiting)
        else:
            self.queue.pause_all()

    # ----- chapter menu, removal and deletion -----------------------------------

    def on_detail_action(self) -> None:
        if self.current in self.statuses and not self.ui.manual:
            self.on_row_action(self.current)

    def show_detail_menu(self) -> None:
        if self.current is None:
            return
        button = self.ui.detail.more_button
        self.show_menu([self.current], -1, button.mapToGlobal(button.rect().bottomLeft()), run_only=True)

    def show_menu(self, folders: list[Path], number: int, point, *, run_only: bool = False) -> None:
        """The right-click menu for chapters, a stack (``number`` is its row) or a selection."""
        folders = [folder for folder in folders if folder in self.statuses]
        if not folders or self.ui.manual:
            return
        queue = self.queue
        states = {folder: self.row_state(folder)[0] for folder in folders}
        startable = [folder for folder in folders if states[folder] in STARTABLE]
        queued = [folder for folder in folders if states[folder] == 'queued']
        movable = startable + queued
        single = folders[0] if len(folders) == 1 and number < 0 else None
        # The row itself, since the list may be rebuilt while the menu is open.
        stack = self.chapters.rows[number] if number >= 0 else None
        count = f'（{len(folders)} 章）' if len(folders) > 1 else ''
        idle = not self.unavailable()
        menu = QMenu(self.ui.detail.more_button if run_only else self.ui.panel.list)
        actions = {}

        def add(key: str, text: str, enabled: bool = True) -> None:
            action = menu.addAction(text)
            action.setEnabled(enabled)
            actions[action] = key

        if startable:
            if single is not None:
                add('start', chapter_action_label(states[single], self.statuses[single]))
            else:
                add('start', f'开始翻译{count}' if len(startable) == len(folders) else f'开始翻译（{len(startable)} 章）')
        if queue.running in folders:
            add('pause', f'暂停「{self.title(queue.running)}」')
        if queued:
            add('cancel', '取消排队' + (f'（{len(queued)} 章）' if len(folders) > 1 else ''))
        if movable and not run_only:
            add('next', '下一个处理')
            add('now', '马上处理')
        status = self.statuses.get(single)
        if (single is not None and not self.ui.panel.selecting
                and isinstance(status, dict) and status['pages'] and not self.blocked(single)):
            if menu.actions():
                menu.addSeparator()
            add('retranslate', '重新翻译整章…', idle and status['can_retranslate'])
            add('restart', '从头重跑整章…', idle)
        if not run_only:
            if menu.actions():
                menu.addSeparator()
            if single is not None:
                add('edit', '精修', idle and not self.blocked(single) and isinstance(status, dict) and status['pages'] > 0)
                add('output', '打开译图文件夹')
                add('project', '打开工程文件夹')
                menu.addSeparator()
            if single is not None or stack is not None:
                add('rename', '重命名…')
            if single is not None and isinstance(status, dict) and status['removed']:
                add('purge', f'清空已删除的页面（{status["removed"]} 页）', idle and not self.blocked(single))
            # Removing only changes the list, so it never waits for other work.
            add('remove', f'从列表移除{count}')
            add('delete', f'删除{count}…', idle)
        try:
            key = actions.get(menu.exec(point))
        finally:
            menu.deleteLater()
        if key is not None:
            self.act(key, folders, stack)

    def act(self, key: str, folders: list[Path], stack: Optional[Row] = None) -> None:
        """Carry out a menu or selection-bar action on chapters, or on a stack and its chapters."""
        queue = self.queue
        # The queue may have moved on while the menu was open.
        folders = [folder for folder in folders if folder in self.statuses]
        if not folders:
            return
        states = {folder: self.row_state(folder)[0] for folder in folders}
        movable = [folder for folder in folders if states[folder] in STARTABLE or states[folder] == 'queued']
        single = folders[0] if len(folders) == 1 and stack is None else None
        if key == 'start':
            queue.enqueue([folder for folder in folders if states[folder] in STARTABLE])
        elif key in ('retranslate', 'restart') and single is not None:
            self.ask_rerun(single, from_scratch=key == 'restart')
        elif key == 'pause' and queue.running in folders:
            queue.stop_running()
        elif key == 'cancel':
            for folder in folders:
                queue.cancel(folder)
        elif key in ('next', 'now') and not movable:
            self.ui.notify('所选章节已完成、正在翻译或没有页面，没有要提前的。')
        elif key == 'next' or key == 'now' and queue.running in folders:
            # 马上处理 on a stack whose chapter is running keeps it running; the rest follow it.
            queue.put_next(movable)
        elif key == 'now':
            queue.run_now(movable)
        elif key == 'edit' and single is not None:
            self.ui.panel.select(single)
            self.enter_edit()
        elif key == 'output' and single is not None:
            self.open_output(single)
        elif key == 'project' and single is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(single)))
        elif key == 'rename' and (single is not None or stack is not None):
            self.rename(single, stack)
        elif key == 'purge' and single is not None:
            self.purge_pages(single)
        elif key == 'remove':
            self.remove_from_list(folders)
        elif key == 'delete':
            self.ask_delete(folders)

    def on_bulk(self, key: str) -> None:
        self.act(key, self.ui.panel.selected_folders())

    def ask_rerun(self, folder: Path, *, from_scratch: bool) -> None:
        """Confirm a new chapter, never reset the selected chapter's work in place."""
        status = self.statuses.get(folder)
        if (not isinstance(status, dict) or not status['pages'] or self.blocked(folder)
                or self.ui.panel.selecting or self.ui.manual or self.unavailable()):
            return
        title = '从头重跑整章' if from_scratch else '重新翻译整章'
        steps = ('从原图副本重新检测文字、识别日文、翻译、修补和嵌字。' if from_scratch else
                 '沿用现有文字框、原文和蒙版，重新翻译、修补和嵌字。')
        answer = QMessageBox.question(
            self.window, title,
            f'为「{self.title(folder)}」的 {status["pages"]} 页创建独立副本并加入队列？\n\n'
            f'{steps}副本沿用本章术语表，另存译图。原章的精修和译图都会保留。',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        if (self.statuses.get(folder) is not status or self.blocked(folder)
                or self.ui.manual or self.unavailable()):
            self.ui.notify('章节状态已改变，请重新选择整章操作。')
            return
        self.busy = True
        note = BusyNote('正在创建章节副本，完成后自动加入队列…', self.window)
        note.setWindowTitle(title)
        note.show()
        task = self._start_task(partial(prepare_rerun, folder, self.ext_config(), from_scratch=from_scratch),
                                self.on_rerun_ready)
        task.note = note

    def on_rerun_ready(self) -> None:
        task = self._take_task()
        self.busy = False
        task.note.finish()
        task.note.deleteLater()
        if task.error is not None:
            QMessageBox.warning(self.window, '整章操作', f'未能创建副本。{task.error}')
            return
        folder, status = task.result
        self.chapters.place([folder], lambda _: (None, 0, None))
        # Avoid a redundant name scan while the new chapter is being handed to its worker.
        self.statuses[folder] = status if isinstance(status, str) else None
        self.apply_list(folder)
        if isinstance(status, str):
            QMessageBox.warning(self.window, '整章操作', f'已创建「{folder.name}」，读取失败，未加入队列。{status}')
            return
        self.statuses[folder] = status
        self.queue.enqueue([folder])

    def rename(self, folder: Optional[Path], row: Optional[Row]) -> None:
        """Rename a chapter or a stack in the list; the files keep their names."""
        current = self.title(folder) if folder is not None else row.name
        hint = f'文件夹名仍是「{folder.name}」，留空就改回它。' if folder is not None else '只改列表里显示的名字。'
        name, ok = QInputDialog.getText(self.window, '重命名', f'新名字（{hint}）', text=current)
        if not ok:
            return
        self.chapters.rename(folder, row, name)
        self.apply_list()
        if folder == self.current:
            self.show_chapter(folder)

    def neighbour(self, folders: list[Path]) -> Optional[Path]:
        """The chapter to show once ``folders`` leave the list: the next one, else the one before."""
        if self.current not in folders:
            return self.current
        gone = set(folders)
        index = self.folders.index(self.current)
        later = [folder for folder in self.folders[index:] if folder not in gone]
        earlier = [folder for folder in self.folders[:index] if folder not in gone]
        return later[0] if later else earlier[-1] if earlier else None

    def remove_from_list(self, folders: list[Path]) -> None:
        """Take chapters off the list; their files stay in 工程, and 撤销 puts them back."""
        for folder in folders:
            self.queue.cancel(folder)
        if self.queue.running in folders:
            self.queue.stop_running()
        target = self.neighbour(folders)
        name = f'「{self.title(folders[0])}」' if len(folders) == 1 else f' {len(folders)} 章'
        self.list_undo, self.undo = self.chapters.take(folders), None
        self.apply_list(target)
        self.ui.notify(f'已从列表移除{name}。文件还在「工程」里，拖回窗口就能加回来。', undo=True)

    def undo_remove(self) -> None:
        """Put the chapters last removed from the list back where they were."""
        records, self.list_undo = self.list_undo, None
        back = self.chapters.put_back(records)
        if not back:
            return
        # While editing, the chapter on the canvas stays the one shown.
        self.apply_list(None if self.ui.manual else back[0])
        self.rescan()
        self.ui.notify('已放回列表。')

    def ask_delete(self, folders: list[Path]) -> None:
        """Count the translated pages, then ask before deleting."""
        if self.unavailable():
            return
        self.busy = True
        task = self._start_task(partial(chapter_export_files, folders), self.on_outputs_counted)
        task.folders = folders

    def on_outputs_counted(self) -> None:
        task = self._take_task()
        self.busy = False
        folders = [folder for folder in task.folders if folder in self.statuses]
        if not folders:
            return
        snapshot = task.result if task.error is None else {}
        pages = sum(len(snapshot.get(folder, ())) for folder in folders)
        name = f'「{self.title(folders[0])}」' if len(folders) == 1 else f'这 {len(folders)} 章'
        box = QMessageBox(QMessageBox.Icon.Warning, '删除', f'把{name}移到回收站？', parent=self.window)
        note = '「工程」里的中间文件（原图副本、蒙版、修补图和工程文件）会移到回收站，需要时可以从回收站还原。'
        if self.queue.running in folders:
            note += '\n正在翻译的章节会先暂停，停下后再删除。'
        if task.error is not None:
            note += f'\n未能核对译图（{task.error}），译图将保留。'
        box.setInformativeText(note)
        check = None
        if pages:
            check = QCheckBox(f'同时删除「翻译结果」里的译图（{pages} 张）')
            box.setCheckBox(check)
        delete = box.addButton('移到回收站', QMessageBox.ButtonRole.DestructiveRole)
        box.addButton('取消', QMessageBox.ButtonRole.RejectRole)
        try:
            box.exec()
            confirmed, outputs = box.clickedButton() is delete, check is not None and check.isChecked()
        finally:
            box.deleteLater()
        if not confirmed or self.unavailable():
            return
        folders = [folder for folder in folders if folder in self.statuses]
        for folder in folders:
            self.queue.cancel(folder)
        confirmed_files = snapshot if outputs else {}
        running = self.queue.running
        if running in folders:
            # Its process holds the chapter's files; on_chapter_ended deletes once it has stopped.
            # Busy meanwhile, so nothing else starts on these chapters.
            self.pending_delete, self.busy = (folders, confirmed_files), True
            # The chapter is about to go: no point finishing its current page.
            self.queue.stop_running(finish_page=False)
            if self.pending_delete is not None:
                self.ui.notify(f'正在暂停「{self.title(running)}」，停下后就删除…')
            return
        self.start_delete(folders, confirmed_files)

    def start_delete(self, folders: list[Path], confirmed: dict[Path, tuple[Path, ...]]) -> None:
        self.busy = True
        if self.current in folders:
            # Thumbnails being read would keep a page file open.
            self.ui.detail.stop_loading()
        task = self._start_task(partial(delete_chapters, folders, bool(confirmed), confirmed=confirmed), self.on_deleted)
        task.folders = folders

    def on_deleted(self) -> None:
        task = self._take_task()
        self.busy = False
        if task.error is not None:
            QMessageBox.warning(self.window, '删除', str(task.error))
            return
        deleted, errors = task.result
        if deleted:
            target = self.neighbour(deleted)
            name = f'「{self.title(deleted[0])}」' if len(deleted) == 1 else f' {len(deleted)} 章'
            self.chapters.remove(deleted)
            if self.undo is not None and self.undo[0] in deleted:
                self.undo = None
            if self.list_undo is not None:
                self.list_undo = [record for record in self.list_undo if record[3] not in deleted] or None
            self.apply_list(target)
            self.ui.notify(f'已把{name}移到回收站。')
        if errors:
            QMessageBox.warning(self.window, '有些内容没能删除', '\n'.join(errors[:10]))

    def purge_pages(self, folder: Path) -> None:
        """Send the pages deleted from a chapter to the Recycle Bin, after asking."""
        status = self.statuses.get(folder)
        # A queued or running chapter's process owns its project file.
        if self.unavailable() or self.blocked(folder) or not isinstance(status, dict):
            return
        answer = QMessageBox.question(
            self.window, '清空已删除的页面',
            f'把「{self.title(folder)}」里删除过的 {status["removed"]} 页移到回收站？\n移走后这些页面不能再用「撤销」恢复。')
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.busy = True
        task = self._start_task(partial(purge_removed_pages, folder), self.on_purged)
        task.folders = [folder]

    def on_purged(self) -> None:
        task = self._take_task()
        self.busy = False
        folder, = task.folders
        if task.error is not None:
            QMessageBox.warning(self.window, '清空已删除的页面', str(task.error))
        else:
            self.ui.notify(f'已把 {task.result} 页移到回收站。')
            if self.undo is not None and self.undo[0] == folder:
                self.undo = None
        self.refresh_status(folder)
        self.refresh_rows()

    def handle_delete_key(self) -> bool:
        """Delete: the selected page, or the chapters selected in the list."""
        if self.ui.list_focused():
            self.remove_current_page()
            return True
        if not self.ui.manual and self.ui.panel.list.hasFocus():
            folders = self.ui.panel.selected_folders()
            if folders:
                self.ask_delete(folders)
            return True
        return False

    def on_chapter_starting(self, _folder: Path) -> None:
        w = self.window
        if self.names_reading == _folder:
            self.names_task = self.names_reading = self.names_wanted = None
        if not self.unavailable():
            w.module_manager.unload_all_models()

    def on_release_unconfirmed(self, folder: Path) -> None:
        self.ui.notify(f'「{self.title(folder)}」未能确认本机翻译模型已卸载，显存可能仍被占用。'
                       '本次已停止，已保存的进度会保留。请稍后重新加入队列。')

    def on_queue_log_unavailable(self) -> None:
        self.ui.notify('后台翻译的记录文件 logs/queue.log 写不进去（磁盘满了或文件被占用）。'
                       '翻译照常进行，只是这部分过程没有记录；工程和成品图不受影响。')

    def on_chapter_ended(self, folder: Path) -> None:
        if self.pending_delete is not None and folder in self.pending_delete[0]:
            (folders, confirmed), self.pending_delete = self.pending_delete, None
            self.start_delete(folders, confirmed)
            return
        self.refresh_status(folder)
        self.export(folder)
        if folder == self.current:
            # The run changed the chapter's text: its names are read again.
            self.names = None
            self.show_chapter(folder)

    def export(self, folder: Path) -> None:
        """Copy the chapter's finished pages to 翻译结果 off the Qt thread."""
        self._start_task(partial(export_results, folder, self.ext_config()), self.on_exported)

    def on_exported(self) -> None:
        task = self._take_task()
        if task.error is not None:
            self.ui.notify(f'译图没能复制到「翻译结果」：{task.error}')

    # ----- chapter detail ------------------------------------------------------

    def blocked(self, folder: Optional[Path]) -> bool:
        return folder == self.queue.running or folder in self.queue.waiting

    def refresh_detail_header(self) -> None:
        folder = self.current
        detail = self.ui.detail
        if folder is None or folder not in self.ui.panel.rows:
            return
        status = self.statuses.get(folder)
        pages = len(detail.items)
        state, line, _, tip, _ = self.row_state(folder)
        # Idle and cleanly finished lines already end with the page count.
        warning = status.get('name_warning', '') if isinstance(status, dict) else ''
        has_count = state in ('idle', 'done', 'empty') or (state == 'review' and not status['review'])
        meta = line if has_count else f'{pages} 页 · {line}'
        if state == 'resume':
            meta = f'已完成 {status["pages"] - len(status["missing"])}/{status["pages"]} 页 · {line}'
        detail.meta.set_full_text(meta)
        blocked = self.blocked(folder)
        detail.show_chapter_actions(chapter_action_label(state, status), tip,
                                    not blocked and isinstance(status, dict) and pages > 0)
        detail.edit_button.setEnabled(not blocked and pages > 0)
        detail.edit_button.setToolTip('这一章正在排队或翻译。暂停或取消排队后可以精修。' if blocked
                                      else '在编辑画布中修改这一页（也可双击缩略图）')
        detail.names_button.setEnabled(not blocked and not isinstance(status, str))
        detail.name_retry_button.setVisible(isinstance(status, dict) and bool(warning or status.get('name_renders')))
        detail.set_name_repair_enabled(not blocked)
        detail.name_retry_button.setToolTip((warning + ' 点此备份并恢复记录。') if warning else
                                           '用改好的译文重新出这几页的译图，不会重新翻译或擦字')
        detail.names_button.setToolTip('这一章正在排队或翻译。暂停或取消排队后可以改人名表。' if blocked
                                       else '这一章的人名和术语表：确认过的译名会记住，以后的章节照着翻')
        detail.mark.setEnabled(not blocked and isinstance(status, dict) and pages > 0)

    def show_chapter(self, folder: Optional[Path], page: Optional[str] = None) -> None:
        if folder != self.current:
            self.names_wanted = None
        self.current = folder
        detail = self.ui.detail
        if folder is None:
            detail.show_empty()
            return
        ext = pcfg.imgsave_ext
        try:
            pages = [path.name for path in image_files(folder)]
        except OSError:
            pages = []
        try:
            _, info = checked_project(folder)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError):
            info = {}
        queue = self.queue
        unfinished = set(queue.names) if folder == queue.running and queue.index != len(STAGES) - 1 else set()
        done = {name for name in pages if name not in unfinished
                and info.get(name, {}).get('finish_code', 0) & RunStatus.FIN_INPAINT
                and result_available(folder / 'result' / (Path(name).stem + ext))}
        status = self.statuses.get(folder)
        badges, checks, marked_done, marked_todo = {}, [], frozenset(), frozenset()
        if isinstance(status, dict):
            checks, marks = status['checks'], status['marks']
            # The user's own mark and a missing step say more than the generic layout note.
            badges = dict.fromkeys(status['review'], '查排版')
            badges.update(dict.fromkeys(status.get('name_pages', ()), '查人名'))
            marked_todo = frozenset(name for name, mark in marks.items() if not mark['done'])
            badges.update(dict.fromkeys(marked_todo, '待完成'))
            badges.update(status['missing'])
            # A 已完成 mark no longer holds once its page is listed again.
            marked_done = frozenset(name for name, mark in marks.items() if mark['done']) - set(status['review'])
        detail.show_chapter(folder, self.title(folder), pages, done, badges, ext, page)
        detail.show_checks(checks, marked_done, marked_todo,
                           chapter_check=status.get('name_check', '') if isinstance(status, dict) else '',
                           explanation=status.get('name_warning', '') if isinstance(status, dict) else '')
        self.refresh_detail_header()
        if (self.names is None or self.names[0] != folder) and self.names_reading != folder \
                and isinstance(status, dict) and not self.blocked(folder):
            self.read_names(folder)

    def open_folder(self) -> None:
        if self.current is not None:
            self.open_output(self.current)

    def open_output(self, folder: Path) -> None:
        """Open the chapter's folder in 翻译结果, which holds its finished pages."""
        try:
            output = chapter_output(folder)
        except Exception as error:
            QMessageBox.warning(self.window, '打开文件夹', str(error))
            return
        if output.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(output)))
        else:
            self.ui.notify(f'这一章还没有译好的页面。翻译完成后会放在「{output.relative_to(OUTPUT.parent)}」。')

    # ----- names table ----------------------------------------------------------

    def read_names(self, folder: Path) -> None:
        """Read a chapter's names off the Qt thread; its button and table follow when they arrive."""
        self.names, self.names_reading = None, folder
        self.ui.detail.show_new_names(0)
        task = self._start_task(partial(read_chapter_names, folder), self.on_names_read)
        self.names_task = task
        task.folder = folder

    def on_names_read(self) -> None:
        task = self._take_task()
        folder = task.folder
        if task is not self.names_task:
            return
        self.names_task = self.names_reading = None
        wanted = self.names_wanted == folder
        if wanted:
            self.names_wanted = None
        if folder != self.current or self.blocked(folder) or self.ui.manual:
            return
        if task.error is not None:
            if wanted:
                QMessageBox.warning(self.window, '人名表', f'这一章的人名没能读出来：{task.error}')
            return
        self.names, self.previous_choices = task.result
        # Sentences an earlier save left as they were are listed in 需检查, not asked about again.
        asking = name_table.undecided_names(self.names[1], self.names[2], self.previous_choices)
        self.ui.detail.show_new_names(asking)
        status = self.statuses.get(folder)
        # By itself the table comes up once per chapter, when a finished chapter has names to confirm.
        by_itself = asking and isinstance(status, dict) and status['complete'] and folder not in self.names_shown
        if (wanted or by_itself) and not self.unavailable() and QApplication.activeModalWidget() is None:
            self.open_names()

    def edit_names(self) -> None:
        folder = self.current
        if folder is None or self.ui.manual or self.blocked(folder) or self.unavailable():
            return
        self.names_wanted = folder
        if self.names_reading != folder:
            self.read_names(folder)

    def open_names(self) -> None:
        """Show the names table of the chapter on show and carry out what the user confirms in it."""
        folder, lines, names, glossary = self.names
        self.names_shown.add(folder)
        colours = THEMES[self.window.titleBar.darkModeAction.isChecked()]
        try:
            dialog = NamesTable(self.title(folder), lines, names, glossary, colours, self.window,
                                previous=self.previous_choices, pages=list(self.ui.detail.items))
        except UnicodeDecodeError:
            QMessageBox.warning(self.window, '人名表', '「术语表.txt」无法按 UTF-8 读取，请检查文件编码后重新打开。')
            return
        dialog.retranslate_requested.connect(self.retranslate_name_sentence)
        self.names_dialog = dialog
        try:
            decision = dialog.decision if dialog.exec() else None
        finally:
            self.names_dialog = None
            if self.names_rerun is not None:
                # A sentence still being translated again has nowhere to go.
                self.names_rerun.stop.set()
            if self.names_helper_wait is not None:
                # Nor one still waiting for the GPU; the queue may wait for it instead.
                self.window.module_manager.withdraw_helper_wait(self.names_helper_wait)
                self.names_helper_wait = None
            dialog.deleteLater()
        if decision is None:
            return
        if self.current != folder or self.ui.manual or self.blocked(folder) or self.unavailable():
            self.ui.notify('章节状态已改变，本次没有保存人名或修改译文。')
            return
        # Until the change is carried out nothing else may open, queue or close this chapter.
        self.busy = True
        self.names_note = BusyNote('正在保存人名…', self.window)
        self.names_note.show()
        task = self._start_task(
            partial(name_table.confirm_names, folder, self.title(folder), lines, names, decision.confirmed,
                    decision.people, decision.rejected, decision.glossary, approved=decision.approved,
                    shown=decision.shown, rewritten=decision.rewritten, original_glossary=decision.original_glossary,
                    accepted=decision.accepted, reviewed=decision.reviewed),
            self.on_names_confirmed)
        task.folder = folder

    def retranslate_name_sentence(self, page: str, box: int) -> None:
        """Translate one sentence of the names table again, with the names chosen in it but not saved yet."""
        dialog = self.names_dialog
        if dialog is None or dialog.pending is None or self.names is None:
            return
        if self.queue.active:
            dialog.show_retranslation(page, box, None, '后台正在翻译其他章节，显卡被占用。等队列跑完，或点「全部暂停」后再重翻。',
                                      blocked=True)
            return
        if self.names_rerun is not None:
            # Asked for by a table closed since: only one sentence goes to the model at a time.
            dialog.show_retranslation(page, box, None, '上次关掉人名表时的重翻还没停下来，过几秒再点「重翻」。',
                                      blocked=True)
            return

        # The inpaint brush's process keeps the GPU after a stroke until it is ended.
        def resume() -> None:
            self.names_helper_wait = None
            if self.names_dialog is dialog:
                self.retranslate_name_sentence(page, box)

        def blocked() -> None:
            self.names_helper_wait = None
            if self.names_dialog is dialog:
                dialog.show_retranslation(page, box, None, '修补画笔还在用显卡，等它停下来再点「重翻」。', blocked=True)

        # Set first: a refusal comes back from inside the call and clears it.
        self.names_helper_wait = resume
        if self.window.module_manager.defer_for_inpaint_helper(resume, blocked):
            return
        self.names_helper_wait = None
        folder, lines = self.names[0], self.names[1]
        self.names_rerun = SentenceRerun(partial(self.translate_name_sentence, folder, self.title(folder), lines,
                                                 dialog.pending, page, box), (page, box))
        self.names_rerun.start()
        self.names_rerun_timer.start()

    @staticmethod
    def translate_name_sentence(folder: Path, title: str, lines: list[name_table.Line], decision: Decision, page: str,
                                box: int, stop: Event) -> str:
        from ballontranslator.modules.translators.portable_compare import translate_box
        glossary = name_table.decided_glossary(folder, title, lines, decision.confirmed, decision.people,
                                               decision.rejected, decision.glossary,
                                               original_glossary=decision.original_glossary)
        source = next((line.source for line in lines if (line.page, line.box) == (page, box)), '')
        for ja, said, chosen in name_table.glossary_conflicts(glossary, decision.confirmed, source):
            # The model would read the handwritten line and keep the old name.
            raise ValueError(f'术语表里手写了「{ja}->{said}」，重翻还会译成「{said}」。'
                             f'要用「{chosen}」，先回人名页，在「更多 → 其他术语」里改掉这一行。')
        return translate_box(folder, page, box, glossary, stop)

    def check_name_sentence(self) -> None:
        """Hand a sentence translated again to the table that asked for it, once its thread has ended."""
        rerun = self.names_rerun
        if rerun is not None and rerun.is_alive():
            return
        self.names_rerun_timer.stop()
        self.names_rerun = None
        waiting, self.queue_after_rerun = self.queue_after_rerun, None
        if waiting is not None and not self.window.module_manager.defer_for_inpaint_helper(*waiting):
            waiting[0]()
        dialog = self.names_dialog
        # A table closed meanwhile stopped this one; no other table can have asked since.
        if rerun is None or dialog is None or rerun.stop.is_set():
            return
        if rerun.error is not None:
            dialog.show_retranslation(*rerun.place, None, str(rerun.error) or type(rerun.error).__name__)
        else:
            dialog.show_retranslation(*rerun.place, rerun.result)

    def on_names_confirmed(self) -> None:
        task = self._take_task()
        folder = task.folder
        if task.error is not None:
            details = [str(task.error), *getattr(task.error, '__notes__', ())]
            self.end_names(folder, '人名没能记下来：' + '\n'.join(details))
            return
        self.start_name_render(folder, task.result)

    def retry_name_render(self) -> None:
        folder = self.current
        if folder is None or self.ui.manual or self.blocked(folder) or self.unavailable():
            return
        status = self.statuses.get(folder)
        warning = status.get('name_warning') if isinstance(status, dict) else None
        if warning and QMessageBox.question(self.window, '修复译图记录',
                f'{warning}\n\n会先在章节目录完整备份原记录，再保留能识别的提示。'
                '如果无法确定受影响的页，将为已有成品或已完成的页重新出译图。'
                '原图和译文不会改变。继续吗？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.busy = True
        self.names_note = BusyNote('正在检查要更新的译图…', self.window)
        self.names_note.show()
        task = self._start_task(partial(self.prepare_name_retry, folder, bool(warning)), self.on_name_retry_ready)
        task.folder = folder

    @staticmethod
    def prepare_name_retry(folder: Path, repair: bool) -> tuple[list[str], Optional[Path]]:
        project, info = checked_project(folder)
        state = read_name_work(folder)
        backup = None
        if state.problem:
            if not repair:
                raise ValueError(f'{state.problem} 请再次点「更新译图」确认备份和修复。')
            candidates = name_render_candidates(folder, project, info)
            # A page can be restored later along with its old result. Apply the
            # same eligibility rule inside its archive; never publish an unfinished page.
            batches = {}
            for page in archived_images(folder):
                batches.setdefault(page.parent, []).append(page.name)
            for batch, names in batches.items():
                candidates.update(name_render_candidates(batch, names, info))
            backup = repair_name_work(folder, candidates)
            state = read_name_work(folder)
            if state.problem:
                raise ValueError(state.problem)
        return sorted(set(state.data["pages"]).intersection(project)), backup

    def on_name_retry_ready(self) -> None:
        task = self._take_task()
        folder = task.folder
        if task.error is not None:
            self.end_names(folder, f'未能恢复译图记录。{task.error}')
            return
        pages, backup = task.result
        if backup is not None:
            self.ui.notify(f'原译图记录已备份在章节目录：{backup.name}')
        if pages:
            self.names_note.show_text('正在更新译图…')
            self.start_name_render(folder, name_table.Outcome(pages=pages))
        else:
            self.end_names(folder)

    def start_name_render(self, folder: Path, outcome: name_table.Outcome) -> None:
        self.names_outcome = outcome
        if not outcome.pages:
            self.end_names(folder)
            return
        w = self.window
        try:
            if not w.openDir(str(folder)):
                raise OSError('工程没能重新载入')
            project = w.imgtrans_proj
            if not project.directory or Path(project.directory) != folder or not set(outcome.pages) <= project.pages.keys():
                raise OSError('要更新译图的页面没能载入')
        except Exception as error:
            self.end_names(folder, f'没能打开章节更新译图（{error}）。可在章节详情点「更新译图」重试。')
            return
        self.retypeset = list(outcome.pages)
        QTimer.singleShot(0, self.retypeset_next)

    def retypeset_next(self) -> None:
        """Render one page a name was changed on again, the way saving it in 精修 does.

        The page is laid out from the saved project as opening it would: nothing
        is inpainted or fitted again, so hand-made repairs and layouts stay.
        """
        w = self.window
        project = w.imgtrans_proj
        folder = Path(project.directory)
        total = len(self.names_outcome.pages)
        try:
            page = self.retypeset.pop(0)
            self.names_note.show_text(f'正在更新译图：第 {total - len(self.retypeset)} / {total} 页')
            if project.current_img != page:
                w.pageList.setCurrentRow(project.pagename2idx(page))
            if project.current_img != page or not project.img_valid or not w.saveCurrentPage(
                    update_scene_text=False, save_proj=False, save_rst_only=True):
                raise OSError(f'{page} 没能更新译图')
            from .text_engine.local_review import record_layout_review
            items = w.st_manager.textblk_item_list
            record_layout_review(project, items, other_reasons=current_name_places(folder, page, items))
            if self.retypeset:
                QTimer.singleShot(0, self.retypeset_next)
                return
            if not self._finish_saves():
                raise OSError('已取消等待图片写入')
        except Exception as error:
            self.retypeset = []
            self.end_names(folder, f'这次没能导出更新后的译图（{error}）。可在章节详情点「更新译图」重试。')
            return
        self.names_note.show_text('正在保存译图…')
        task = self._start_task(partial(self.export_name_pages, folder, self.ext_config(), set(self.names_outcome.pages)),
                                self.on_name_exported)
        task.folder = folder

    @staticmethod
    def export_name_pages(folder: Path, config: dict, pages: set[str]) -> None:
        export_results(folder, config, rendered_names=pages)
        finish_name_pages(folder, pages)

    def on_name_exported(self) -> None:
        task = self._take_task()
        problem = f'没能导出译图（{task.error}）。可在章节详情点「更新译图」重试。' if task.error else ''
        self.end_names(task.folder, problem)

    def end_names(self, folder: Path, problem: str = '') -> None:
        """Close a names change: list what could not be replaced and show the chapter as it is now."""
        outcome, self.names_outcome = self.names_outcome, None
        self.busy = False
        if self.names_note is not None:
            self.names_note.finish()
            self.names_note.deleteLater()
            self.names_note = None
        self.names = None
        said = []
        if outcome is not None:
            if outcome.remembered:
                said.append('人名已保存')
            if outcome.sentences:
                said.append(f'改了 {outcome.sentences} 句')
            if outcome.retained:
                said.append(f'已确认保留 {outcome.retained} 句原译')
            if outcome.unreplaced:
                count = len({(page, box) for page, box, _, _ in outcome.unreplaced})
                said.append(f'{count} 句没改，列在右侧「需检查」')
            if outcome.unfinished:
                said.append(f'{outcome.unfinished} 页还没翻完，翻完后再出译图')
            if outcome.pages and not outcome.sentences:
                said.append(f'已更新 {len(outcome.pages)} 页译图')
        self.refresh_status(folder)
        self.refresh_rows()
        if folder == self.current:
            self.show_chapter(folder)
        if problem:
            QMessageBox.warning(self.window, '人名表', problem)
        elif outcome is not None:
            self.ui.notify('，'.join(said or ['人名表已保存']) + '。')

    # ----- page edits ----------------------------------------------------------

    def enter_edit(self, page: str = '') -> bool:
        """Open the selected chapter from disk in the editor canvas."""
        w = self.window
        folder = self.current
        if folder is None or self.unavailable():
            return False
        if self.blocked(folder):
            QMessageBox.information(w, '精修', '这一章正在排队或翻译。请先暂停或取消排队，再精修。')
            return False
        if not w.openDir(str(folder)):
            return False
        project = w.imgtrans_proj
        w.leftBar.updateRecentProjList(str(folder))
        if pcfg.let_textstyle_indep_flag:
            w.load_textstyle_from_proj_dir(from_proj=True)
        if page in project.pages:
            w.pageList.setCurrentRow(project.pagename2idx(page))
            if project.current_img != page:
                return False
        self.ui.set_editing(True)
        # Every visit starts at the default zoom, once the canvas view has its size. A place to
        # check that is opened with the visit zooms to its box after this.
        QTimer.singleShot(0, w.fit_start_zoom)
        self.preselect_step()
        status = self.statuses.get(folder)
        known = isinstance(status, dict)
        self.checks = [tuple(entry) for entry in status['checks']] if known else []
        self.found = [tuple(entry) for entry in status['found']] if known else []
        self.marks = dict(status['marks']) if known else {}
        self.check_index = None
        self.show_check_position()
        return True

    def preselect_step(self, *_args) -> None:
        """Point the page step bar at the current page's first unfinished step."""
        project = self.window.imgtrans_proj
        page = project.current_img
        if not self.ui.manual or page not in project.pages:
            return
        bit = next((code for code, _ in STAGES if not project.get_page_progress(page, code)), None)
        if bit is not None:
            self.ui.stage_choice.setCurrentIndex(self.ui.stage_choice.findData(bit))

    def leave_edit(self) -> bool:
        w = self.window
        if not self.ui.manual:
            return True
        if self.unavailable() or not self.save_before_switch():
            return False
        self.ui.set_editing(False)
        project = w.imgtrans_proj
        if project.directory:
            folder = Path(project.directory)
            self.refresh_status(folder)
            self.refresh_rows()
            self.export(folder)
            if folder == self.current:
                # Text edited in 精修 can change the chapter's names.
                if self.names_reading == folder:
                    self.names_task = self.names_reading = self.names_wanted = None
                self.names = None
                self.show_chapter(folder, project.current_img)
        return True

    # ----- 需检查 places ----------------------------------------------------------

    def open_check(self, page: str, box: int) -> None:
        """Open 精修 at one place of the chapter's 需检查 list."""
        if self.enter_edit(page) and (page, box) in [entry[:2] for entry in self.checks]:
            self.go_check([entry[:2] for entry in self.checks].index((page, box)))

    def check_key(self, page: str, box: float) -> tuple[int, float]:
        project = self.window.imgtrans_proj
        return project.pagename2idx(page) if page in project.pages else len(project.pages), box

    def go_check(self, index: int) -> None:
        """Show a 需检查 place: switch to its page, say why, and select and zoom to its box."""
        w = self.window
        project = w.imgtrans_proj
        page, box, reason = self.checks[index]
        if page not in project.pages:
            return
        if project.current_img != page:
            w.pageList.setCurrentRow(project.pagename2idx(page))
            if project.current_img != page:
                return
        self.check_index = index
        self.show_check_position()
        place = f'第 {project.pagename2idx(page) + 1} 页' + (f' · 第 {box} 框' if box else '')
        self.ui.notify(f'{place}：{reason}')
        self.pending_box = box
        # The canvas has just been shown or refilled; zoom once its view has its size.
        QTimer.singleShot(0, self.reveal_pending_box)

    def reveal_pending_box(self) -> None:
        w = self.window
        if not self.ui.manual or self.pending_box <= 0:
            return
        if not w.modeBar.texteditChecker.isChecked():
            w.modeBar.texteditChecker.click()
        w.st_manager.reveal_block(self.pending_box - 1)
        self.pending_box = 0

    def on_prev_check(self) -> None:
        self.step_check(False)

    def on_next_check(self) -> None:
        self.step_check(True)

    def step_check(self, forward: bool) -> None:
        """Go to the next or previous place after the current one, or after the current page."""
        if not self.ui.manual or not self.checks or self.unavailable():
            return
        project = self.window.imgtrans_proj
        keys = [self.check_key(page, box) for page, box, _ in self.checks]
        index = self.check_index
        if index is not None and index < len(self.checks) and self.checks[index][0] == project.current_img:
            here = keys[index]
        else:
            here = self.check_key(project.current_img, -1 if forward else float('inf'))
        if forward:
            target = next((i for i, key in enumerate(keys) if key > here), 0)
        else:
            target = next((i for i in reversed(range(len(keys))) if keys[i] < here), len(keys) - 1)
        self.go_check(target)

    def show_check_position(self, *_args) -> None:
        ui = self.ui
        count = len(self.checks)
        for widget in (ui.check_place, ui.prev_check, ui.next_check):
            widget.setVisible(count > 0)
        index = self.check_index
        page = self.window.imgtrans_proj.current_img
        here = index is not None and index < count and self.checks[index][0] == page
        ui.check_place.setText(f'需检查 {index + 1}/{count}' if here else f'需检查 {count} 处')
        mark = self.marks.get(page)
        todo = mark is not None and not mark['done']
        done = mark is not None and mark['done'] and not any(entry[0] == page for entry in self.checks)
        ui.page_mark.show_state(todo, done)

    def list_checks(self) -> None:
        """List the 需检查 places again from what the checks found and the pages' marks, keeping the current place."""
        index = self.check_index
        current = self.checks[index][:2] if index is not None and index < len(self.checks) else None
        self.checks = sorted(open_places(self.found, self.marks), key=lambda entry: self.check_key(*entry[:2]))
        places = [entry[:2] for entry in self.checks]
        self.check_index = places.index(current) if current in places else None
        self.show_check_position()

    def store_mark(self, folder: Path, page: str, number: int, mark: Optional[dict]) -> bool:
        """Write a page's mark to its chapter and say what it means; False when it could not be written."""
        try:
            mark_page(folder, page, mark)
        except Exception as error:
            self.ui.notify(f'第 {number} 页的标记没能保存：{error}')
            return False
        if mark is None:
            self.ui.notify(f'第 {number} 页取消了标记，按自动检查的结果算。')
        elif mark['done']:
            self.ui.notify(f'第 {number} 页标为已完成，现有的提示不再列入「需检查」；这一页以后出现新的提示，会重新列出。')
        else:
            self.ui.notify(f'第 {number} 页标为待完成，会一直列在「需检查」里，直到标为已完成。')
        return True

    def mark_open_page(self, done: bool) -> None:
        """Mark the page open in 精修 已完成 or 待完成; choosing the mark it shows takes the mark off."""
        w = self.window
        project = w.imgtrans_proj
        if (not self.ui.manual or self.translating or self.unavailable() or not project.current_img
                or not project.directory or Path(project.directory) != self.current):
            return
        # 已完成 remembers the places the page shows now, so unsaved edits are saved, and checked, first.
        if done and not self.save_before_switch():
            return
        page = project.current_img
        mark = toggled_mark(self.marks.get(page), done, [entry[1:] for entry in self.found if entry[0] == page])
        if not self.store_mark(self.current, page, project.pagename2idx(page) + 1, mark):
            return
        if mark is None:
            self.marks.pop(page, None)
        else:
            self.marks[page] = mark
        self.list_checks()

    def mark_listed_page(self, page: str, done: bool) -> None:
        """Mark a page of the chapter on show 已完成 or 待完成; choosing the mark it shows takes the mark off."""
        folder = self.current
        status = self.statuses.get(folder)
        pages = list(self.ui.detail.items)
        if folder is None or not isinstance(status, dict) or page not in pages or self.unavailable():
            return
        if self.blocked(folder):
            # The stage process rewrites the chapter's report page by page.
            self.ui.notify('这一章正在排队或翻译，暂时不能标记页面。')
            return
        mark = toggled_mark(status['marks'].get(page), done, [entry[1:] for entry in status['found'] if entry[0] == page])
        if self.store_mark(folder, page, pages.index(page) + 1, mark):
            self.refresh_status(folder)
            self.refresh_rows()
            self.show_chapter(folder)

    def on_page_saved(self) -> None:
        """Re-check a page saved in 精修, so its 需检查 places follow the edits."""
        if not self.ui.manual or self.translating:
            return
        w = self.window
        project = w.imgtrans_proj
        page = project.current_img
        if not page or not project.directory or Path(project.directory) != self.current:
            return
        from .text_engine.local_review import record_layout_review
        items = w.st_manager.textblk_item_list
        try:
            name_places = current_name_places(self.current, page, items)
            # Match the library: a page still waiting for the translator has no
            # missing-translation warnings. A hand-edited page must keep its gaps.
            info = getattr(project, '_image_info', {}).get(page, {})
            blocks = [{'text': item.blk.text, 'translation': item.toPlainText()} for item in items]
            failure = translation_problem(blocks, info)
            other = name_places + ([failure] if failure else [])
            notes = record_layout_review(project, items, other_reasons=other)
            if page in self.marks and self.marks[page]['done']:
                # Saving can retire acknowledgements for corrected or retranslated boxes.
                _, saved_marks = layout_review(self.current, {page})
                if page in saved_marks:
                    self.marks[page] = saved_marks[page]
                else:
                    self.marks.pop(page)
        except Exception as error:
            self.ui.notify(f'这一页的排版复核没能更新：{error}')
            return
        gaps = [i for i, item in enumerate(items, 1)
                if not item.blk.get_text().strip() or (not getattr(item.blk, 'keep_original', False)
                                                       and not blocks[i - 1]['translation'].strip())]
        if not any(b['translation'].strip() for b in blocks):
            gaps = pending_text_checks(blocks, info.get('finish_code', RunStatus.FIN_ALL), gaps)
        fresh = [(page, items[i - 1].idx + 1, '缺原文或译文') for i in gaps]
        fresh += [(page, note['文字框'], '；'.join(note['请检查'])) for note in notes]
        fresh += [(page, box, reason) for box, reason in other if box]
        # Whole-page places (text kept from the queue) clear when the chapter is next read.
        self.found = [entry for entry in self.found if entry[0] != page or not entry[1]] + fresh
        self.list_checks()

    def remove_current_page(self) -> None:
        """Delete the selected page: the canvas page while editing, else the selected thumbnail."""
        if self.unavailable():
            return
        if not self.ui.manual:
            name = self.ui.detail.current_page()
            if name:
                self.delete_page(name)
            return
        w = self.window
        name = w.imgtrans_proj.current_img
        if not name:
            return
        from .portable_page_removal import remove_pages
        batch = remove_pages(w, [name])
        if batch is not None:
            self.undo, self.list_undo = (Path(w.imgtrans_proj.directory), batch), None
            self.ui.notify(f'已删除 {name}', undo=True)

    def delete_page(self, name: str) -> None:
        folder = self.current
        if folder is None or self.unavailable():
            return
        if self.blocked(folder):
            self.ui.notify('这一章正在排队或翻译，暂时不能删除页面。')
            return
        try:
            batch = archive_pages(folder, [name], PROJECTS)
        except Exception as error:
            QMessageBox.warning(self.window, '删除本页', str(error))
            return
        self.undo, self.list_undo = (folder, batch), None
        self.ui.notify(f'已删除 {name}（原图移到本章的「已移出页面」）', undo=True)
        self.refresh_status(folder)
        self.refresh_rows()
        self.export(folder)
        self.show_chapter(folder)

    def undo_delete(self) -> None:
        if self.list_undo is not None:
            self.undo_remove()
            return
        if self.undo is None or self.unavailable():
            return
        folder, batch = self.undo
        if self.blocked(folder):
            # The stage process already chose its pages and owns the project file.
            self.ui.notify('这一章正在排队或翻译，暂停或取消排队后再撤销。', undo=True)
            return
        w = self.window
        editing =self.ui.manual and w.imgtrans_proj.directory and Path(w.imgtrans_proj.directory) == folder
        if editing and not self.save_before_switch():
            return
        try:
            restore_batch(folder, batch)
        except Exception as error:
            QMessageBox.warning(w, '撤销删除', str(error))
            return
        self.undo = None
        if editing:
            page = w.imgtrans_proj.current_img
            if not w.openDir(str(folder)):
                self.ui.set_editing(False)
            elif page in w.imgtrans_proj.pages:
                w.pageList.setCurrentRow(w.imgtrans_proj.pagename2idx(page))
        self.refresh_status(folder)
        self.refresh_rows()
        if not editing:
            self.export(folder)
        if folder == self.current:
            self.show_chapter(folder)
        self.ui.notify('已恢复删除的页面。')

    def run_mode(self) -> None:
        if self.ui.manual:
            self.run_page()

    def run_page(self) -> None:
        w = self.window
        project = w.imgtrans_proj
        page = project.current_img
        if not page or self._models_running() or self.names_rerun_busy('本页步骤'):
            return
        if self.queue.active:
            QMessageBox.information(w, '本页步骤', '翻译队列正在运行，显卡被占用。等队列结束或全部暂停后再单页重跑。')
            return
        # Before the step saves, unloads or clears anything of this page.
        if w.module_manager.model_load_refused():
            return
        bit = self.ui.stage_choice.currentData()
        def resume() -> None:
            # Returning to the library or changing the chosen step cancels the click.
            if self.ui.manual and self.ui.stage_choice.currentData() == bit:
                self.run_page()
        if w.module_manager.defer_for_inpaint_helper(resume, same_page=True):
            return
        if bit == RunStatus.FIN_DET and project.pages[page]:
            confirmed = QMessageBox.question(
                w, '重新检测本页', f'将重新建立 {page} 的文字框，替换本页已有的原文和译文。继续吗？')
            if confirmed != QMessageBox.StandardButton.Yes:
                return
        if bit != RunStatus.FIN_DET and not project.pages[page]:
            QMessageBox.information(w, '本页步骤', '本页还没有文字框，请先检测文字或在画布上建立文字框。')
            return
        title = next(title for code, title in STAGES if code == bit)
        self.run_step(bit, title, page)

    def process_stage(self, bit: int, names: list[str]) -> bool:
        w = self.window
        manager = w.module_manager
        worker = manager.imgtrans_thread
        project = w.imgtrans_proj
        if bit == RunStatus.FIN_INPAINT:
            self.rendered_pages.clear()
        for index, (code, _) in enumerate(STAGES):
            pcfg.module.set_stage_enabled(index, bit == code)
        loop = QEventLoop()
        finished = False

        def finish_stage() -> None:
            nonlocal finished
            finished = True
            loop.quit()

        manager.imgtrans_pipeline_finished.connect(finish_stage)
        try:
            w.on_run_imgtrans(pages_to_process=names)
            if not finished:
                loop.exec()
        finally:
            manager.imgtrans_pipeline_finished.disconnect(finish_stage)
        # The finished signal may precede completed disk writes. Record a final
        # export only after both worker and image saver have drained.
        worker.wait()
        if not self._finish_saves():
            raise OSError('本页的图片保存未完成。')
        if bit == RunStatus.FIN_INPAINT and self.rendered_pages:
            for name in self.rendered_pages:
                project.update_page_progress(name, RunStatus.FIN_INPAINT)
            project.save()
        return not worker.isStopRequested()

    def run_step(self, bit: int, title: str, page: str) -> None:
        """Run one stage on the editor's current page, in this process."""
        w = self.window
        manager = w.module_manager
        folder = Path(w.imgtrans_proj.directory)
        previous = [pcfg.module.stage_enabled(i) for i in range(len(STAGES))]
        self.busy = manager.imgtrans_thread.portable_chapter_run = True
        stage_started = False
        try:
            if not self._save_edits():
                return
            if bit == RunStatus.FIN_INPAINT:
                verify_text(folder, [page])
            manager.unload_all_models()
            stage_started = True
            was_pending = not w.imgtrans_proj.get_page_progress(page, bit)
            mark = self.marks.get(page)
            if (not was_pending and bit in (RunStatus.FIN_DET, RunStatus.FIN_INPAINT)
                    and mark and mark['done'] and any(box == 0 for box, _ in mark['seen'])):
                # The old bit can survive removal of an image. Check only this
                # page's mask/result paths, using the already loaded chapter.
                target = ({page: w.imgtrans_proj.pages[page]}, {page: {'finish_code': bit}})
                was_pending = bool(pending(folder, bit, self.ext_config(), target))
            if not self.process_stage(bit, [page]):
                if was_pending and w.imgtrans_proj.get_page_progress(page, bit):
                    # The stop can land just after the page finished. An older
                    # completed bit, or a page that never got saved, cannot count.
                    retire_stage_acknowledgements(folder, {page}, bit, verify_saved=self.ext_config())
                w.titleBar.setTitleContent(save_state=f'{title}已中断')
                return
            if not w.imgtrans_proj.get_page_progress(page, bit):
                raise RuntimeError(f'{title}未完成：{page}')
            retire_stage_acknowledgements(folder, {page}, bit)
            w.titleBar.setTitleContent(save_state=f'{page} · {title}已完成')
            self.preselect_step()
        except Exception as error:
            QMessageBox.warning(w, '本页步骤', str(error))
        finally:
            manager.unload_all_models()
            for i, enabled in enumerate(previous):
                pcfg.module.set_stage_enabled(i, enabled)
            self.busy = manager.imgtrans_thread.portable_chapter_run = False
            if w.modeBar.texteditChecker.isChecked() and not w.modeBar.textblockChecker.isChecked():
                w.modeBar.textblockChecker.click()
            w.save_config()
            if stage_started:
                # Stage saves skip on_page_saved. An interrupted stage can also
                # have saved new progress. Read only what actually reached disk.
                self.refresh_status(folder)
                self.refresh_rows()
                status = self.statuses.get(folder)
                if self.current == folder and self.editing_folder() == folder:
                    if isinstance(status, dict):
                        self.found = list(status['found'])
                        self.marks = dict(status['marks'])
                        self.list_checks()
                    elif isinstance(status, str):
                        self.ui.notify(f'本章的检查结果没能更新：{status}')
                elif self.current == folder and not self.ui.manual:
                    self.show_chapter(folder, self.ui.detail.current_page())
