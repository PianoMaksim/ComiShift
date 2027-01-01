"""Translate queued chapters one at a time in headless editor processes.

The running chapter belongs to its stage process until that process exits; the
editor neither loads nor saves it meanwhile. Progress comes from the process's
page counter rather than the project file: Windows refuses the atomic project
replace while another process holds that file open.
"""
import os
import re
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Callable, Optional

from qtpy.QtCore import QObject, QProcess, QProcessEnvironment, QThread, QTimer, Signal

from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.utils.portable_models import TRANSLATION_BLOCKED_EXIT, release_ollama

sys.path.insert(0, os.environ['BT_PORTABLE_TOOLS'])
from launch import (MARKER, STAGE_STOP, STAGES, checked_project, discard_partial_outputs, pending,
                    prepare_stage, protected_pages, read, retire_stage_acknowledgements, stage_targets,
                    translation_problem, write)
from portable import APP, CONFIG, LOGS, PYTHON

# A paused stage first finishes its current page. Past this, it is killed: long
# enough for a first model load plus one slow page.
STOP_GRACE_MS = 60_000
# The translation stage's code; its model stays in the private Ollama server.
_TRANSLATE = 8
# Busy requests can outlive an accepted unload by 26–33 s. Retry transient
# failures once within the same budget, never a second full wait.
RELEASE_WAIT_S = 50.0
RELEASE_ATTEMPTS = 2
RELEASE_RETRY_S = 2.0

# The headless stage's own tqdm counter, e.g. "OCR:  40%|####  | 12/30 [00:04<...".
# Model loaders print bars of their own ("Loading weights: 264/264"), so match the stage names.
_PAGE_COUNT = re.compile(rb'(?:Text Detection|OCR|Translation|Inpaint):\s+\d+%\|[^|\r\n]*\|\s*(\d+)/\d+ \[')


class Task(QThread):
    """Run one pure-Python step off the Qt thread; read ``result`` or ``error`` when finished."""

    def __init__(self, action: Callable[[], Any], parent: QObject):
        super().__init__(parent)
        self.action = action
        self.result = self.error = None

    def run(self) -> None:
        try:
            self.result = self.action()
        except Exception as error:
            self.error = error


class ModelRelease(threading.Thread):
    """Free the private Ollama server's model before handing the GPU to another stage.

    A plain daemon thread that touches no Qt object: the queue polls it, and
    closing the window neither waits for it nor destroys a running QThread.
    ``confirmed`` stays False if the server never confirmed, so the model may
    still be loaded.
    """

    def __init__(self) -> None:
        super().__init__(name='ollama-release', daemon=True)
        self.confirmed = False
        self.stop = threading.Event()

    def run(self) -> None:
        deadline = time.monotonic() + RELEASE_WAIT_S
        for attempt in range(RELEASE_ATTEMPTS):
            if attempt:
                remaining = deadline - time.monotonic()
                if remaining <= RELEASE_RETRY_S or self.stop.wait(RELEASE_RETRY_S):
                    return
            if release_ollama(deadline=deadline, stop=self.stop):
                self.confirmed = True
                return


class SentenceRerun(threading.Thread):
    """Translate one sentence of the names table again, off the Qt thread.

    A plain daemon thread that touches no Qt object, like ModelRelease: the
    chapter polls it, and closing the window does not wait for a model reply
    that can take minutes. ``stop`` asks the translator to give up; until the
    thread ends no other sentence is sent to a model.
    """

    def __init__(self, action: Callable[[threading.Event], Any], place: tuple[str, int]) -> None:
        super().__init__(name='names-rerun', daemon=True)
        self.action = action
        self.place = place
        self.stop = threading.Event()
        self.result = self.error = None

    def run(self) -> None:
        try:
            self.result = self.action(self.stop)
        except Exception as error:
            self.error = error


def plan_next_stage(folder: Path, config: Optional[dict], skip: set[str],
                    ended: Optional[tuple[int, list[str]]]) -> dict:
    """Check the stage that just ended, then prepare the next stage with pages left.

    Pages a stage could not finish join ``skip`` and are flagged for review once
    the chapter completes. A stage that finished none of its pages stops the
    chapter, since the next stages would fail the same way.
    """
    start = 0
    if ended is None:
        config = read(CONFIG)
        skip = skip | protected_pages(folder, config)
    else:
        bit, names = ended
        index = [code for code, _ in STAGES].index(bit)
        project = checked_project(folder)
        failed = set(names).intersection(pending(folder, bit, config, project))
        if failed == set(names):
            if bit == _TRANSLATE:
                pages, info = project
                for name in names:
                    problem = translation_problem(pages.get(name, []), info.get(name, {}))
                    if problem:
                        box, reason = problem
                        location = f'第 {box} 框' if box else '整页'
                        raise RuntimeError(f'{name} · {location} · {reason}')
            raise RuntimeError(f'「{STAGES[index][1]}」一页也没有完成，详见 logs/queue.log。')
        retire_stage_acknowledgements(folder, set(names) - failed, bit)
        skip = skip | failed
        start = index + 1
    for index in range(start, len(STAGES)):
        names, gaps = stage_targets(folder, STAGES[index][0], config, skip)
        skip = skip | gaps
        if names:
            args, env = prepare_stage(folder, STAGES[index][0], names, config)
            return {'index': index, 'names': names, 'args': args, 'env': env, 'skip': skip, 'config': config}
    marker = folder / MARKER
    state = read(marker)
    state['complete'] = True
    write(marker, state)
    return {'index': None, 'skip': skip, 'config': config}


class ChapterQueue(QObject):
    """Chapters waiting in click order, and the one being translated.

    >>> queue.enqueue([Path('工程/第1话')])  # doctest: +SKIP
    >>> queue.position(Path('工程/第1话'))  # doctest: +SKIP
    """
    changed = Signal()
    progressed = Signal()
    chapter_starting = Signal(object)
    chapter_ended = Signal(object)
    # A paused translation's model may still hold GPU memory: the chapter folder.
    release_unconfirmed = Signal(object)
    # logs/queue.log cannot be written; stages go on without it. Once per session.
    log_unavailable = Signal()

    def __init__(self, parent: QObject, *, save_config: Optional[Callable[[], bool]] = None, defer_for_helper: Optional[
            Callable[[Callable[[], None], Callable[[], None]], bool]] = None) -> None:
        super().__init__(parent)
        self._save_config = save_config
        self._defer_for_helper = defer_for_helper
        self.waiting_for_helper = False
        self.waiting: list[Path] = []
        self.running: Optional[Path] = None
        self.errors: dict[Path, str] = {}
        self.stopping = False
        self.index: Optional[int] = None
        self.names: list[str] = []
        self.done = 0
        self.process: Optional[QProcess] = None
        self.task: Optional[Task] = None
        self._config: Optional[dict] = None
        self._skip: set[str] = set()
        self._log: Optional[BinaryIO] = None
        self._log_failure_told = False
        self._tail = b''
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._kill_stalled_stage)
        self._release: Optional[ModelRelease] = None
        self._release_timer = QTimer(self)
        self._release_timer.setInterval(100)
        self._release_timer.timeout.connect(self._check_release)
        self._closing = False

    @property
    def active(self) -> bool:
        return self.running is not None or bool(self.waiting)

    @property
    def finishing_page(self) -> bool:
        """A pause is waiting for the stage to reach its next stop check and exit."""
        return self.stopping and self._stop_timer.isActive()

    @property
    def translating(self) -> bool:
        """The running chapter is in its translation stage."""
        return self.index is not None and STAGES[self.index][0] == _TRANSLATE

    @property
    def releasing_model(self) -> bool:
        """The queue is waiting for the local translation service to release its model."""
        return self._release is not None

    def position(self, folder: Path) -> Optional[int]:
        return self.waiting.index(folder) + 1 if folder in self.waiting else None

    def progress(self) -> int:
        """Percent of the running chapter's four stages."""
        if self.index is None:
            return 0
        part = self.done / len(self.names) if self.names else 0
        return int((self.index + part) * 100 / len(STAGES))

    def enqueue(self, folders: list[Path]) -> None:
        for folder in folders:
            if folder != self.running and folder not in self.waiting:
                self.waiting.append(folder)
                self.errors.pop(folder, None)
        self.changed.emit()
        self._advance()

    def put_next(self, folders: list[Path]) -> None:
        """Queue chapters, or move queued ones, to run right after the running chapter."""
        folders = [folder for folder in dict.fromkeys(folders) if folder != self.running]
        self.waiting = folders + [folder for folder in self.waiting if folder not in folders]
        for folder in folders:
            self.errors.pop(folder, None)
        self.changed.emit()
        self._advance()

    def run_now(self, folders: list[Path]) -> None:
        """Run chapters at once: the running chapter pauses, keeping its finished pages,
        and resumes after them."""
        running = self.running
        if running is None or running in folders or self.stopping:
            self.put_next(folders)
            return
        order = [*dict.fromkeys(folders), running]
        self.waiting = order + [folder for folder in self.waiting if folder not in order]
        for folder in folders:
            self.errors.pop(folder, None)
        self.changed.emit()
        self.stop_running()

    def cancel(self, folder: Path) -> None:
        if folder in self.waiting:
            self.waiting.remove(folder)
            self.changed.emit()

    def stop_running(self, finish_page: bool = True) -> None:
        """Pause the running chapter; finished pages stay, and the next chapter starts.

        The stage process stops at its pipeline's next stop check. Detection,
        OCR and inpainting check between pages, so the page in progress is
        finished and saved. Translation does not keep the page in progress: a
        request already sent runs to its end unless the translator checks for
        stops itself, and that page is translated again next time. Either way
        no GPU work is cut off by killing the process (killing a GPU-busy
        process has logged display driver errors here). It is killed only if it
        has not exited after ``STOP_GRACE_MS``.
        ``finish_page=False`` kills it at once, for a chapter about to be deleted.
        """
        if self.running is None:
            return
        if not finish_page:
            # A deletion supersedes even an earlier graceful pause. This
            # chapter needs no further stage planning or review-report updates.
            self._config = None
        if self.stopping:
            if not finish_page and self.process is not None:
                self.process.kill()
            return
        self.stopping = True
        if self.process is not None:
            if finish_page and self._ask_stage_to_stop():
                self._stop_timer.start(STOP_GRACE_MS)
            else:
                self.process.kill()
        elif self.task is None and self._release is None:
            self._end()
            return
        self.changed.emit()

    def _ask_stage_to_stop(self) -> bool:
        try:
            STAGE_STOP.touch()
        except OSError:
            return False
        note = '停止翻译，未完成的页下次重做' if self.translating else '做完当前这一页后停止'
        self._write_log(f'\n=== 暂停：{note} ===\n'.encode('utf-8'))
        return True

    def _kill_stalled_stage(self) -> None:
        if self.process is None:
            return
        self._write_log(f'\n=== 暂停后 {STOP_GRACE_MS // 1000} 秒仍未停下，强制结束 ===\n'.encode('utf-8'))
        self.process.kill()

    def pause_all(self) -> None:
        self.waiting.clear()
        self.changed.emit()
        self.stop_running()

    def shutdown(self) -> None:
        """Stop synchronously before the window closes.

        A translation's model is not released here, and a release under way is
        not waited for: the launcher ends the private Ollama server together
        with the editor.
        """
        self.waiting.clear()
        # A planning step may still report back; it must not start another stage.
        self.stopping = self.running is not None
        self._closing = True
        self._release_timer.stop()
        if self._release is not None:
            self._release.stop.set()
            self._release = None
        if self.process is not None:
            self.process.kill()
            self.process.waitForFinished(10000)
        if self.task is not None:
            self.task.wait()
        # A timed-out wait leaves the worker owning its temporary images.
        if self.running is not None and (self.process is None or
                self.process.state() == QProcess.ProcessState.NotRunning):
            discard_partial_outputs(self.running)
        self._close_log()

    def _advance(self) -> None:
        if self._closing or self.running is not None or not self.waiting or self.waiting_for_helper:
            return
        if self._defer_for_helper is not None:
            self.waiting_for_helper = True
            if self._defer_for_helper(self._start_next, self._helper_blocked):
                if self.waiting_for_helper:
                    self.changed.emit()
                return
        self._start_next()

    def _helper_blocked(self) -> None:
        self.waiting_for_helper = False
        self._reject_waiting('修补尚未结束或进程尚未确认退出。请稍后重新加入队列。')

    def _reject_waiting(self, reason: str) -> None:
        # These chapters share the same failed prerequisite and can all be requeued.
        for folder in self.waiting:
            self.errors[folder] = reason
        self.waiting.clear()
        self.changed.emit()

    def _start_next(self) -> None:
        self.waiting_for_helper = False
        # Pause, cancellation, reordering and shutdown remain available during handoff.
        if self._closing or self.running is not None or not self.waiting:
            return
        # The planner reads the settings from disk. A failed save must not
        # send the first page to a translator from an older configuration.
        if self._save_config is not None and not self._save_config():
            self._reject_waiting('配置文件未能保存。请检查 config.json、目录权限和磁盘空间后重新加入队列。')
            return
        self.running = self.waiting.pop(0)
        self.index, self.names, self.done = None, [], 0
        self._config, self._skip = None, set()
        self.chapter_starting.emit(self.running)
        self._plan(None)
        self.changed.emit()

    def _plan(self, ended: Optional[tuple[int, list[str]]]) -> None:
        # Page edits can leave a model loaded at chapter start. Always unload
        # after translation, including failures and interrupted batches.
        if ended is None or ended[0] == _TRANSLATE:
            self._release = ModelRelease()
            self._release.start()
            self._release_timer.start()
            if ended is not None:
                self.changed.emit()
            return
        self._start_plan(ended)

    def _start_plan(self, ended: Optional[tuple[int, list[str]]]) -> None:
        self.task = Task(partial(plan_next_stage, self.running, self._config, self._skip, ended), self)
        self.task.finished.connect(self._on_planned)
        self.task.start()

    def _on_planned(self) -> None:
        task, self.task = self.task, None
        task.deleteLater()
        if task.error is not None:
            self._end(str(task.error))
            return
        result = task.result
        self._config, self._skip = result['config'], result['skip']
        if self.stopping or result['index'] is None:
            self._end()
            return
        self.index, self.names, self.done = result['index'], result['names'], 0
        self._start_process(result['args'], result['env'])
        self.changed.emit()

    def _start_process(self, args: list[str], extra: dict[str, str]) -> None:
        env = QProcessEnvironment.systemEnvironment()
        env.remove('BT_PORTABLE_INPUTS')
        env.insert('PYTHONUNBUFFERED', '1')
        for key, value in extra.items():
            env.insert(key, value)
        self._open_log()
        self._tail = b''
        process = QProcess(self)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(APP))
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._on_output)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        self.process = process
        process.start(str(PYTHON), args)
        # Headless mode waits for a new folder after its batch; tell it to quit.
        process.write(b'exit\n')
        process.closeWriteChannel()

    def _on_output(self) -> None:
        data = bytes(self.process.readAllStandardOutput())
        self._write_log(data)
        counts = _PAGE_COUNT.findall(self._tail + data)
        self._tail = data[-48:]
        if counts:
            done = min(int(counts[-1]), len(self.names))
            if done != self.done:
                self.done = done
                self.progressed.emit()

    def _on_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._drop_process()
            self._end('无法启动翻译子程序，请检查程序文件是否完整。')

    def _on_finished(self, exit_code: int = 0) -> None:
        self._drop_process()
        discard_partial_outputs(self.running)
        if (exit_code == TRANSLATION_BLOCKED_EXIT and self.translating
                and not self.stopping and not self._closing):
            # Use the pause path so the model is released even after a partial success.
            reason = '本机翻译服务或模型异常，请检查 Ollama 和模型后重新加入队列。详见 logs/queue.log。'
            self.errors[self.running] = reason
            self.stopping = True
            self._reject_waiting(reason)
        if not self._closing and (not self.stopping or self.translating):
            self._plan((STAGES[self.index][0], self.names))
            return
        if not self._closing and self._config is not None:
            retire_stage_acknowledgements(self.running, set(self.names), STAGES[self.index][0],
                                          verify_saved=self._config)
        self._end()

    def _check_release(self) -> None:
        if self._release is not None and self._release.is_alive():
            return
        self._release_timer.stop()
        if self._release is None:
            return
        release, self._release = self._release, None
        if release.confirmed and not self.stopping:
            self._start_plan((_TRANSLATE, self.names) if self.translating else None)
            return
        # No plan will check these pages after a pause or a failed handoff.
        if self.translating and self._config is not None:
            retire_stage_acknowledgements(self.running, set(self.names), _TRANSLATE, verify_saved=self._config)
        if not release.confirmed:
            # The stage's log is closed by now; the note is a record, the signal tells the user.
            try:
                LOGS.mkdir(exist_ok=True)
                with (LOGS / 'queue.log').open('ab') as log:
                    log.write(f'\n=== {self.running.name} · 本地翻译服务没有确认卸载模型，显存可能仍被占用 ===\n'.encode('utf-8'))
            except OSError as error:
                self._log_failed(error)
            self.release_unconfirmed.emit(self.running)
        self._end(None if self.stopping else '未确认翻译模型已卸载，请稍后重新加入队列。')

    def _drop_process(self) -> None:
        self._stop_timer.stop()
        # The pause request belonged to this stage; prepare_stage clears it too.
        try:
            STAGE_STOP.unlink(missing_ok=True)
        except OSError:
            pass
        if self.process is not None:
            self.process.deleteLater()
            self.process = None
        self._close_log()

    def _open_log(self) -> None:
        """Open queue.log for the stage about to start and write its title line."""
        try:
            LOGS.mkdir(exist_ok=True)
            self._log = (LOGS / 'queue.log').open('ab')
        except OSError as error:
            self._log = None
            self._log_failed(error)
            return
        title = STAGES[self.index][1]
        self._write_log(f'\n=== {self.running.name} · {title} · {len(self.names)} 页 ===\n'.encode('utf-8'))

    def _write_log(self, data: bytes) -> None:
        """Append to the running stage's queue.log.

        The log is a record only. An exception here would leave a Qt callback
        unfinished: the stage would not start, the pause would never complete,
        or Qt would end the whole editor. So a log that cannot be opened or
        written is dropped, and the stage and its pause go on without it.
        """
        if self._log is None:
            return
        try:
            self._log.write(data)
        except OSError as error:
            self._log_failed(error)
            self._close_log()

    def _close_log(self) -> None:
        if self._log is not None:
            log, self._log = self._log, None
            try:
                # Buffered output is written here, so a full disk can show up only now.
                log.close()
            except OSError as error:
                self._log_failed(error)

    def _log_failed(self, error: OSError) -> None:
        LOGGER.warning('logs/queue.log could not be written; the queue goes on without it: %s', error)
        if not self._log_failure_told:
            self._log_failure_told = True
            self.log_unavailable.emit()

    def _end(self, error: Optional[str] = None) -> None:
        folder = self.running
        if error:
            self.errors[folder] = error
        self.running, self.stopping = None, False
        self.index, self.names, self.done = None, [], 0
        self.chapter_ended.emit(folder)
        self.changed.emit()
        self._advance()
