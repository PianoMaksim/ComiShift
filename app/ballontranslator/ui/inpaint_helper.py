"""The editor's side of the drawing inpaint helper process (``modules/inpaint/helper.py``)."""
import sys
from collections import deque
from typing import Optional

import numpy as np
from qtpy.QtCore import QObject, QProcess, QProcessEnvironment, Qt, Signal

from ballontranslator.modules.inpaint.helper import BOOTSTRAP, encode_message, take_message
from ballontranslator.utils import shared
from ballontranslator.utils.logger import logger as LOGGER


class InpaintHelper(QObject):
    """One helper process that keeps a local inpainter loaded for drawing strokes.

    Everything runs on the thread that owns this object (the window's); the
    process is started by the first request and reused by later ones. A
    request that never returns is ended with ``kill``; ``exited`` then confirms
    that the process is gone, and only after that does a request start another.

    >>> helper = InpaintHelper()  # doctest: +SKIP
    >>> helper.request('lama_large_512px', {'device': 'cuda'}, img, mask, {'load': 90, 'inpaint': 30})  # doctest: +SKIP
    1
    """

    # Request id and the step the helper has reached: importing, loading_model, inpainting.
    step = Signal(int, str)
    # Request id and the inpainted image.
    result = Signal(int, object)
    # Request id and the helper's one-line reason; the traceback is in the log.
    error = Signal(int, str)
    # The process is gone: killed, crashed, or it could not be started.
    exited = Signal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        # The program and its arguments; tests put a stand-in here.
        self.command: list[str] = [sys.executable, '-c', BOOTSTRAP]
        self.process: Optional[QProcess] = None
        # kill() was called and the process has not been confirmed gone yet.
        self.ending = False
        # The helper's latest stderr lines, for the report on a request that timed out.
        self.recent_output: deque[str] = deque(maxlen=40)
        self._replies = bytearray()
        self._line = b''
        self._last_id = 0

    def request(self, module: str, params: dict, img: np.ndarray, mask: np.ndarray, limits: dict) -> int:
        """Send one inpaint request, starting the process if there is none; returns the request's id."""
        if self.process is None:
            self._start()
        self._last_id += 1
        header = {'op': 'inpaint', 'id': self._last_id, 'module': module, 'params': params, 'limits': limits}
        # Qt buffers the bytes and writes them as the pipe takes them.
        self.process.write(encode_message(header, {'img': img, 'mask': mask}))
        return self._last_id

    def kill(self) -> None:
        """End the process at once; ``exited`` follows when the system confirms it is gone."""
        if self.process is not None and not self.ending:
            self.ending = True
            self.process.kill()

    def _start(self) -> None:
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('PYTHONIOENCODING', 'utf-8')
        process = QProcess(self)
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(shared.PROGRAM_PATH)
        process.readyReadStandardOutput.connect(self._on_replies)
        process.readyReadStandardError.connect(self._on_output)
        process.finished.connect(self._on_finished)
        # A program that cannot be started reports from inside start(); queued,
        # it arrives after request() has returned the id to its caller.
        process.errorOccurred.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        self.process = process
        self._replies.clear()
        self._line = b''
        self.recent_output.clear()
        LOGGER.info('Starting the drawing inpaint helper process.')
        process.start(self.command[0], self.command[1:])

    def _on_replies(self) -> None:
        if self.process is None:
            return
        self._replies += bytes(self.process.readAllStandardOutput())
        try:
            while True:
                message = take_message(self._replies)
                if message is None:
                    return
                header, arrays = message
                ident = header['id']
                if header['op'] == 'step':
                    self.step.emit(ident, header['step'])
                elif header['op'] == 'result':
                    self.result.emit(ident, arrays['inpainted'])
                elif header['op'] == 'error':
                    self.error.emit(ident, header['message'])
        except (KeyError, TypeError, ValueError) as error:
            # Not a message: the stream cannot be read any further.
            LOGGER.error('The drawing inpaint helper sent an unreadable reply (%r); ending it.', error)
            self._replies.clear()
            self.kill()

    def _on_output(self) -> None:
        if self.process is None:
            return
        *lines, self._line = (self._line + bytes(self.process.readAllStandardError())).split(b'\n')
        for line in lines:
            self._keep_line(line)

    def _keep_line(self, line: bytes) -> None:
        text = line.decode('utf-8', 'replace').rstrip()
        if text:
            self.recent_output.append(text)
            LOGGER.debug('inpaint helper: %s', text)

    def _on_error(self, error: QProcess.ProcessError) -> None:
        # Every other error ends with finished, which is handled there.
        if error == QProcess.ProcessError.FailedToStart and self.sender() is self.process:
            LOGGER.error('The drawing inpaint helper could not be started: %s', self.process.errorString())
            self._drop_process()

    def _on_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        if self.sender() is not self.process:
            return
        self._on_replies()
        self._on_output()
        self._keep_line(self._line)
        LOGGER.info('The drawing inpaint helper process ended: code=%s, %s.', code,
                    'killed or crashed' if status == QProcess.ExitStatus.CrashExit else 'normal exit')
        self._drop_process()

    def _drop_process(self) -> None:
        process, self.process = self.process, None
        self.ending = False
        process.deleteLater()
        self.exited.emit()
