"""Blocked temporary images must not break Qt's stage completion or shutdown."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from qtpy.QtCore import QProcess
from qtpy.QtWidgets import QApplication

os.environ.setdefault('BT_PORTABLE_TOOLS', str(Path(__file__).resolve().parents[2] / 'tools'))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from ballontranslator.ui import portable_queue


class StageCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_cleanup_survives_one_locked_part_and_finishes_the_stage(self) -> None:
        for action in ('next_stage', 'pause', 'shutdown'):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                mask, result = folder / 'mask', folder / 'result'
                mask.mkdir()
                result.mkdir()
                locked, stale = mask / '01.png.part', result / '.bt-img-12345678.part'
                unrelated, complete = result / 'notes.part', result / '01.png'
                for path in (locked, stale, unrelated, complete):
                    path.write_bytes(b'keep')
                queue = portable_queue.ChapterQueue(None)
                queue.running, queue.index, queue.names = folder, 0, ['01.png']
                queue.stopping = action == 'pause'
                ended = []
                queue.chapter_ended.connect(ended.append)
                unlink = Path.unlink

                def delete_unlocked(path: Path, missing_ok: bool = False) -> None:
                    if path == locked:
                        raise PermissionError('image in use')
                    unlink(path, missing_ok=missing_ok)

                with patch.object(Path, 'unlink', new=delete_unlocked), \
                        patch.object(portable_queue, 'STAGE_STOP', folder / 'stage-stop'), \
                        patch.object(queue, '_plan') as plan, self.assertLogs('launch', 'WARNING') as log:
                    if action == 'shutdown':
                        queue.shutdown()
                    else:
                        queue._on_finished()
                self.assertIn(str(locked), '\n'.join(log.output))
                self.assertFalse(stale.exists())
                for path in (locked, unrelated, complete):
                    self.assertEqual(path.read_bytes(), b'keep')
                if action == 'next_stage':
                    plan.assert_called_once_with((1, ['01.png']))
                elif action == 'pause':
                    self.assertEqual(ended, [folder])
                    self.assertIsNone(queue.running)
                queue.deleteLater()

    def test_shutdown_leaves_temp_files_with_an_unconfirmed_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            queue = portable_queue.ChapterQueue(None)
            queue.running = Path(tmp)
            (queue.running / 'result').mkdir()
            temp = queue.running / 'result' / '1.png.part'
            temp.write_bytes(b'writing')
            worker = Mock(spec=QProcess)
            worker.waitForFinished.return_value = False
            worker.state.return_value = QProcess.ProcessState.Running
            queue.process = worker
            queue.shutdown()
            self.assertEqual(temp.read_bytes(), b'writing')
            worker.kill.assert_called_once()
            queue.deleteLater()
