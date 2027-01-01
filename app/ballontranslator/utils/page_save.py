"""Stage a manual page save until the image writer and project are both ready."""
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import weakref

from .logger import logger as LOGGER


def clean_old_saves(directory: str) -> None:
    """Discard interrupted preparation only after the official project opened."""
    try:
        for folder in Path(directory).glob('.project-save-*'):
            if (not re.fullmatch(r'\.project-save-[a-z0-9_]{8}', folder.name)
                    or folder.is_symlink() or folder.is_junction() or not folder.is_dir()):
                continue
            # A rollback file may be the only copy of a previous drawing.
            # Leave those and any unfamiliar content for manual recovery.
            entries = list(folder.iterdir())
            if any(item.name.startswith('old-') for item in entries):
                LOGGER.warning('发现上次保存的回滚文件，请核对工程和图片，备份保留在 %s', folder)
                continue
            if time.time() - folder.stat().st_mtime < 86400:
                continue
            if any(not item.is_file() or item.is_symlink() or not re.fullmatch(
                    r'project\.json|pending-pages\.json|backup|[0-2]\.(png|jpe?g|webp|bmp|jxl)|\.bt-img-[a-z0-9_]{8}\.part',
                    item.name) for item in entries):
                continue
            for item in entries:
                item.unlink()
            folder.rmdir()
    except OSError as error:
        LOGGER.warning('暂存目录未清理，保留原文件：%s', error)


class PageSave:
    """Publish the JSON last. Roll back the preceding image replacements on error.

    >>> with tempfile.TemporaryDirectory() as root:
    ...     path = Path(root, 'project.json')
    ...     save = PageSave(str(path))
    ...     save.prepare('{}', backup=False)
    ...     save.publish()
    ...     path.read_text(encoding='utf8')
    '{}'
    """

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.folder = Path(tempfile.mkdtemp(dir=self.path.parent, prefix='.project-save-'))
        # A cancelled Qt wait can leave the encoder running. Each queued job
        # retains this instance until it no longer needs the temporary files.
        self._cleanup = weakref.finalize(self, shutil.rmtree, self.folder, True)
        self.images: list[tuple[Path, Path]] = []

    def prepare(self, contents: str, backup: bool) -> None:
        try:
            (self.folder / 'project.json').write_text(contents, encoding='utf8')
            if backup and self.path.exists():
                shutil.copyfile(self.path, self.folder / 'backup')
        except OSError:
            self._cleanup()
            raise

    def image_path(self, destination: str) -> str:
        target = Path(destination)
        pending = self.folder / f'{len(self.images)}{target.suffix}'
        self.images.append((pending, target))
        return str(pending)

    def stage_pending_pages(self, path: Path, contents: bytes) -> None:
        """Publish the pending-render record before the project, with the same rollback."""
        pending = self.folder / 'pending-pages.json'
        pending.write_bytes(contents)
        self.images.append((pending, path))

    def publish(self) -> None:
        replaced: list[tuple[Path, Path | None]] = []
        try:
            backup = self.folder / 'backup'
            prepared = self.images.copy()
            if backup.exists():
                prepared.append((backup, Path(str(self.path) + '.backup')))
            for new, target in prepared:
                target.parent.mkdir(parents=True, exist_ok=True)
                old = None
                if target.exists():
                    if target.is_symlink() or not target.is_file() or not os.access(target, os.W_OK):
                        raise PermissionError(f'请检查文件写入权限：{target}')
                    old = self.folder / ('old-backup' if new == backup else
                                         f'old-{target.parent.name}-{target.name}')
                    try:
                        os.link(target, old)
                    except OSError:  # Portable drives may not support hard links.
                        shutil.copy2(target, old)
                os.replace(new, target)
                replaced.append((target, old))
            os.replace(self.folder / 'project.json', self.path)
        except OSError as error:
            failures = []
            for target, old in reversed(replaced):
                try:
                    if old is None:
                        target.unlink(missing_ok=True)
                    else:
                        os.replace(old, target)
                except OSError:
                    failures.append(str(target))
            if failures:
                self._cleanup.detach()
                raise OSError(f'{error}。回滚不完整，请核对 {"、".join(failures)}。备份保留在 {self.folder}') from error
            raise
        finally:
            self._cleanup()
