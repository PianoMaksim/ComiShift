"""Remove pages from the chapter open in the editor after its native saves finish."""
from pathlib import Path
from typing import Iterable, Optional

from qtpy.QtWidgets import QMessageBox

from launch import PROJECTS
from page_archive import archive_pages


def remove_pages(window, names: Iterable[str]) -> Optional[Path]:
    """Archive pages of the open chapter and reopen it; return the batch for undo."""
    chapter = window.portable_chapter
    if chapter.unavailable():
        return None
    project = window.imgtrans_proj
    selected = list(dict.fromkeys(names))
    if not selected or not all(name in project.pages for name in selected):
        return None
    chapter.busy = True
    try:
        if not chapter._save_edits():
            return None
        folder = Path(project.directory)
        batch = archive_pages(folder, selected, PROJECTS)
        if not window.openDir(str(folder)):
            # The disk change succeeded. Keep undo, but retire the stale canvas.
            chapter.ui.set_editing(False)
            chapter.refresh_status(folder)
            chapter.show_chapter(folder)
        return batch
    except Exception as error:
        QMessageBox.warning(window, "未能删除页面", str(error))
        return None
    finally:
        chapter.busy = False
