"""Preview an external translation and commit whole pages in the portable editor."""
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING

from qtpy.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ballontranslator.utils.proj_imgtrans import ProjImgTrans, preview_translation_txt

if TYPE_CHECKING:
    from .mainwindow import MainWindow


def _snapshot(window: 'MainWindow') -> dict[str, list[str]]:
    """Include live additions, deletions and typing without updating the project."""
    project = window.imgtrans_proj
    pages = {page: [b.translation for b in blocks] for page, blocks in project.pages.items()}
    if window.canvas.text_change_unsaved():
        pages[project.current_img] = [item.toPlainText() for item in window.st_manager.textblk_item_list]
    return pages


def _changes(before: dict[str, list[str]], valid: dict[str, list[str]]) -> dict[str, list[str]]:
    """Only import real differences. Export omits the outer whitespace of each box.

    >>> _changes({'a': [' x ', 'y'], 'b': [' z']}, {'a': ['x', 'Y'], 'b': ['z']})
    {'a': [' x ', 'Y']}
    """
    changes = {}
    for page, texts in valid.items():
        merged = [old if old.strip() == new else new for old, new in zip(before[page], texts, strict=True)]
        if before[page] != merged:
            changes[page] = merged
    return changes


def _confirm(parent: QWidget, before: dict[str, list[str]], changes: dict[str, list[str]],
             issues: list[str]) -> bool:
    dialog = QDialog(parent)
    dialog.setWindowTitle('导入译文预览')
    layout = QVBoxLayout(dialog)
    rows = [(page, str(i), old, new) for page, texts in changes.items()
            for i, (old, new) in enumerate(zip(before[page], texts), 1) if old != new]
    if rows:
        layout.addWidget(QLabel(f'将修改 {len(changes)} 页、{len(rows)} 句。请核对页名和框号，尤其是改过框顺序的页面。'))
        table = QTableWidget(len(rows), 4)
        table.setHorizontalHeaderLabels(['页面', '框号', '当前译文', '导入后'])
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = table.horizontalHeader()
        table.setColumnWidth(0, 150)
        table.setColumnWidth(1, 62)
        for column in (2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(value))
        layout.addWidget(table, 1)
    else:
        layout.addWidget(QLabel('没有需要更改的译文。'))
    if issues:
        skipped = QPlainTextEdit()
        skipped.setReadOnly(True)
        skipped.setPlainText('\n'.join(issues))
        if rows:
            skipped.setMaximumHeight(110)
        layout.addWidget(skipped)
    if rows:
        note = QLabel('确认后先保存你的修改，再写入译文。导入后不能用 Ctrl+Z 撤回。'
                      '已有成品的页请回章节详情点「更新译图」。')
        note.setWordWrap(True)
        layout.addWidget(note)
    buttons = QHBoxLayout()
    buttons.addStretch()
    cancel = QPushButton('取消' if rows else '关闭')
    cancel.clicked.connect(dialog.reject)
    cancel.setDefault(True)
    buttons.addWidget(cancel)
    if rows:
        apply = QPushButton(f'确认导入 {len(changes)} 页')
        apply.setAutoDefault(False)
        apply.clicked.connect(dialog.accept)
        buttons.addWidget(apply)
    layout.addLayout(buttons)
    dialog.resize(min(920, parent.width()), min(610 if rows else 240, parent.height()))
    if rows:
        layout.activate()
        header.sectionResized.connect(table.resizeRowsToContents)
        table.resizeRowsToContents()
    try:
        return bool(dialog.exec())
    finally:
        dialog.deleteLater()


def _commit(project: ProjImgTrans, changes: dict[str, list[str]], language: str) -> set[str]:
    """Prepare detached blocks, then publish pending image work and the backed-up project together."""
    # The portable chapter controller has installed the bundled tools directory.
    from launch import name_render_candidates
    from name_recovery import FILE, pending_record_bytes
    from name_table import rewrite_rich

    folder = Path(project.directory)
    pending = name_render_candidates(folder, changes, project._image_info)
    record = pending_record_bytes(folder, pending) if pending else None
    trial = copy(project)
    trial.pages = project.pages.copy()
    trial._image_info = project._image_info.copy()
    for page, texts in changes.items():
        blocks = trial.pages[page] = project.pages[page].copy()
        for i, (block, text) in enumerate(zip(blocks, texts, strict=True)):
            if block.translation != text:
                updated = copy(block)
                updated.rich_text = rewrite_rich(block.rich_text, block.translation, text) or ''
                updated.translation = text
                if updated.keep_original and text.strip():
                    updated.keep_original = False
                blocks[i] = updated
        trial._image_info[page] = project._image_info[page].copy()
        # Kept artwork is complete. A genuinely partial import preserves prior progress.
        if all(block.keep_original or block.translation.strip() for block in blocks):
            trial.mark_translation_finished(page, language)
    staged = trial.save(keep_exist_as_backup=True, defer=True)
    if record is not None:
        staged.stage_pending_pages(folder / FILE, record)
    staged.publish()
    for page in changes:
        project.pages[page][:] = trial.pages[page]
        project._image_info[page].update(trial._image_info[page])
    return pending


def import_translations(window: 'MainWindow', path: str, language: str) -> None:
    """Preview against the live canvas. Cancel, validation errors and failed saves keep its history."""
    from .text_engine.editing.commands import GlobalRepalceAllCommand

    chapter = window.portable_chapter
    if chapter is None:
        return
    project = window.imgtrans_proj
    folder = chapter.editing_folder()
    current = project.current_img

    def available() -> bool:
        return (folder is not None and window.imgtrans_proj is project and current == project.current_img
                and folder == chapter.editing_folder() and not chapter.blocked(folder)
                and not chapter.unavailable() and not window.global_search_widget.replace_thread.isRunning())

    if not available():
        chapter.ui.notify('请在精修中打开章节，等当前操作结束后再导入译文。')
        return
    before = _snapshot(window)
    disk = Path(project.proj_path).read_bytes()
    valid, issues = preview_translation_txt(path, before)
    changes = _changes(before, valid)
    if not _confirm(window, before, changes, issues) or not changes:
        return
    if not available() or before != _snapshot(window) or Path(project.proj_path).read_bytes() != disk:
        chapter.ui.notify('预览期间工程或运行状态有变化，未导入。请核对后重新导入。')
        return
    if not chapter.save_before_switch():
        return
    if not available() or before != _snapshot(window):
        chapter.ui.notify('保存后页面内容或状态有变化，未导入。请重新预览。')
        return

    pending = _commit(project, changes, language)
    window.global_search_widget.set_document_edited()
    if current in changes:
        window.st_manager.updateSceneTextitems()
    else:
        # A global replacement can replay old text into another page.
        stack = window.canvas.text_undo_stack
        if any(isinstance(stack.command(i), GlobalRepalceAllCommand) for i in range(stack.count())):
            window.canvas.clear_text_stack()
    message = f'已导入 {len(changes)} 页译文。'
    if pending:
        message += f'请回到章节详情点「更新译图」，更新 {len(pending)} 页成品。'
    chapter.ui.notify(message)
