"""Model selection and read-only comparison for the portable comic editor."""
from copy import deepcopy
from threading import Event
from typing import TYPE_CHECKING

from qtpy.QtCore import QObject, QThread, Qt, Signal
from qtpy.QtGui import QAction, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QMenu, QMessageBox, QPushButton, QShortcut, QTableWidget, QTableWidgetItem,
    QToolButton, QVBoxLayout, QWidget,
)

from ballontranslator.utils.config import pcfg
from ballontranslator.utils.logger import logger as LOGGER
from ballontranslator.utils.portable_models import MODEL_CHOICES, QWEN_PROFILE, module_display_name
from ballontranslator.utils.textblock import TextBlock
from .mainwindowbars import TitleBarToolBtn

if TYPE_CHECKING:
    from .mainwindow import MainWindow


class ComparisonWorker(QThread):
    translating = Signal(str)
    translated = Signal(str, list)
    failed = Signal(str, str)

    def __init__(self, directory: str, page: str, blocks: tuple[TextBlock, ...], parent: QObject):
        super().__init__(parent)
        self.directory, self.page, self.blocks = directory, page, blocks
        self.stop_event = Event()

    def stop(self) -> None:
        self.stop_event.set()
        self.requestInterruption()

    def run(self) -> None:
        try:
            from ballontranslator.modules.translators.portable_compare import prepare_page, translate_snapshot
            snapshot = prepare_page(self.directory, self.page, self.blocks)
        except Exception as error:
            LOGGER.exception("Could not prepare page comparison for %s", self.page)
            for key in MODEL_CHOICES:
                self.failed.emit(key, str(error))
            return
        for key in MODEL_CHOICES:
            if self.stop_event.is_set():
                break
            self.translating.emit(key)
            try:
                translations = translate_snapshot(key, snapshot, self.stop_event)
            except Exception as error:
                if self.stop_event.is_set():
                    break
                LOGGER.exception("Page comparison failed for %s / %s", key, self.page)
                self.failed.emit(key, str(error))
            else:
                self.translated.emit(key, translations)


class PageComparisonDialog(QDialog):
    """Compare an immutable snapshot, then let the reader copy chosen cells."""

    def __init__(self, directory: str, page: str, lines: list[tuple[int, TextBlock]], parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(f"同页对比 · {page}")
        self.resize(min(1060, parent.screen().availableGeometry().width()),
                    min(630, parent.screen().availableGeometry().height()))
        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(lines), 1 + len(MODEL_CHOICES), self)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)
        self.table.setHorizontalHeaderLabels(["日文原文", *MODEL_CHOICES.values()])
        self.table.setVerticalHeaderLabels([str(number) for number, _ in lines])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, (_, block) in enumerate(lines):
            self.table.setItem(row, 0, QTableWidgetItem(block.get_text()))
        self.table.resizeRowsToContents()
        layout.addWidget(self.table)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        controls = QHBoxLayout()
        controls.addStretch()
        copy_button = QPushButton("复制选中内容", self)
        copy_button.clicked.connect(self.copy_selection)
        QShortcut(QKeySequence.StandardKey.Copy, self).activated.connect(self.copy_selection)
        controls.addWidget(copy_button)
        self.close_button = QPushButton("关闭", self)
        self.close_button.clicked.connect(self.reject)
        controls.addWidget(self.close_button)
        layout.addLayout(controls)
        self.errors: list[str] = []
        self._close_requested = False
        self.worker = ComparisonWorker(directory, page, tuple(block for _, block in lines), self)
        self.worker.translating.connect(self.on_translating)
        self.worker.translated.connect(self.set_translations)
        self.worker.failed.connect(self.set_error)
        self.worker.finished.connect(self.on_finished)

    def copy_selection(self) -> None:
        for area in self.table.selectedRanges():
            rows = []
            for row in range(area.topRow(), area.bottomRow() + 1):
                cells = [self.table.item(row, col) for col in range(area.leftColumn(), area.rightColumn() + 1)]
                rows.append("\t".join(cell.text() if cell is not None else "" for cell in cells))
            QApplication.clipboard().setText("\n".join(rows))
            break

    def on_translating(self, key: str) -> None:
        if not self._close_requested:
            self.status.setText(f"正在用 {MODEL_CHOICES[key]} 翻译当前页…")

    def set_translations(self, key: str, translations: list[str]) -> None:
        column = list(MODEL_CHOICES).index(key) + 1
        for row, text in enumerate(translations):
            self.table.setItem(row, column, QTableWidgetItem(text))
        self.table.resizeRowsToContents()

    def set_error(self, key: str, reason: str) -> None:
        name = MODEL_CHOICES[key]
        self.errors.append(f"{name}：{reason}")
        column = list(MODEL_CHOICES).index(key) + 1
        self.table.horizontalHeaderItem(column).setText(f"{name}（失败）")

    def on_finished(self) -> None:
        if self._close_requested:
            super().reject()
        elif self.errors:
            self.status.setText("\n".join(self.errors))
        else:
            self.status.setText("三份译文均已生成。可复制选中的译文到工程。")

    def reject(self) -> None:
        # Qt must retain the thread and its dialog until the in-flight request returns.
        if self.worker.isRunning():
            self._close_requested = True
            self.worker.stop()
            self.close_button.setEnabled(False)
            self.status.setText("正在结束当前模型的请求，随后关闭对比窗口…")
            return
        super().reject()


class PortableModelControls(QObject):
    def __init__(self, window: 'MainWindow'):
        super().__init__(window)
        self.window = window
        bar = window.titleBar
        self.selector = selector = TitleBarToolBtn(bar)
        selector.setToolTip("切换翻译模型。之后开始的章节使用新模型。")
        menu = QMenu(selector)
        for key, label in MODEL_CHOICES.items():
            action = menu.addAction(label)
            action.setData(key)
            action.setCheckable(True)
        self.menu = menu
        menu.aboutToShow.connect(self.refresh_selection)
        menu.triggered.connect(self.select_model)
        selector.setMenu(menu)
        selector.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.compare_button = compare = TitleBarToolBtn(bar)
        compare.setText("同页对比")
        compare.setToolTip("用三个本地模型翻译本页已校对的日文，在独立窗口比较结果")
        compare.clicked.connect(self.compare_page)
        index = bar.layout().indexOf(bar.sponsorToolBtn)
        bar.layout().insertWidget(index, selector)
        bar.layout().insertWidget(index + 1, compare)
        window.module_manager.module_selection_changed.connect(self.on_module_changed)
        self.refresh_selection()

    def refresh_selection(self) -> None:
        chosen = None
        for action in self.menu.actions():
            key = action.data()
            active = pcfg.module.translator == key
            if key == "LLMTranslator":
                active = active and pcfg.module.translator_llm_id == QWEN_PROFILE
            action.setChecked(active)
            if active:
                chosen = module_display_name(key)
        self.selector.setText(f"模型：{chosen or '其他'}")

    def on_module_changed(self, module_key: str, _name: str) -> None:
        if module_key == "translator":
            self.refresh_selection()

    def is_busy(self) -> bool:
        modules = self.window.module_manager
        if modules.imgtrans_thread.isRunning() or modules._module_preparation_running():
            QMessageBox.information(self.window, "翻译模型", "请等待当前处理结束后再操作。")
            return True
        return False

    def select_model(self, action: QAction) -> None:
        if self.is_busy():
            return
        key = action.data()
        if key == "LLMTranslator":
            pcfg.module.translator_llm_id = QWEN_PROFILE
        self.window.module_manager.selectTranslator(key)
        self.refresh_selection()

    def compare_page(self) -> None:
        if self.is_busy():
            return
        chapter = self.window.portable_chapter
        if chapter is not None and chapter.names_rerun_busy("同页对比"):
            return
        if chapter is not None and chapter.queue.active:
            QMessageBox.information(self.window, "同页对比", "翻译队列正在运行，显卡被占用。等队列结束或全部暂停后再对比。")
            return
        project = self.window.imgtrans_proj
        # Read the scene in its current order; added/deleted boxes may not be in the saved project.
        editor = self.window.st_manager
        lines = []
        for number, (item, pair) in enumerate(zip(editor.textblk_item_list, editor.pairwidget_list), 1):
            source = pair.e_source.toPlainText()
            if source.strip():
                block = deepcopy(item.blk)
                block.text = [source]
                block.translation = block.rich_text = ""
                lines.append((number, block))
        if not project.current_img or not lines:
            QMessageBox.information(self.window, "同页对比", "请打开有日文原文的页面，或先运行 OCR。")
            return
        # Re-read the visible OCR and queue state on return. Changing page cancels the comparison.
        if self.window.module_manager.defer_for_inpaint_helper(self.compare_page, same_page=True):
            return
        dialog = PageComparisonDialog(project.directory, project.current_img, lines, self.window)
        try:
            dialog.worker.start()
            dialog.exec()
        finally:
            dialog.worker.stop()
            dialog.worker.wait()
            dialog.deleteLater()
