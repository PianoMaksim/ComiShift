"""Rows of the portable chapter list: stacks, names given by the user, and what the panel reports."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
os.environ.setdefault('BT_PORTABLE_TOOLS', str(TOOLS))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(TOOLS))

from qtpy.QtCore import QObject, QPoint, QRect, Qt  # noqa: E402
from qtpy.QtGui import QColor, QIcon, QImage  # noqa: E402
from qtpy.QtTest import QSignalSpy, QTest  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QLayout, QListWidget,
    QPushButton, QSplitter, QStackedWidget, QStyle, QStyleOptionComboBox, QTextEdit, QToolButton, QVBoxLayout,
    QWidget,
)

from ballontranslator.ui.portable_workspace import (  # noqa: E402
    ChapterDetail, ChapterPanel, PageMark, PageStepBar, PortableWorkspace, _set_taskbar_properties,
)
from ballontranslator.ui.mainwindowbars import BottomBar, TitleBar  # noqa: E402
from ballontranslator.ui.misc import parse_stylesheet  # noqa: E402
from ballontranslator.utils import shared  # noqa: E402


class ChapterPanelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = ChapterPanel(None)
        self.panel.resize(300, 600)
        self.addCleanup(self.panel.deleteLater)
        self.single, self.first, self.second, self.last = map(Path, ('甲', '卷/第1话', '卷/第2话', '乙'))
        self.entries = [('甲', [self.single], False), ('卷', [self.first, self.second], False),
                        ('乙', [self.last], False)]
        # The owner keeps the list; the panel reports stacks opened or closed.
        self.panel.toggled.connect(self.on_toggled)

    def on_toggled(self, number: int, expanded: bool) -> None:
        name, folders, _ = self.entries[number]
        self.entries[number] = (name, folders, expanded)

    def hidden(self) -> list[bool]:
        return [self.panel.items[folder].isHidden() for folder in (self.single, self.first, self.second, self.last)]

    def test_stack_opens_for_its_chapters_and_reports_it(self):
        selected = []
        self.panel.selected.connect(selected.append)
        self.panel.set_rows(self.entries, {})

        self.assertEqual(self.panel.count.text(), '4 章')
        self.assertEqual(self.hidden(), [False, True, True, False])
        self.assertEqual(selected, [self.single])

        # Selecting a chapter inside a closed stack opens it.
        self.panel.select(self.second)
        self.assertEqual((self.hidden(), selected[-1]), ([False, False, False, False], self.second))
        self.assertTrue(self.entries[1][2])

        self.panel.list.itemClicked.emit(self.panel.list.item(1))
        self.assertEqual((self.hidden(), self.entries[1][2]), ([False, True, True, False], False))
        # Rebuilt with a new row, the stack is as the list says.
        self.panel.set_rows(self.entries + [('丙', [Path('丙')], False)], {})
        self.assertEqual(self.hidden(), [False, True, True, False])
        group, = self.panel.groups
        group.arrow.click()
        self.assertEqual((self.hidden(), self.entries[1][2]), ([False, False, False, False], True))
        self.panel.set_rows([(name, folders, True) for name, folders, _ in self.entries], {})
        self.assertEqual(self.hidden(), [False, False, False, False])

    def test_chapters_show_the_names_given_to_them(self):
        self.panel.set_rows(self.entries, {self.second: '番外'})
        self.assertEqual(self.panel.rows[self.second].name.full, '番外')
        self.assertEqual(self.panel.rows[self.first].name.full, '第1话')
        self.assertIn('番外', self.panel.groups[0].row.toolTip())
        self.assertEqual(self.panel.places[self.second], (1, 1))

    def test_stack_button_acts_on_all_its_chapters(self):
        clicked = []
        self.panel.group_clicked.connect(clicked.append)
        self.panel.set_rows(self.entries, {})
        self.panel.groups[0].action.click()
        self.assertEqual(clicked, [[self.first, self.second]])

    def test_right_click_reports_the_chapter_or_the_whole_stack(self):
        requested = []
        self.panel.menu_requested.connect(lambda folders, number, _point: requested.append((folders, number)))
        self.panel.set_rows(self.entries, {})
        self.panel.show()
        self.app.processEvents()
        view = self.panel.list

        def right_click(row: int) -> None:
            view.customContextMenuRequested.emit(view.visualItemRect(view.item(row)).center())

        # A chapter outside the selection becomes the selection.
        right_click(4)
        self.assertEqual((requested[-1], self.panel.current_folder()), (([self.last], -1), self.last))
        self.assertEqual(self.panel.selected_folders(), [self.last])
        # A stack stands for all its chapters and its row; the selection stays.
        right_click(1)
        self.assertEqual((requested[-1], self.panel.current_folder()), (([self.first, self.second], 1), self.last))

    def test_picking_chapters_with_check_boxes_and_the_bar(self):
        bulk, changes = [], []
        self.panel.bulk_requested.connect(bulk.append)
        self.panel.selection_changed.connect(lambda: changes.append(self.panel.selected_folders()))
        self.panel.set_rows(self.entries, {})
        group, = self.panel.groups
        check = group.row.check

        self.panel.select_button.click()
        self.assertTrue(self.panel.selecting and self.panel.rows[self.last].check.isVisibleTo(self.panel))
        self.assertTrue(self.panel.selection_bar.isVisibleTo(self.panel))
        # The chapter shown starts picked; a click on a stack picks all its chapters, a second drops them.
        self.assertEqual(self.panel.heading.text(), '已选 1 章')
        self.panel.list.itemClicked.emit(self.panel.list.item(1))
        self.assertEqual((changes[-1], check.checkState()), ([self.single, self.first, self.second], Qt.CheckState.Checked))
        self.panel.items[self.first].setSelected(False)
        self.assertEqual(check.checkState(), Qt.CheckState.PartiallyChecked)
        self.panel.list.itemClicked.emit(self.panel.list.item(1))
        self.assertEqual(check.checkState(), Qt.CheckState.Checked)
        self.panel.list.itemClicked.emit(self.panel.list.item(1))
        self.assertEqual((changes[-1], self.panel.heading.text()), ([self.single], '已选 1 章'))
        # The stack stays closed while picking; its box shows what is picked inside.
        self.assertFalse(group.expanded)

        delete, = [button for button in self.panel.bulk_buttons if button.property('key') == 'delete']
        delete.click()
        self.assertEqual(bulk, ['delete'])
        # 完成 leaves only the chapter shown selected.
        self.panel.items[self.last].setSelected(True)
        done, = [button for button in self.panel.bulk_buttons if button.property('key') == 'done']
        done.click()
        self.assertFalse(self.panel.selecting or self.panel.select_button.isChecked()
                         or self.panel.selection_bar.isVisibleTo(self.panel))
        self.assertEqual((self.panel.selected_folders(), self.panel.heading.text(), self.panel.count.text()),
                         ([self.single], '章节', '4 章'))

    def test_rows_move_between_rows_and_chapters_only_within_their_stack(self):
        self.panel.set_rows([(name, folders, True) for name, folders, _ in self.entries], {})
        self.panel.show()
        self.app.processEvents()
        view = self.panel.list
        middle = [view.visualItemRect(view.item(row)).center().y() for row in range(view.count())]
        bottom = view.visualItemRect(view.item(4)).bottom() + 1

        def target(dragged: tuple[int, int], y: int):
            view.dragged = dragged
            found = view.drop_target(QPoint(20, y))
            return found and found[0]

        # 甲 goes after 乙, or nowhere new above or just below itself.
        self.assertEqual([target((0, -1), y) for y in (bottom - 5, 5, middle[1])], [3, None, None])
        # 乙 goes before the stack anywhere over the stack's upper half, and stays below it.
        self.assertEqual([target((2, -1), y) for y in (middle[1] - 20, middle[1] + 20, middle[3])], [1, 1, None])
        # 第1话 moves after 第2话, or stays; it never leaves its stack.
        self.assertEqual([target((1, 0), y) for y in (middle[3] + 10, middle[3] - 10, middle[4])], [2, None, None])
        self.assertEqual(target((1, 1), middle[1]), 0)
        # A rebuild forgets a drag in progress.
        self.panel.set_rows(self.entries, {})
        self.assertIsNone(view.dragged)

    def test_ctrl_and_shift_pick_several_chapters_in_list_order(self):
        self.panel.set_rows([(name, folders, True) for name, folders, _ in self.entries], {})
        for folder in (self.last, self.first):
            self.panel.items[folder].setSelected(True)
        self.assertEqual(self.panel.selected_folders(), [self.single, self.first, self.last])


class ChapterChecksTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_places_to_check_name_page_and_box_and_open_where_clicked(self):
        detail = ChapterDetail(None)
        self.addCleanup(detail.deleteLater)
        self.addCleanup(detail.stop_loading)
        detail.show_chapter(Path('没有这一章'), '第1话', ['1.png', '2.png', '3.png'], set(), {}, '.png')
        requested = []
        detail.check_requested.connect(lambda page, box: requested.append((page, box)))

        # A page removed since the export is left out.
        detail.show_checks([('2.png', 3, '文字可能超出排版区域'), ('3.png', 0, '缺翻译 · 本页有手动改过的内容'),
                            ('已删除.png', 1, '缺原文或译文')])
        rows = [detail.checks.item(row).text() for row in range(detail.checks.count())]
        self.assertEqual(rows, ['第 2 页 · 第 3 框\n文字可能超出排版区域', '第 3 页\n缺翻译 · 本页有手动改过的内容'])
        self.assertEqual(detail.checks_title.text(), '需检查 · 2 处')
        self.assertTrue(detail.checks_panel.isVisibleTo(detail))

        detail.checks.itemClicked.emit(detail.checks.item(0))
        self.assertEqual(requested, [('2.png', 3)])
        self.assertEqual(detail.current_page(), '2.png')

        detail.show_checks([])
        self.assertFalse(detail.checks_panel.isVisibleTo(detail))

    def test_page_mark_shows_where_the_selected_page_stands_and_only_asks_when_clicked(self):
        detail = ChapterDetail(None)
        self.addCleanup(detail.deleteLater)
        self.addCleanup(detail.stop_loading)
        detail.show_chapter(Path('没有这一章'), '第1话', ['1.png', '2.png', '3.png'], set(), {}, '.png')
        asked = []
        detail.mark_requested.connect(lambda page, done: asked.append((page, done)))

        def lit() -> tuple[bool, bool]:
            return detail.mark.todo.isChecked(), detail.mark.done.isChecked()

        # Automatic warnings remain listed even though only manual choices light a button.
        detail.show_checks([('1.png', 0, '手动标为待完成'), ('2.png', 3, '文字可能超出排版区域')],
                           marked_done=frozenset({'3.png'}), marked_todo=frozenset({'1.png'}))
        states = []
        for name in ('1.png', '2.png', '3.png'):
            detail.thumbs.setCurrentItem(detail.items[name])
            states.append(lit())
        self.assertEqual(states, [(True, False), (False, False), (False, True)])
        self.assertEqual(detail.checks.count(), 2)

        # A click asks for the mark; the buttons keep the page's state until the chapter is shown again.
        detail.thumbs.setCurrentItem(detail.items['2.png'])
        detail.mark.done.click()
        detail.mark.todo.click()
        self.assertEqual(asked, [('2.png', True), ('2.png', False)])
        self.assertEqual(lit(), (False, False))
        detail.show_checks([], frozenset({'2.png'}))
        self.assertEqual(lit(), (False, True))

    def chapter_preview(self) -> PortableWorkspace:
        ui = self.workspace()
        self.addCleanup(ui.detail.stop_loading)
        self.addCleanup(ui.window.close)
        folder = Path('没有这一章')
        ui.panel.set_rows([('第1话', [folder], False)], {})
        ui.detail.show_chapter(folder, '第1话', ['1.png', '2.png', '3.png'], set(), {}, '.png')
        ui.set_editing(False)
        ui.window.show()
        ui.window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(ui.window))
        return ui

    def test_preview_keys_and_arrows_move_the_thumbnail_selection_without_wrapping(self) -> None:
        ui = self.chapter_preview()
        detail, nav = ui.detail, ui.detail.page_nav
        self.assertFalse(nav.previous.isEnabled())
        ui.panel.list.setFocus()
        self.assertTrue(ui.panel.list.hasFocus())
        QTest.keyClick(ui.panel.list, Qt.Key.Key_D)
        self.assertTrue(detail.thumbs.hasFocus())
        self.assertEqual((detail.current_page(), nav.position.text(), detail.caption.full),
                         ('2.png', '2 / 3', '2.png'))

        ui.panel.list.setFocus()
        QTest.mouseClick(nav.next, Qt.MouseButton.LeftButton)
        self.assertTrue(detail.thumbs.hasFocus())
        self.assertFalse(nav.next.isEnabled())
        QTest.keyClick(detail.thumbs, Qt.Key.Key_D)
        self.assertEqual(detail.current_page(), '3.png')
        QTest.mouseClick(nav.previous, Qt.MouseButton.LeftButton)
        self.assertEqual(detail.current_page(), '2.png')
        QTest.keyClick(detail.thumbs, Qt.Key.Key_A)
        QTest.keyClick(detail.thumbs, Qt.Key.Key_A)
        self.assertEqual((detail.current_page(), nav.position.text()), ('1.png', '1 / 3'))

    def test_preview_refresh_keeps_the_page_but_another_chapter_starts_at_its_first_page(self) -> None:
        detail = self.chapter_preview().detail
        nav = detail.page_nav
        pages = ['1.png', '2.png', '3.png']
        detail.thumbs.setCurrentRow(1)
        detail.show_chapter(detail.folder, '第1话', pages, set(), {}, '.png')
        self.assertEqual((detail.current_page(), nav.position.text()), ('2.png', '2 / 3'))
        other = Path('另一章')
        detail.show_chapter(other, '第2话', pages, set(), {}, '.png')
        self.assertEqual((detail.current_page(), nav.position.text()), ('1.png', '1 / 3'))
        self.assertFalse(nav.previous.isEnabled())
        self.assertTrue(nav.next.isEnabled())
        for names, current in [(['1.png'], '1.png'), ([], None)]:
            detail.show_chapter(other, '第2话', names, set(), {}, '.png')
            self.assertFalse(nav.previous.isEnabled() or nav.next.isEnabled())
            QTest.keyClick(detail.thumbs, Qt.Key.Key_D)
            self.assertEqual(detail.current_page(), current)

    def editor_with_window_shortcuts(self) -> QWidget:
        from ballontranslator.ui.mainwindow import MainWindow

        ui = self.chapter_preview()
        window = ui.window
        window.app = self.app
        window.portable_chapter = SimpleNamespace(ui=ui)
        window.modeBar = SimpleNamespace(texteditChecker=QCheckBox())
        window.canvas = Mock(editing_textblkitem=None)
        window.st_manager = Mock()
        window.st_manager.is_editting.return_value = False
        window.configPanel, window.drawingPanel = Mock(), Mock()
        window.opening_dir = window.page_changing = window._saving_page = False
        window.pageList.addItems(['01.png', '02.png', '03.png'])

        # Install the real window shortcuts alongside the navigator. Qt resolves conflicts
        # only when both sets are active in the same window.
        for name in (
            'shortcutBefore', 'shortcutNext', 'shortcutTextedit', 'shortcutDrawboard',
            'on_redo', 'on_undo', 'on_page_search', 'on_global_search', 'show_pre_MT_keyword_window',
            'show_MT_keyword_window', 'show_OCR_keyword_window', 'on_show_module', 'import_tstyles',
            'export_tstyles', 'on_darkmode_triggered', 'on_open_photoshop_bridge', 'on_path_reorder',
            'shortcutTextblock', 'shortcutCtrlD', 'shortcutSpace', 'shortcutSelectAll', 'shortcutEscape',
            'shortcutBold', 'shortcutItalic', 'shortcutUnderline', 'shortcutDelete',
        ):
            setattr(window, name, MethodType(getattr(MainWindow, name), window))
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'), patch.object(window, 'titleBar', Mock()):
            MainWindow.setupShortcuts(window)
        ui.set_editing(True)
        self.app.processEvents()
        window.canvasArea.setFocus()
        self.assertTrue(window.canvasArea.hasFocus())
        return window

    def test_editor_page_up_and_down_move_but_stop_at_both_ends(self) -> None:
        window = self.editor_with_window_shortcuts()
        for key, end in ((Qt.Key.Key_PageUp, 0), (Qt.Key.Key_PageDown, 2)):
            with self.subTest(key=key):
                window.pageList.setCurrentRow(1)
                QTest.keyClick(window.canvasArea, key)
                self.assertEqual(window.pageList.currentRow(), end)
                QTest.keyClick(window.canvasArea, key)
                self.assertEqual(window.pageList.currentRow(), end)

    def test_preview_restores_translation_on_focus_loss_before_space_release(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        (folder / 'result').mkdir()
        original, translated = QColor('red'), QColor('blue')
        image = QImage(32, 32, QImage.Format.Format_RGB32)
        for path, color in ((folder / '1.png', original), (folder / 'result/1.png', translated)):
            image.fill(color)
            self.assertTrue(image.save(str(path)))

        ui = self.chapter_preview()
        detail = ui.detail
        detail.show_chapter(folder, '第1话', ['1.png'], {'1.png'}, {}, '.png')
        detail.modes.button(1).click()
        detail.thumbs.setFocus()
        self.assertTrue(detail.thumbs.hasFocus())
        self.assertEqual(detail.result.pixmap().toImage().pixelColor(0, 0), translated)
        QTest.keyPress(detail.thumbs, Qt.Key.Key_Space)
        try:
            self.assertEqual(detail.result.pixmap().toImage().pixelColor(0, 0), original)
            ui.panel.list.setFocus()
            self.assertTrue(ui.panel.list.hasFocus())
            self.assertEqual(detail.result.pixmap().toImage().pixelColor(0, 0), translated)
        finally:
            QTest.keyRelease(ui.panel.list, Qt.Key.Key_Space)

    def test_bottom_page_controls_follow_the_canvas_without_covering_module_buttons(self) -> None:
        window = self.editor_with_window_shortcuts()
        ui = window.portable_chapter.ui
        bottom = ui.bottom_pages
        view = window.canvasArea
        splitter = window.comicTransSplitter
        window.resize(1707, 900)
        window.pageList.setCurrentRow(0)

        def check_alignment() -> None:
            self.app.processEvents()
            self.assertTrue(bottom.isVisible())
            self.assertEqual(bottom.next.mapTo(window, QPoint(bottom.next.width(), 0)).x(),
                             view.mapTo(window, QPoint(view.width(), 0)).x())
            self.assertGreaterEqual(bottom.mapTo(window, QPoint()).y(),
                                    view.mapTo(window, QPoint(0, view.height())).y())

        splitter.setSizes([170, 1000, 365])
        check_alignment()
        splitter.setSizes([170, 1420, 0])
        check_alignment()
        window.resize(1410, 800)
        splitter.setSizes([120, 930, 280])
        check_alignment()
        window.pageList.addItems([f'{n}.png' for n in range(4, 115)])
        bottom.refresh()
        check_alignment()
        self.assertEqual(bottom.position.text(), '1 / 114')
        splitter.setSizes([30, 120, 1200])
        self.app.processEvents()
        self.assertFalse(bottom.isVisible())
        for key, row in ((Qt.Key.Key_D, 1), (Qt.Key.Key_A, 0), (Qt.Key.Key_PageDown, 1),
                         (Qt.Key.Key_PageUp, 0)):
            QTest.keyClick(view, key)
            self.assertEqual(window.pageList.currentRow(), row)
        none = Qt.KeyboardModifier.NoModifier
        QTest.simulateEvent(view, True, Qt.Key.Key_D, none, 'd', False)
        QTest.simulateEvent(view, True, Qt.Key.Key_D, none, 'd', True)
        QTest.simulateEvent(view, False, Qt.Key.Key_D, none, 'd', False)
        self.assertEqual(window.pageList.currentRow(), 1)
        splitter.setSizes([120, 930, 280])
        check_alignment()
        self.assertEqual(bottom.position.text(), '2 / 114')

    def test_editor_page_buttons_and_keys_share_one_bottom_page_number(self) -> None:
        window = self.editor_with_window_shortcuts()
        ui = window.portable_chapter.ui
        bottom = ui.bottom_pages

        def check_page(row: int) -> None:
            self.assertEqual(window.pageList.currentRow(), row)
            self.assertEqual(bottom.position.text(), f'{row + 1} / 3')
            self.assertEqual(bottom.previous.isEnabled(), row > 0)
            self.assertEqual(bottom.next.isEnabled(), row < 2)

        # Shortcuts must work before a page button has ever been clicked.
        for key, row in ((Qt.Key.Key_D, 2), (Qt.Key.Key_A, 0)):
            with self.subTest(key=key):
                window.pageList.setCurrentRow(1)
                QTest.keyClick(window.canvasArea, key)
                check_page(row)

        window.resize(1707, 900)
        window.comicTransSplitter.setSizes([170, 1000, 365])
        self.app.processEvents()
        self.assertTrue(bottom.isVisible())
        self.assertFalse(ui.step_bar.findChildren(QToolButton, 'TurnPage'))
        self.assertFalse(ui.step_bar.findChildren(QLabel, 'PageNumber'))

        window.pageList.setCurrentRow(0)
        check_page(0)
        QTest.mouseClick(bottom.next, Qt.MouseButton.LeftButton)
        check_page(1)
        QTest.keyClick(window.canvasArea, Qt.Key.Key_D)
        check_page(2)
        QTest.mouseClick(bottom.previous, Qt.MouseButton.LeftButton)
        check_page(1)
        QTest.keyClick(window.canvasArea, Qt.Key.Key_A)
        check_page(0)
        ui.set_editing(False)
        self.app.processEvents()
        self.assertFalse(bottom.isVisible())
        ui.set_editing(True)
        self.app.processEvents()
        self.assertTrue(bottom.isVisible())
        check_page(0)

    def test_switching_between_preview_and_editor_moves_only_the_visible_page_list(self) -> None:
        ui = self.chapter_preview()
        window = ui.window
        window.modeBar = SimpleNamespace(texteditChecker=QCheckBox())
        window.canvas = SimpleNamespace(editing_textblkitem=None)
        window.st_manager = SimpleNamespace(is_editting=lambda: False)
        window.opening_dir = window.page_changing = window._saving_page = False
        window.pageList.addItems(['01.png', '02.png', '03.png'])
        window.pageList.setCurrentRow(0)
        ui.set_editing(True)
        self.app.processEvents()
        view = window.canvasArea
        view.setFocus()
        QTest.keyClick(view, Qt.Key.Key_D)
        self.assertEqual(ui.bottom_pages.position.text(), '2 / 3')
        self.assertEqual(ui.detail.current_page(), '1.png')
        for flag in ('opening_dir', 'page_changing', '_saving_page'):
            setattr(window, flag, True)
            QTest.keyClick(view, Qt.Key.Key_A)
            setattr(window, flag, False)
            self.assertEqual(window.pageList.currentRow(), 1)
        QTest.keyClick(view, Qt.Key.Key_A)
        self.assertEqual(window.pageList.currentRow(), 0)
        ui.set_editing(False)
        self.app.processEvents()
        QTest.keyClick(ui.detail.thumbs, Qt.Key.Key_D)
        self.assertEqual(ui.detail.current_page(), '2.png')
        self.assertEqual(window.pageList.currentRow(), 0)

    def test_preview_page_keys_ignore_modifiers_and_auto_repeat_and_keep_the_comparison_mode(self) -> None:
        ui = self.chapter_preview()
        detail = ui.detail
        detail.thumbs.setFocus()
        for mode in range(3):
            detail.modes.button(mode).click()
            detail.thumbs.setCurrentRow(0)
            QTest.keyClick(detail.thumbs, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
            self.assertEqual(detail.current_page(), '1.png')
            none = Qt.KeyboardModifier.NoModifier
            QTest.simulateEvent(detail.thumbs, True, Qt.Key.Key_D, none, 'd', False)
            QTest.simulateEvent(detail.thumbs, True, Qt.Key.Key_D, none, 'd', True)
            QTest.simulateEvent(detail.thumbs, False, Qt.Key.Key_D, none, 'd', False)
            self.assertEqual(detail.current_page(), '2.png')
            self.assertEqual(detail.modes.checkedId(), mode)
            self.assertEqual((detail.source.isVisible(), detail.result.isVisible()), (mode != 1, mode != 0))
        detail.show_empty()
        QTest.keyClick(ui.panel.list, Qt.Key.Key_D)
        self.assertEqual(detail.thumbs.currentRow(), 1)

    def test_preview_shortcuts_leave_dialog_text_input_alone(self) -> None:
        ui = self.chapter_preview()
        dialog = QDialog(ui.window)
        self.addCleanup(dialog.close)
        box = QTextEdit(dialog)
        dialog.open()
        dialog.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(dialog))
        box.setFocus()
        QTest.keyClicks(box, 'ad')
        self.assertEqual(box.toPlainText(), 'ad')
        self.assertEqual(ui.detail.current_page(), '1.png')

    def test_f6_and_f7_mark_the_page_on_screen_as_the_buttons_do(self) -> None:
        # As in the app: the chapter view and the editor each have the buttons, one of them on screen at a time.
        window = QStackedWidget()
        self.addCleanup(window.deleteLater)
        detail = ChapterDetail(window)
        self.addCleanup(detail.stop_loading)
        window.addWidget(detail)
        editor = QWidget(window)
        row = QHBoxLayout(editor)
        editor_mark = PageMark(editor)
        box = QTextEdit(editor)
        row.addWidget(editor_mark)
        row.addWidget(box)
        window.addWidget(editor)
        asked = []
        detail.mark_requested.connect(lambda page, done: asked.append((page, done)))
        editor_mark.chosen.connect(asked.append)
        window.show()
        window.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(window))

        # No chapter on show: there is no page to mark.
        QTest.keyClick(window, Qt.Key.Key_F7)
        self.assertEqual(asked, [])

        detail.show_chapter(Path('没有这一章'), '第1话', ['1.png', '2.png'], set(), {}, '.png')
        detail.thumbs.setCurrentItem(detail.items['2.png'])
        QTest.keyClick(window, Qt.Key.Key_F7)
        QTest.keyClick(window, Qt.Key.Key_F6)
        self.assertEqual(asked, [('2.png', True), ('2.png', False)])
        # Like a click, the keys only ask; the owner shows the outcome.
        self.assertEqual((detail.mark.todo.isChecked(), detail.mark.done.isChecked()), (False, False))

        # In the editor the keys work while a text box is being typed in, and leave its text alone.
        del asked[:]
        window.setCurrentWidget(editor)
        box.setFocus()
        QTest.keyClick(box, Qt.Key.Key_F6)
        self.assertEqual(asked, [False])
        # A second press takes a mark off again, so a key held down counts once.
        none = Qt.KeyboardModifier.NoModifier
        QTest.simulateEvent(box, True, Qt.Key.Key_F7, none, '', False)
        for _ in range(3):
            QTest.simulateEvent(box, True, Qt.Key.Key_F7, none, '', True)
        QTest.simulateEvent(box, False, Qt.Key.Key_F7, none, '', False)
        self.assertEqual(asked, [False, True])
        self.assertEqual(box.toPlainText(), '')

    def workspace(self) -> PortableWorkspace:
        window = QWidget()
        self.addCleanup(window.deleteLater)
        column = window.mainvlayout = QVBoxLayout(window)
        with patch.dict(os.environ, BT_PORTABLE_EDITOR='1'):
            bar = window.titleBar = TitleBar(window)
        window.leftBar, window.pageList = QWidget(window), QListWidget(window)
        window.leftBar.runImgtransBtn = QPushButton(window.leftBar)
        window.leftBar.hide()
        window.pageList.hide()
        stack = window.centralStackWidget = QStackedWidget(window)
        view = QGraphicsView(QGraphicsScene(0, 0, 250, 300, window))
        splitter = window.comicTransSplitter = QSplitter(Qt.Orientation.Horizontal)
        left = QLabel('页面')
        right = QLabel('原文 / 译文')
        window.canvasArea = view
        for pane in (left, view, right):
            splitter.addWidget(pane)
        stack.addWidget(splitter)
        splitter.setSizes([170, 1000, 365])
        window.bottomBar = BottomBar(window)
        for widget in (bar, stack, window.bottomBar):
            column.addWidget(widget)
        owner = QObject(window)
        owner.window = window
        return PortableWorkspace(owner)

    def test_title_bar_badge_keeps_the_launcher_icon_on_windows_and_dialogs(self) -> None:
        self.addCleanup(self.app.setWindowIcon, self.app.windowIcon())
        fox = QIcon(shared.ICON_PATH)
        self.app.setWindowIcon(fox)
        window = self.workspace().window
        self.assertEqual(window.windowTitle(), 'ComiShift')
        self.assertEqual(shared.PORTABLE_LAUNCHER.name, 'ComiShift.exe')
        self.assertEqual(shared.PORTABLE_LAUNCHER.parent, Path(shared.PROGRAM_PATH).parent)
        for icon in (window.windowIcon(), self.app.windowIcon()):
            self.assertFalse(icon.pixmap(32, 32).isNull())
            self.assertEqual(icon.cacheKey(), fox.cacheKey())

    @unittest.skipUnless(sys.platform == 'win32', 'Windows taskbar')
    def test_taskbar_uses_the_portable_launcher_and_releases_its_properties(self) -> None:
        import win32con
        import win32gui
        from win32com.propsys import pscon, propsys

        # A hidden native window works even when the test runner uses Qt offscreen.
        hwnd = win32gui.CreateWindow('STATIC', '', win32con.WS_POPUP, 0, 0, 1, 1, 0, 0, 0, None)
        self.addCleanup(win32gui.DestroyWindow, hwnd)
        store = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
        launcher = Path(r'C:\漫画 工具\ComiShift.exe')
        expected = {
            pscon.PKEY_AppUserModel_RelaunchCommand: f'"{launcher}"',
            pscon.PKEY_AppUserModel_RelaunchDisplayNameResource: 'ComiShift',
            pscon.PKEY_AppUserModel_RelaunchIconResource: f'{launcher},0',
            pscon.PKEY_AppUserModel_ID: shared.PORTABLE_APP_ID,
        }
        try:
            _set_taskbar_properties(hwnd, launcher)
            for key, value in expected.items():
                self.assertEqual(store.GetValue(key).GetValue(), value)
        finally:
            _set_taskbar_properties(hwnd, None)
        for key in expected:
            self.assertIsNone(store.GetValue(key).GetValue())

    def test_notice_leaves_centered_page_and_canvas_in_place(self) -> None:
        ui = self.workspace()
        window = ui.window
        view, stack, splitter = window.canvasArea, window.centralStackWidget, window.comicTransSplitter
        window.resize(1707, 912)
        window.show()
        self.addCleanup(window.close)

        def page_position():
            self.app.processEvents()
            return view.viewport().size(), view.viewport().mapTo(window, view.mapFromScene(0, 0))

        before = page_position()
        ui.notify('第 1 页标为已完成。')
        self.assertEqual(page_position(), before)
        self.assertTrue(ui.notice.isVisible())
        ui.notify('已移除。' + '文件仍保存在工程目录里。' * 8, undo=True)
        self.assertEqual(page_position(), before)
        window.resize(900, 630)
        narrow = page_position()
        def canvas_bounds() -> QRect:
            return QRect(view.mapTo(window, QPoint()), view.size())

        def check_placement() -> None:
            self.app.processEvents()
            self.assertTrue(canvas_bounds().contains(ui.notice.geometry()))
            self.assertLessEqual(abs(canvas_bounds().center().x() - ui.notice.geometry().center().x()), 1)
            for button in (ui.undo_button, ui.notice.findChild(QToolButton)):
                self.assertTrue(button.isVisible())
                self.assertTrue(ui.notice.rect().contains(button.geometry()))

        check_placement()
        self.assertGreaterEqual(ui.notice_text.height(), ui.notice_text.heightForWidth(ui.notice_text.width()))
        path = 'C:/' + 'abcdefghij' * 32 + '.png'
        ui.notify(path, undo=True)
        splitter.setSizes([170, 240, 465])
        check_placement()
        self.assertIn(path, ui.notice_text.toolTip())
        stack.setCurrentWidget(ui.root)
        self.app.processEvents()
        self.assertLessEqual(abs(stack.geometry().center().x() - ui.notice.geometry().center().x()), 1)
        stack.setCurrentWidget(splitter)
        check_placement()
        splitter.setSizes([170, 0, 705])
        self.app.processEvents()
        self.assertTrue(stack.geometry().contains(ui.notice.geometry()))
        self.assertLess(ui.notice.geometry().bottom(), stack.geometry().center().y())
        splitter.setSizes([170, 240, 465])
        check_placement()
        narrow = page_position()
        clicks = []
        ui.undo_button.clicked.connect(clicks.append)
        QTest.mouseClick(ui.undo_button, Qt.MouseButton.LeftButton)
        self.assertEqual(len(clicks), 1)
        QTest.mouseClick(ui.notice.findChild(QToolButton), Qt.MouseButton.LeftButton)
        self.assertFalse(ui.notice.isVisible())
        self.assertEqual(page_position(), narrow)

    def test_editor_step_choice_fits_title_and_wrapped_row_in_each_theme(self) -> None:
        window = self.editor_with_window_shortcuts()
        ui = window.portable_chapter.ui
        choice = ui.stage_choice
        self.assertEqual(choice.currentData(), 8)
        window.mainvlayout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        window.setMinimumWidth(1)
        for attr in ('FOREGROUND_FONTCOLOR', 'SLIDERHANDLE_COLOR', 'BORDER_COLOR', 'WIDGET_BACKGROUND_COLOR'):
            self.addCleanup(setattr, shared, attr, getattr(shared, attr))
        for dark in (False, True):
            window.setStyleSheet(parse_stylesheet('eva-dark' if dark else 'eva-light'))
            window.titleBar.darkModeAction.setChecked(dark)
            ui.apply_theme()
            for width, in_title in ((1800, True), (800, False), (1800, True)):
                window.resize(width, 760)
                for _ in range(3):
                    self.app.processEvents()
                with self.subTest(dark=dark, width=width):
                    self.assertEqual(ui.step_bar.parentWidget() is window.titleBar, in_title)
                    for index, bit in enumerate((1, 2, 8, 4)):
                        choice.setCurrentIndex(index)
                        self.assertEqual(choice.currentData(), bit)
                        self.assertEqual(choice.visibleRegion().boundingRect(), choice.rect())
                        option = QStyleOptionComboBox()
                        choice.initStyleOption(option)
                        field = choice.style().subControlRect(
                            QStyle.ComplexControl.CC_ComboBox, option,
                            QStyle.SubControl.SC_ComboBoxEditField, choice)
                        metrics = choice.fontMetrics()
                        self.assertGreaterEqual(field.width(), metrics.horizontalAdvance(choice.currentText()))
                        self.assertGreaterEqual(field.height(), metrics.height())
                        self.assertTrue(choice.rect().contains(field))
                    self.assertEqual(choice.height(), ui.run_page_button.height())
                    self.assertEqual(choice.y(), ui.run_page_button.y())
                    runs = QSignalSpy(ui.run_page_button.clicked)
                    QTest.mouseClick(ui.run_page_button, Qt.MouseButton.LeftButton)
                    self.assertEqual(len(runs), 1)
                    QTest.keyClick(window.canvasArea, Qt.Key.Key_F5)
                    if len(runs) == 1:  # Qt can animate the shortcut before emitting clicked.
                        self.assertTrue(runs.wait(1000))
                    self.assertEqual(len(runs), 2)

    def test_page_controls_remain_readable_and_clickable_when_the_title_no_longer_fits(self) -> None:
        window = QWidget()
        self.addCleanup(window.deleteLater)
        window.mainvlayout = QVBoxLayout(window)
        window.mainvlayout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        title = window.titleBar = QWidget(window)
        window.mainvlayout.addWidget(title)
        row = QHBoxLayout(title)
        tools = QLabel('工具、模型与同页对比')
        tools.setFixedWidth(210)
        row.addWidget(tools)
        title.sponsorToolBtn = QPushButton('Sponsor', title)
        row.addWidget(title.sponsorToolBtn)
        title.sponsorToolBtn.hide()
        steps = PageStepBar(window)
        controls = QHBoxLayout(steps)
        mark = PageMark(steps)
        controls.addWidget(mark)
        nav = QPushButton('下一处')
        controls.addWidget(nav)
        row.insertWidget(1, steps)
        window.mainvlayout.addStretch(1)
        chosen = []
        mark.chosen.connect(chosen.append)
        window.show()
        for width, in_title in ((900, True), (350, False), (900, True)):
            window.resize(width, 220)
            for _ in range(3):
                self.app.processEvents()
            self.assertEqual(steps.parentWidget() is title, in_title)
            for button in (mark.todo, mark.done, nav):
                self.assertGreaterEqual(button.visibleRegion().boundingRect().width(), button.sizeHint().width())
            mark.done.click()
        self.assertEqual(chosen, [True, True, True])


if __name__ == '__main__':
    unittest.main()
