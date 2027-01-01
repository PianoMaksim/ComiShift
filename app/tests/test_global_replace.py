import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image
from qtpy.QtWidgets import QMessageBox
try:
    from qtpy.QtGui import QUndoStack
except ImportError:
    from qtpy.QtWidgets import QUndoStack

from tests._qt_fonts import CJK_FONT, ensure_test_fonts
from ballontranslator.ui.global_search_widget import GlobalSearchWidget
from ballontranslator.ui.text_engine.editing.commands import GlobalRepalceAllCommand
from ballontranslator.ui.text_engine.editing.manager import SceneTextManager
from ballontranslator.ui.text_engine.editing.widgets import TransPairWidget
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils.fontformat import FontFormat
from ballontranslator.utils.proj_imgtrans import ProjImgTrans
from ballontranslator.utils.textblock import TextBlock


class GlobalReplaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = ensure_test_fonts()

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.chapter = Path(directory.name)
        for name in ('1.png', '2.png'):
            Image.new('RGB', (32, 32)).save(self.chapter / name)
        self.proj = ProjImgTrans(directory.name)
        self.proj.set_current_img('1.png')
        self.proj.pages['1.png'] = [
            TextBlock([0, 0, 32, 32], _bounding_rect=[0, 0, 32, 32],
                      text=['山', '', '川'], translation='山田',
                      fontformat=FontFormat(font_family=CJK_FONT))
        ]
        self.proj.pages['2.png'] = [
            TextBlock(text=['川', '山'], translation='山路', rich_text='<b>山路</b>'),
            TextBlock(text='遠山'),
        ]
        self.widget = GlobalSearchWidget()
        self.item = TextBlkItem(self.proj.pages['1.png'][0], 0)
        self.pair = TransPairWidget(0, False)
        self.pair.e_source.setPlainText(self.item.blk.get_text())
        self.pair.e_trans.setPlainText(self.item.toPlainText())
        self.widget.imgtrans_proj = self.proj
        self.widget.setupReplaceThread([self.pair], [self.item])

    def search(self, text: str) -> None:
        self.widget.range_combobox.setCurrentIndex(2)
        self.widget.search_editor.setPlainText(text)
        self.widget.commit_search()

    def save_and_reload(self) -> dict:
        manager = SimpleNamespace(canvas=Mock(), imgtrans_proj=self.proj,
                                  textblk_item_list=[self.item], pairwidget_list=[self.pair])
        SceneTextManager.updateTextBlkList(manager)
        self.proj.save()
        return ProjImgTrans(str(self.chapter)).pages

    def test_correcting_kept_sources_reaches_current_and_background_pages(self) -> None:
        for blocks in self.proj.pages.values():
            block = blocks[0]
            block.text, block.translation, block.rich_text = ['！？'], '', ''
            block.keep_original = True
        self.item.setPlainText('')
        self.pair.e_trans.setPlainText('')
        self.pair.e_source.setPlainText('！？')
        self.search('！')
        worker = self.widget.replace_thread
        worker._search_proj('嘘だろ！')
        stack = QUndoStack()
        stack.push(GlobalRepalceAllCommand(worker.sceneitem_list, worker.background_list, '嘘だろ！', self.proj))
        for kept in (False, True, False):
            for blocks in self.save_and_reload().values():
                self.assertEqual(blocks[0].get_text(), '！？' if kept else '嘘だろ！？')
                self.assertIs(blocks[0].keep_original, kept)
            if kept:
                stack.redo()
            else:
                stack.undo()

    def test_mixed_replace_undo_redo_through_save_preserves_ocr_and_translation(self) -> None:
        self.search('山')
        worker = self.widget.replace_thread
        worker._search_proj('林')
        background = self.proj.pages['2.png']
        self.assertEqual(background[0].text, ['川', '山'])
        self.assertEqual(background[0].rich_text, '<b>山路</b>')
        stack = QUndoStack()
        stack.push(GlobalRepalceAllCommand(worker.sceneitem_list, worker.background_list, '林', self.proj))
        for changed in (True, False, True, False):
            with self.subTest(changed=changed, index=stack.index()):
                pages = self.save_and_reload()
                first = pages['1.png'][0]
                other, legacy = pages['2.png']
                self.assertEqual(first.text, ['林川'] if changed else ['山', '', '川'])
                self.assertEqual(other.text, '川林' if changed else ['川', '山'])
                self.assertEqual(legacy.text, '遠林' if changed else '遠山')
                self.assertEqual(self.pair.e_trans.toPlainText(), '林田' if changed else '山田')
                self.assertEqual(first.translation, self.pair.e_trans.toPlainText())
                self.assertEqual(other.translation, '林路' if changed else '山路')
                if changed:
                    self.assertIn('林路', other.rich_text)
                else:
                    self.assertEqual(other.rich_text, '<b>山路</b>')
            if changed:
                stack.undo()
            else:
                stack.redo()

    def test_unsaved_source_replace_undo_leaves_original_ocr_lines_intact(self) -> None:
        self.pair.e_source.setPlainText('新山')
        self.search('新')
        self.assertEqual(self.widget.counter_sum, 1)
        worker = self.widget.replace_thread
        worker._search_proj('旧')
        stack = QUndoStack()
        stack.push(GlobalRepalceAllCommand(worker.sceneitem_list, worker.background_list, '旧', self.proj))
        self.assertEqual(self.pair.e_source.toPlainText(), '旧山')
        stack.undo()
        self.assertEqual(self.pair.e_source.toPlainText(), '新山')
        self.assertEqual(self.item.blk.text, ['山', '', '川'])
        stack.redo()
        self.assertEqual(self.pair.e_source.toPlainText(), '旧山')

    def test_identical_source_replacement_preserves_ocr_line_breaks(self) -> None:
        self.search('山川')
        self.assertEqual(self.widget.counter_sum, 1)
        worker = self.widget.replace_thread
        worker._search_proj('山川')
        stack = QUndoStack()
        stack.push(GlobalRepalceAllCommand(worker.sceneitem_list, worker.background_list, '山川', self.proj))
        self.assertEqual(self.item.blk.text, ['山', '', '川'])
        stack.undo()
        stack.redo()
        self.assertEqual(self.item.blk.text, ['山', '', '川'])

    def test_background_only_source_restores_lines(self) -> None:
        self.proj.pages['2.png'][0].text = ['空', '港']
        self.search('港')
        worker = self.widget.replace_thread
        worker._search_proj('路')
        stack = QUndoStack()
        stack.push(GlobalRepalceAllCommand(worker.sceneitem_list, worker.background_list, '路', self.proj))
        self.assertEqual(self.proj.pages['2.png'][0].text, '空路')
        stack.undo()
        self.assertEqual(self.proj.pages['2.png'][0].text, ['空', '港'])

    def test_non_bmp_matches_and_literal_replacement_agree_across_editors(self) -> None:
        before = 'A🙂BC和C'
        target = r'\User🌸'
        after = before.replace('C', target)
        self.item.blk.text = [before]
        self.item.blk.translation = before
        self.item.setPlainText(before)
        self.pair.e_source.setPlainText(before)
        self.pair.e_trans.setPlainText(before)
        rich, plain = self.proj.pages['2.png']
        rich.text, rich.translation, rich.rich_text = [before], before, f'<b>{before}</b>'
        plain.translation = before
        self.search('C')
        hits = self.widget.search_tree.sm.item(0, 0).blkid2match['trans'][0]
        self.assertEqual([(hit.start, hit.end) for hit in hits], [(4, 5), (6, 7)])
        worker = self.widget.replace_thread
        worker._search_proj(target)
        stack = QUndoStack()
        stack.push(GlobalRepalceAllCommand(worker.sceneitem_list, worker.background_list, target, self.proj))
        self.assertEqual([self.item.toPlainText(), self.pair.e_trans.toPlainText(),
                          self.pair.e_source.toPlainText(), rich.translation, rich.get_text(),
                          plain.translation], [after] * 6)
        stack.undo()
        self.assertEqual(self.item.toPlainText(), before)
        self.assertEqual(rich.rich_text, f'<b>{before}</b>')

        self.search('C')
        self.moves = []
        self.widget.req_move_page.connect(self.refuse_page)
        self.widget.replace_editor.setPlainText(target)
        with patch.object(QMessageBox, 'exec_', return_value=QMessageBox.StandardButton.Yes):
            self.widget.on_replace_rerender()
        self.assertEqual(self.pair.e_source.toPlainText(), after)
        self.assertEqual(self.pair.e_trans.toPlainText(), after)
        self.assertEqual(self.item.toPlainText(), after)

    def test_invalid_regex_replacement_cannot_start_rerender(self) -> None:
        self.widget.regex_toggle.setChecked(True)
        self.search('山')
        self.widget.replace_editor.setPlainText(r'\g<missing>')
        moved = Mock()
        self.widget.req_move_page.connect(moved)
        with patch.object(QMessageBox, 'warning') as warning, \
                patch.object(QMessageBox, 'exec_', return_value=QMessageBox.StandardButton.Yes):
            self.widget.on_replace_rerender()
        warning.assert_called_once()
        moved.assert_not_called()
        self.assertEqual(self.pair.e_source.toPlainText(), '山川')

    def test_rerender_stops_before_writing_editors_for_a_refused_page(self) -> None:
        self.search('山')
        self.widget.replace_editor.setPlainText('林')
        self.moves = []
        self.widget.req_move_page.connect(self.refuse_page)
        with patch.object(QMessageBox, 'exec_', return_value=QMessageBox.StandardButton.Yes):
            self.widget.on_replace_rerender()
        self.assertEqual(self.moves, [('1.png', False), ('2.png', True)])
        self.assertEqual(self.pair.e_source.toPlainText(), '林川')
        self.assertEqual(self.pair.e_trans.toPlainText(), '林田')
        self.assertEqual(self.proj.pages['2.png'][0].text, ['川', '山'])
        self.assertFalse(self.widget.progress_bar.isVisible())
        self.assertEqual(self.widget.counter_sum, 0)

    def refuse_page(self, page: str, force_save: bool) -> None:
        self.moves.append((page, force_save))
        if page != self.proj.current_img:
            self.widget.cancel_rerender()
